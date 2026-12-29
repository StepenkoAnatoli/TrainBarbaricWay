"""Train and evaluate one arm of EXP-001. CPU by default.

    python -m train.run --scale smoke --arm M --seed 0
    python -m train.run --scale smoke --rescore

A run that is stopped (for example by SIGTERM) resumes from its last
checkpoint when the same command is run again.

Two fingerprints (spec 20.7):
- The training fingerprint fixes a checkpoint. It covers the training settings,
  the data, the vocabulary, the arm and the files that can change what a model
  learns (TRAIN_FILES). A saved checkpoint is only used if it matches.
- The evaluation fingerprint fixes the scores. It adds the evaluation settings
  and the files that grade (EVAL_FILES). After a change to those alone,
  `--rescore` scores every finished run again from its checkpoint, without
  retraining. The exam command only accepts runs scored under the current one.
Files are identified by their contents, so an uncommitted edit counts.

Training evaluates the validation split and the development exams only. The
final exams are sealed; train/exam.py opens them after the validity gates.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.net import ARMS, Arm, Core, count
from train import common
from tasks import floors, gen
from train.common import (CONFIG, EVAL_FILES, EVAL_KEYS, IGNORED_KEYS, ROOT, TRAIN_FILES, Data,  # noqa: F401
                          Mismatch, Stopped, atomic_save, check_fingerprint, encode_example, encode_lm,
                          eval_fingerprint, eval_settings, eval_source_hash, fingerprints, load_checkpoint,
                          load_config, new_arm, pad, parse_tag, run_tag, save_checkpoint, sha, source_hash,
                          train_settings, train_source_hash)
from train.evaluate import (PHASES, _around_proposal, _pair_problem, _printed_rules, _rule_problem,  # noqa: F401
                            _scores_into, _shown_facts, calc_reply, check_pairs, evaluate_items, evaluate_split,
                            gate_passed, generate, log_probs, pair_problems, paired, route_weights,
                            router_accuracy, score_run, val_loss)
from train.records import (LedgerDamaged, _parse, _repair_tail, atomic_write_text, git_commit,  # noqa: F401
                           git_dirty, read_ledger, register, repaired_ledger, state_hash)

FLOPS_FORMULA = ("per step, on the padded batch of b sequences of length T, counting matrix weights only "
                 "(no embedding lookups): frozen core forward 2*core_block_params*b*T + 4*layers*dim*b*T^2; "
                 "module forward and backward 3*(2*module_params*b*T + 4*dim*b*T^2 + 2*dim*b*T^2), the last "
                 "term the copy head's attention; router forward and backward 3*2*router_params*b; arm E "
                 "forward and backward 3*(2*matrix_params*b*T + 4*(layers+1)*dim*b*T^2 + 2*dim*b*T^2). "
                 "Ignores optimiser updates and evaluation.")
BUDGETS = ("tokens", "ops")


def make_optimizer(model, cfg):
    """AdamW with the config's settings (spec 20.6). Weight decay on linear weights only."""
    o = cfg["optimizer"]
    decay, plain = [], []
    for module in model.modules():
        for pname, p in module.named_parameters(recurse=False):
            if p.requires_grad:
                (decay if isinstance(module, nn.Linear) and pname == "weight" else plain).append(p)
    groups = [{"params": decay, "weight_decay": o["weight_decay"]}, {"params": plain, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(o["betas"]), eps=o["eps"])


def learning_rate(cfg, step, progress):
    """Linear warm-up over `warmup` steps, then a cosine from the peak to min_lr_frac of it
    as the budget is used (progress from 0 to 1)."""
    low = cfg["optimizer"]["min_lr_frac"]
    warm = min(1.0, (step + 1) / cfg["warmup"])
    return cfg["lr"] * warm * (low + (1 - low) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def train_loop(model, step_fn, budget, cfg, folder, fingerprint, budget_by="tokens",
               on_quarter=None, sigterm_at=None, on_checkpoint=None):
    """Train until the budget is used, counted in `budget_by` units.

    step_fn returns (loss, counts) where counts has tokens, padded, supervised
    and ops, and may have `parts`: the loss's parts, each a float. Then, at
    every regular checkpoint and at the end, the mean of each part since the
    last log and on_checkpoint()'s measures go into state["loss_log"].
    Resumes from `folder` only if the checkpoint's fingerprint matches.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(model, cfg)
    clip = cfg["optimizer"]["grad_clip"]
    state = {"step": 0, "tokens": 0, "padded": 0, "supervised": 0, "ops": 0, "seconds": 0.0,
             "resumes": 0, "curve": [], "last_loss": None}
    saved = load_checkpoint(folder)
    if saved:
        check_fingerprint(saved, fingerprint, f"checkpoint in {folder}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["torch_rng"])
        state = saved["state"]
        state["resumes"] += 1

    stop = {"flag": False}
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))

    def log_parts():
        window = state.get("window")
        if not window or not window["steps"]:
            return
        n = window["steps"]
        entry = {"step": state["step"], "tokens": state["tokens"], "train_steps": n,
                 "train": {k: round(v / n, 6) for k, v in window.items() if k != "steps"}}
        if on_checkpoint:
            entry.update(on_checkpoint())
        state.setdefault("loss_log", []).append(entry)
        state["window"] = {"steps": 0}

    def checkpoint():
        save_checkpoint(folder, {"model": model.state_dict(), "opt": opt.state_dict(),
                                 "torch_rng": torch.get_rng_state(), "state": state,
                                 "fingerprint": fingerprint})

    try:
        while state[budget_by] < budget:
            for group in opt.param_groups:
                group["lr"] = learning_rate(cfg, state["step"], state[budget_by] / budget)
            began = time.perf_counter()
            loss, counts = step_fn(state["step"])
            opt.zero_grad()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            before = state[budget_by]
            state["step"] += 1
            for key in ("tokens", "padded", "supervised", "ops"):
                state[key] += counts[key]
            state["seconds"] += time.perf_counter() - began
            state["last_loss"] = float(loss.detach())
            if "parts" in counts:
                window = state.setdefault("window", {"steps": 0})
                window["steps"] += 1
                for key, value in counts["parts"].items():
                    window[key] = window.get(key, 0.0) + value
            if on_quarter:
                for q in (0.25, 0.5, 0.75):
                    if before < q * budget <= state[budget_by]:
                        state["curve"].append({"budget": q, "tokens": state["tokens"], **on_quarter()})
            if sigterm_at is not None and state["step"] == sigterm_at:
                os.kill(os.getpid(), signal.SIGTERM)
            if stop["flag"]:
                checkpoint()
                raise Stopped(f"stopped at step {state['step']}")
            if state["step"] % cfg["ckpt_every"] == 0:
                log_parts()
                checkpoint()
        if state.get("window", {}).get("steps"):
            log_parts()
        checkpoint()
    finally:
        signal.signal(signal.SIGTERM, previous)
    return state


def _matrix_params(module):
    """Parameters that take part in matrix products: everything but embedding tables."""
    return sum(p.numel() for m in module.modules() if not isinstance(m, nn.Embedding)
               for p in m.parameters(recurse=False))


def core_forward_ops(core, b, t):
    dim = core.tok.embedding_dim
    return 2 * count(core.blocks) * b * t + 4 * len(core.blocks) * dim * b * t * t


def module_train_ops(arm, b, t):
    dim = arm.mods[0].block.ln1.normalized_shape[0]
    active = count(arm.mods[0])
    ops = 3 * (2 * active * b * t + 4 * dim * b * t * t + 2 * dim * b * t * t)
    if arm.router is not None:
        ops += 3 * 2 * count(arm.router) * b
    return ops


def end_to_end_ops(arm, b, t):
    net = arm.net
    dim = net.tok.embedding_dim
    return 3 * (2 * _matrix_params(net) * b * t + 4 * len(net.blocks) * dim * b * t * t + 2 * dim * b * t * t)


def step_ops(core, arm, b, t):
    """Estimated operations of one training step on a padded b x t batch."""
    if arm.name == "E":
        return end_to_end_ops(arm, b, t)
    return core_forward_ops(core, b, t) + module_train_ops(arm, b, t)


@torch.no_grad()
def component_losses(arm, core, exs, batch):
    """Mean LM loss per supervised token and, for a bind arm, mean bind loss per operand, over the
    encoded examples `exs`, as in training (experiments/arm_m_bind/PLAN.md, addendum)."""
    lm, tokens, bind, operands = 0.0, 0, 0.0, 0
    for start in range(0, len(exs), batch):
        rows = exs[start:start + batch]
        x = pad([r["ids"] for r in rows])
        labels = pad([r["labels"] for r in rows], -100)
        logp, h = arm.mods[0](core.features(x), x, hidden=True)
        lm += float(F.nll_loss(logp.reshape(-1, logp.shape[-1]), labels.reshape(-1), ignore_index=-100,
                               reduction="sum"))
        tokens += int((labels != -100).sum())
        if arm.binds:
            n = sum(len(r["bind"][0]) for r in rows)
            if n:
                bind += float(bind_loss(arm.mods[0].bind, h, rows)) * n
                operands += n
    out = {"lm": round(lm / tokens, 6), "tokens": tokens, "examples": len(exs)}
    if arm.binds:
        out.update(bind=round(bind / operands, 6), operands=operands, total=round(lm / tokens + bind / operands, 6))
    return out


def bind_example(data, item, style, max_len):
    """encode_example with the bind head's targets, or None if too long."""
    ex = encode_example(data, item, style, max_len)
    if ex is not None:
        ex["bind"] = common.bind_targets(item, item["prompt"] + gen.target_for(item, style)[0], ex["plen"])
    return ex


def bind_loss(head, h, rows):
    """Cross-entropy of the bind head's choices at every operand of the batch (experiments/arm_m_bind)."""
    b, t, _ = h.shape
    slots = torch.zeros(b, t, dtype=torch.bool)
    at_row, at_col, target = [], [], []
    for r, row in enumerate(rows):
        queries, chosen, positions = row["bind"]
        slots[r, torch.tensor(positions, dtype=torch.long)] = True
        at_row += [r] * len(queries)
        at_col += queries
        target += [t if c < 0 else c for c in chosen]
    if not at_row:
        return h.sum() * 0.0
    scores = head(h, torch.tensor(at_row), torch.tensor(at_col), slots)
    return F.cross_entropy(scores, torch.tensor(target))


def lm_examples(data, items, max_len, styles):
    """Every item with an answer in each of `styles`, for whole-example training."""
    out = []
    for item in items:
        for style in styles:
            ex = encode_lm(data, item, style, max_len)
            if ex is not None:
                out.append(ex)
    return out


def get_core(data, cfg, seed, folder, fingerprint):
    """Train the core for this seed once, then reuse it. It is frozen afterwards.

    It learns from whole training examples, prompt and answer, with the answer
    in a style chosen at random among the three (spec 20.4).
    """
    torch.manual_seed(seed)
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    done = folder / "core.pt"
    saved = None
    if done.exists():
        try:
            saved = torch.load(done, weights_only=False)
        except Exception:
            saved = None  # damaged by a kill during an older, non-atomic write: retrain, which is deterministic
    if saved is not None:
        check_fingerprint(saved, fingerprint, f"core in {folder}")
        core.load_state_dict(saved["model"])
        info = saved["info"]
    else:
        examples = lm_examples(data, data.splits["train"], cfg["max_len"], gen.STYLES)
        dim, layers, params = cfg["dim"], cfg["core_layers"], _matrix_params(core)

        def step_fn(step):
            rng = random.Random(f"{seed}/core/{step}")
            rows = rng.sample(examples, min(cfg["batch"], len(examples)))
            x = pad([r["ids"] for r in rows])
            labels = pad([r["labels"] for r in rows], -100)
            logits = core(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
            b, t = x.shape
            ops = 3 * (2 * params * b * t + 4 * layers * dim * b * t * t)
            return loss, {"tokens": sum(len(r["ids"]) for r in rows), "padded": x.numel(),
                          "supervised": sum(r["supervised"] for r in rows), "ops": ops}

        state = train_loop(core, step_fn, cfg["core_tokens"], cfg, folder / "core_ckpt", fingerprint)
        info = {"tokens": state["tokens"], "padded": state["padded"], "seconds": round(state["seconds"], 2),
                "steps": state["step"], "final_loss": state["last_loss"], "resumes": state["resumes"],
                "params": count(core), "est_operations": state["ops"]}
        atomic_save({"model": core.state_dict(), "info": info, "fingerprint": fingerprint}, done)
    for p in core.parameters():
        p.requires_grad_(False)
    core.eval()
    return core, info


def arm_budget(name, budget_by, cfg, core_info):
    """Arm E gets the core's budget as well as a module's: it is both (spec 20.5)."""
    if budget_by == "tokens":
        return cfg["arm_tokens"] + (cfg["core_tokens"] if name == "E" else 0)
    return cfg["arm_ops"] + (core_info["est_operations"] if name == "E" else 0)


def run_arm(name, seed, scale, out, pool_frac=1.0, sigterm_at=None, budget_by="tokens", crash_before_ledger=False):
    if budget_by not in BUDGETS:
        raise ValueError(f"budget must be one of {BUDGETS}")
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # one thread, so the same seed gives the same numbers on any CPU
    data = Data(cfg, pool_frac)
    seed_dir = Path(out) / scale / f"seed{seed}"
    tag = run_tag(name, pool_frac, budget_by)
    folder = seed_dir / tag
    ledger_path = Path(out) / scale / "ledger.jsonl"
    core_fp, fingerprint = common.fingerprints(cfg, data, seed, name, tag, pool_frac, budget_by)
    scored_fp = common.eval_fingerprint(fingerprint, cfg)

    done = folder / "result.json"
    if done.exists():
        result = json.loads(done.read_text())
        check_fingerprint(result, fingerprint, f"result in {folder}")
        if result.get("eval_fingerprint") != scored_fp:
            raise Mismatch(f"{folder} was scored with other evaluation code or settings; "
                           f"run `python -m train.run --scale {scale} --rescore` first")
        register(ledger_path, result)  # repairs a ledger line lost to a crash
        return result

    core, core_info = get_core(data, cfg, seed, seed_dir, core_fp)
    arm = new_arm(name, seed, data, cfg)
    fresh = cfg.get("fresh_names", False)
    if fresh and (name != "M" or not arm.binds):
        raise ValueError("fresh_names is defined for arm M with its bind head (experiments/arm_m_fresh/PLAN.md)")

    pools, skipped = [[] for _ in arm.routes], 0
    for item in data.train:
        ex = (encode_lm if name == "E" else encode_example)(data, item, arm.style, cfg["max_len"])
        if ex is None:
            skipped += 1
        else:
            if arm.binds:
                ex["bind"] = common.bind_targets(item, item["prompt"] + gen.target_for(item, arm.style)[0],
                                                 ex["plen"])
            if fresh:
                ex["item"] = item
            pools[arm.route_of(item)].append(ex)
    sizes = [len(p) for p in pools]
    trainable = count(arm)
    active = trainable / max(1, len(arm.mods)) if name != "E" else trainable
    budget = arm_budget(name, budget_by, cfg, core_info)

    def step_fn(step):
        rng = random.Random(f"{seed}/{tag}/{step}")
        route = rng.choices(range(len(pools)), weights=sizes)[0]
        rows = rng.sample(pools[route], min(cfg["batch"], sizes[route]))
        if fresh:  # new training-pool names for every example drawn; its own stream, so the draw is unchanged
            names = random.Random(f"{seed}/{tag}/{step}/names")
            renamed = [bind_example(data, common.freshly_named(r["item"], names), arm.style, cfg["max_len"])
                       for r in rows]
            for old, new in zip(rows, renamed):
                if new is None or len(new["ids"]) != len(old["ids"]) or new["supervised"] != old["supervised"] \
                        or new["bind"][0] != old["bind"][0]:
                    raise RuntimeError(f"renaming changed more than the names of {old['item']['id']}")
            rows = renamed
        x = pad([r["ids"] for r in rows])
        labels = pad([r["labels"] for r in rows], -100)
        if arm.router is not None:
            feats = core.features(x)
            logp = arm.mods[route](feats, x)
        elif arm.binds:
            logp, h = arm.mods[0](core.features(x), x, hidden=True)
        else:
            logp = arm.logits(core, x, route)
        loss = F.nll_loss(logp.reshape(-1, logp.shape[-1]), labels.reshape(-1), ignore_index=-100)
        counts = {}
        if arm.binds:
            part = bind_loss(arm.mods[0].bind, h, rows)
            counts["parts"] = {"lm": float(loss.detach()), "bind": float(part.detach())}
            loss = loss + part
        if arm.router is not None:
            lengths = torch.tensor([r["plen"] for r in rows])
            loss = loss + F.cross_entropy(arm.route_logits(feats, lengths), torch.full((len(rows),), route))
        b, t = x.shape
        return loss, {"tokens": sum(len(r["ids"]) for r in rows), "padded": x.numel(),
                      "supervised": sum(r["supervised"] for r in rows), "ops": step_ops(core, arm, b, t), **counts}

    def on_quarter():
        stats = evaluate_split(arm, core, data, "dev_unseen", cfg)
        arm.train()
        return {"dev_unseen_score": stats["score"], "dev_unseen_by_form": stats["score_by_form"]}

    on_checkpoint = None
    if arm.binds:  # the loss's parts on validation, as named and renamed to pool names (experiments/arm_m_fresh)
        checks = {"val": [bind_example(data, i, arm.style, cfg["max_len"]) for i in data.splits["val"]]}
        checks["val_poolnames"] = [bind_example(data, i, arm.style, cfg["max_len"])
                                   for i in common.pool_renamed(data.splits["val"])]
        checks = {k: [e for e in v if e is not None] for k, v in checks.items()}

        def on_checkpoint():
            arm.eval()
            out = {k: component_losses(arm, core, v, cfg["eval_batch"]) for k, v in checks.items()}
            arm.train()
            return out

    state = train_loop(arm, step_fn, budget, cfg, folder / "ckpt", fingerprint, budget_by, on_quarter, sigterm_at,
                       on_checkpoint)

    result = {
        "run_id": f"{scale}-seed{seed}-{tag}", "arm": name, "seed": seed, "scale": scale,
        "pool_frac": pool_frac, "budget_by": budget_by,
        "train_hash": common.train_source_hash(), "config_hash": sha(cfg), "fingerprint": fingerprint,
        "data_hashes": data.hashes,
        "device": "cpu", "threads": torch.get_num_threads(), "provider": "local", "provider_terms": None,
        "billed_usd": {"free_credit": 0.0, "cash": 0.0},
        "params": {"core": core_info["params"] if name != "E" else 0, "trainable": trainable,
                   "active_per_example": int(active)},
        "core": core_info,
        "train": {"tokens": state["tokens"], "padded_tokens": state["padded"],
                  "supervised_tokens": state["supervised"], "steps": state["step"],
                  "seconds": round(state["seconds"], 2), "resumes": state["resumes"],
                  "last_loss": state["last_loss"], "skipped_too_long": skipped,
                  "est_operations": state["ops"], "est_operations_formula": FLOPS_FORMULA,
                  "budget": budget, "optimizer": cfg["optimizer"]},
        # Made during training under the evaluation code of the time; --rescore cannot redo it.
        "curve": state["curve"], "curve_eval_fingerprint": scored_fp,
        "loss_log": state.get("loss_log"),
        "checkpoint": str(folder / "ckpt" / "latest.pt"),
        "checkpoint_sha": state_hash(arm.state_dict()),
    }
    _scores_into(result, *score_run(arm, core, data, cfg, name, seed), cfg, fingerprint)
    atomic_write_text(done, json.dumps(result, indent=1))
    if crash_before_ledger:  # testing only: die between the result file and the ledger line
        os._exit(9)
    register(ledger_path, result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--arm", default="all", help="A, B, C, E, M, T or all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--pool-frac", type=float, default=1.0)
    ap.add_argument("--budget", choices=BUDGETS, default="tokens",
                    help="tokens: equal training tokens; ops: equal estimated operations")
    ap.add_argument("--rescore", action="store_true",
                    help="score every finished run again under the current evaluation code, without training")
    ap.add_argument("--sigterm-at-step", type=int, default=None, help="testing: send SIGTERM to self at this step")
    args = ap.parse_args()
    if args.scale == "full":
        raise SystemExit("The full scale needs a GPU and the owner's approval. It is not run from this command yet.")
    if args.rescore:
        from train.rescore import rescore
        rescored, current, refused = rescore(args.scale, args.out)
        print(f"rescored {len(rescored)}, already current {len(current)}, refused {len(refused)}")
        for run_id, why in refused:
            print("  refused", run_id, "-", why)
        raise SystemExit(1 if refused else 0)
    for name in (sorted(ARMS) if args.arm == "all" else [args.arm]):
        try:
            r = run_arm(name, args.seed, args.scale, args.out, args.pool_frac, args.sigterm_at_step,
                        budget_by=args.budget)
        except Stopped as stop:
            print(f"{name}: {stop}; run the same command again to resume")
            raise SystemExit(143)
        print(name, "val", r["final"]["val"]["score"], {e: r["final"][e]["score"] for e in gen.DEV_EXAMS},
              "unseen by form", r["final"]["dev_unseen"]["score_by_form"], f"{r['train']['seconds']:.0f}s")


if __name__ == "__main__":
    main()
