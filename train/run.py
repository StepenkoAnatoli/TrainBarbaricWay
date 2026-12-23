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
from tasks import floors, gen
from train.common import (CONFIG, ROOT, Data, Mismatch, Stopped, atomic_save, check_fingerprint, encode_example,
                          encode_lm, load_checkpoint, load_config, pad, save_checkpoint, sha)
from train.evaluate import (_around_proposal, _pair_problem, _printed_rules, _rule_problem, _shown_facts,  # noqa: F401
                            calc_reply, check_pairs, evaluate_items, evaluate_split, generate, pair_problems,
                            paired, route_weights, router_accuracy, val_loss)
from train.records import (LedgerDamaged, _parse, _repair_tail, atomic_write_text, git_commit,  # noqa: F401
                           git_dirty, read_ledger, register, repaired_ledger, state_hash)

TRAIN_FILES = ("tasks/gen.py", "tasks/expr.py", "model/net.py", "train/common.py", "train/run.py")
EVAL_FILES = ("tasks/check1.py", "tasks/check2.py", "tasks/floors.py", "train/evaluate.py")
# Settings that change scores but not training. "note" and "seeds" change neither a run's
# weights nor its scores ("seeds" only lists which runs the exam command expects).
EVAL_KEYS = ("gate_score", "transfer_margin", "final_commitment", "max_new", "eval_batch")
IGNORED_KEYS = ("note", "seeds")
FLOPS_FORMULA = ("per step, on the padded batch of b sequences of length T, counting matrix weights only "
                 "(no embedding lookups): frozen core forward 2*core_block_params*b*T + 4*layers*dim*b*T^2; "
                 "module forward and backward 3*(2*module_params*b*T + 4*dim*b*T^2 + 2*dim*b*T^2), the last "
                 "term the copy head's attention; router forward and backward 3*2*router_params*b; arm E "
                 "forward and backward 3*(2*matrix_params*b*T + 4*(layers+1)*dim*b*T^2 + 2*dim*b*T^2). "
                 "Ignores optimiser updates and evaluation.")
BUDGETS = ("tokens", "ops")


def _files_hash(files, root=ROOT):
    digest = hashlib.sha256()
    for name in files:
        path = Path(root, name)
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def train_source_hash(root=ROOT):
    """Hash of every file that can change what a model learns."""
    return _files_hash(TRAIN_FILES, root)


def eval_source_hash(root=ROOT):
    """Hash of every file that grades."""
    return _files_hash(EVAL_FILES, root)


def source_hash(root=ROOT):
    """Both, with the whole config: identifies the code a set of runs came from."""
    digest = hashlib.sha256()
    for part in (train_source_hash(root), eval_source_hash(root), Path(root, "experiments", "exp001",
                                                                       "config.json").read_text()):
        digest.update(part.encode())
    return digest.hexdigest()[:16]


def train_settings(cfg):
    return {k: v for k, v in cfg.items() if k not in EVAL_KEYS and k not in IGNORED_KEYS}


def eval_settings(cfg):
    return {k: cfg.get(k) for k in EVAL_KEYS}


def fingerprints(cfg, data, seed, name, tag, pool_frac, budget_by, source=None):
    """(core fingerprint, run fingerprint): the training fingerprints."""
    source = source or train_source_hash()
    settings = train_settings(cfg)
    core_fp = sha({"cfg": settings, "data": data.hashes, "seed": seed, "source": source, "part": "core"})
    run_fp = sha({"cfg": settings, "data": data.hashes, "seed": seed, "source": source, "arm": name,
                  "tag": tag, "pool_frac": pool_frac, "budget_by": budget_by})
    return core_fp, run_fp


def eval_fingerprint(run_fp, cfg, source=None):
    """The evaluation fingerprint of a run's scores."""
    return sha({"run": run_fp, "cfg": eval_settings(cfg), "source": source or eval_source_hash()})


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
               on_quarter=None, sigterm_at=None):
    """Train until the budget is used, counted in `budget_by` units.

    step_fn returns (loss, counts) where counts has tokens, padded, supervised
    and ops. Resumes from `folder` only if the checkpoint's fingerprint matches.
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
                checkpoint()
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


def run_tag(name, pool_frac, budget_by):
    tag = name
    if pool_frac != 1.0:
        tag += f"-pool{pool_frac}"
    if budget_by != "tokens":
        tag += f"-{budget_by}"
    return tag


def parse_tag(tag):
    """(arm, pool_frac, budget_by) of a run folder name, or None."""
    m = re.fullmatch(r"(?P<arm>[A-Z])(?:-pool(?P<pool>[0-9.]+))?(?:-(?P<budget>ops))?", tag)
    if not m or m["arm"] not in ARMS:
        return None
    return m["arm"], float(m["pool"]) if m["pool"] else 1.0, m["budget"] or "tokens"


def new_arm(name, seed, data, cfg):
    """The arm with its starting weights. Deterministic, so exam.py can rebuild it."""
    torch.manual_seed(seed * 1000 + sorted(ARMS).index(name))
    return Arm(name, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"],
               core_shape=(cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]))


def arm_budget(name, budget_by, cfg, core_info):
    """Arm E gets the core's budget as well as a module's: it is both (spec 20.5)."""
    if budget_by == "tokens":
        return cfg["arm_tokens"] + (cfg["core_tokens"] if name == "E" else 0)
    return cfg["arm_ops"] + (core_info["est_operations"] if name == "E" else 0)


def gate_passed(result, cfg):
    return result["final"]["val"]["score"] >= cfg["gate_score"]


PHASES = ["val"] + gen.DEV_EXAMS  # the final exams are sealed; see train/exam.py


def score_run(arm, core, data, cfg, name, seed, state_curve=None):
    """Every score of a trained arm, under the current evaluation code.

    Returns (start, final, floors, gains). start is the untrained arm's, rebuilt
    from the seed, so a run can be scored again without its training history.
    """
    untrained = new_arm(name, seed, data, cfg).eval()
    start = {e: evaluate_split(untrained, core, data, e, cfg) for e in PHASES}
    start["val_loss"] = round(val_loss(untrained, core, data, cfg), 5)
    arm.eval()
    final = {e: evaluate_split(arm, core, data, e, cfg) for e in PHASES}
    final["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
    gains = {f: round(final["dev_unseen"]["score_by_form"][f] - start["dev_unseen"]["score_by_form"][f], 2)
             for f in gen.FORMS}
    return start, final, {e: floors.guessing_floor(data.splits[e]) for e in PHASES}, gains


def _scores_into(result, start, final, floor, gains, cfg, run_fp):
    """Write the score section of a result. The primary gain uses the reordered form (spec 20.3)."""
    hours = result["train"]["seconds"] / 3600
    result.update({
        "start": start, "final": final, "floors": floor,
        "dev_unseen_gain_points": gains["reordered"],
        "dev_unseen_gain_points_words": gains["words"],
        "dev_unseen_gain_per_cpu_hour": round(gains["reordered"] / hours, 2) if hours else None,
        "eval_hash": eval_source_hash(), "eval_fingerprint": eval_fingerprint(run_fp, cfg),
        "source_hash": source_hash(), "git_commit": git_commit(), "git_dirty": git_dirty(),
    })
    if result["arm"] == "M":
        result["validity_gate_val_score"] = final["val"]["score"]
        result["validity_gate_passed"] = gate_passed(result, cfg)
    return result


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
    core_fp, fingerprint = fingerprints(cfg, data, seed, name, tag, pool_frac, budget_by)
    scored_fp = eval_fingerprint(fingerprint, cfg)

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

    pools, skipped = [[] for _ in arm.routes], 0
    for item in data.train:
        ex = (encode_lm if name == "E" else encode_example)(data, item, arm.style, cfg["max_len"])
        if ex is None:
            skipped += 1
        else:
            pools[arm.route_of(item)].append(ex)
    sizes = [len(p) for p in pools]
    trainable = count(arm)
    active = trainable / max(1, len(arm.mods)) if name != "E" else trainable
    budget = arm_budget(name, budget_by, cfg, core_info)

    def step_fn(step):
        rng = random.Random(f"{seed}/{tag}/{step}")
        route = rng.choices(range(len(pools)), weights=sizes)[0]
        rows = rng.sample(pools[route], min(cfg["batch"], sizes[route]))
        x = pad([r["ids"] for r in rows])
        labels = pad([r["labels"] for r in rows], -100)
        if arm.router is not None:
            feats = core.features(x)
            logp = arm.mods[route](feats, x)
        else:
            logp = arm.logits(core, x, route)
        loss = F.nll_loss(logp.reshape(-1, logp.shape[-1]), labels.reshape(-1), ignore_index=-100)
        if arm.router is not None:
            lengths = torch.tensor([r["plen"] for r in rows])
            loss = loss + F.cross_entropy(arm.route_logits(feats, lengths), torch.full((len(rows),), route))
        b, t = x.shape
        return loss, {"tokens": sum(len(r["ids"]) for r in rows), "padded": x.numel(),
                      "supervised": sum(r["supervised"] for r in rows), "ops": step_ops(core, arm, b, t)}

    def on_quarter():
        stats = evaluate_split(arm, core, data, "dev_unseen", cfg)
        arm.train()
        return {"dev_unseen_score": stats["score"], "dev_unseen_by_form": stats["score_by_form"]}

    state = train_loop(arm, step_fn, budget, cfg, folder / "ckpt", fingerprint, budget_by, on_quarter, sigterm_at)

    result = {
        "run_id": f"{scale}-seed{seed}-{tag}", "arm": name, "seed": seed, "scale": scale,
        "pool_frac": pool_frac, "budget_by": budget_by,
        "train_hash": train_source_hash(), "config_hash": sha(cfg), "fingerprint": fingerprint,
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
        "checkpoint": str(folder / "ckpt" / "latest.pt"),
        "checkpoint_sha": state_hash(arm.state_dict()),
    }
    _scores_into(result, *score_run(arm, core, data, cfg, name, seed), cfg, fingerprint)
    atomic_write_text(done, json.dumps(result, indent=1))
    if crash_before_ledger:  # testing only: die between the result file and the ledger line
        os._exit(9)
    register(ledger_path, result)
    return result


def rescore(scale, out):
    """Score every finished run again under the current evaluation code (spec 20.7).

    Only runs whose training fingerprint still matches are rescored; a run made
    with other training code must be trained again. Returns (rescored, current, refused).
    """
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    ledger_path = Path(out) / scale / "ledger.jsonl"
    rescored, current, refused = [], [], []
    datasets = {}
    for done in sorted(Path(out, scale).glob("seed*/*/result.json")):
        parsed = parse_tag(done.parent.name)
        seed_match = re.fullmatch(r"seed(\d+)", done.parent.parent.name)
        if parsed is None or seed_match is None:
            refused.append((str(done), "not a run folder"))
            continue
        name, pool_frac, budget_by = parsed
        seed = int(seed_match[1])
        data = datasets.setdefault(pool_frac, Data(cfg, pool_frac))
        core_fp, fingerprint = fingerprints(cfg, data, seed, name, done.parent.name, pool_frac, budget_by)
        result = json.loads(done.read_text())
        if result.get("fingerprint") != fingerprint:
            refused.append((result.get("run_id"), "made with other training code or settings: train it again"))
            continue
        if result.get("eval_fingerprint") == eval_fingerprint(fingerprint, cfg):
            current.append(result["run_id"])
            continue
        core, _ = get_core(data, cfg, seed, done.parent.parent, core_fp)
        saved = load_checkpoint(done.parent / "ckpt")
        if saved is None or saved.get("fingerprint") != fingerprint:
            refused.append((result["run_id"], "its checkpoint is missing or does not match"))
            continue
        if state_hash(saved["model"]) != result.get("checkpoint_sha"):
            refused.append((result["run_id"], "its checkpoint's weights are not the ones it recorded"))
            continue
        arm = new_arm(name, seed, data, cfg)
        arm.load_state_dict(saved["model"])
        _scores_into(result, *score_run(arm, core, data, cfg, name, seed), cfg, fingerprint)
        atomic_write_text(done, json.dumps(result, indent=1))
        register(ledger_path, result)
        rescored.append(result["run_id"])
    return rescored, current, refused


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
