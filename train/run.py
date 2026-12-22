"""Train and evaluate one arm of EXP-001. CPU by default.

    python -m train.run --scale smoke --arm M --seed 0

A run that is stopped (for example by SIGTERM) resumes from its last
checkpoint when the same command is run again. A checkpoint is only resumed
if it was made with the same settings, data, vocabulary, arm and code commit.
"""
import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model.net import ARMS, Arm, Core, count
from tasks import check1, check2, gen
from tasks.expr import ExprError, digits, evaluate

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "experiments" / "exp001" / "config.json"
FLOPS_FORMULA = ("processed tokens * (2 * core_block_params + 6 * active_module_params); "
                 "forward ~ 2 operations per parameter per token, training a module ~ 3 forwards; "
                 "ignores embeddings, attention's quadratic term, padding and evaluation")
BUDGETS = ("tokens", "ops")


def load_config(scale):
    return json.loads(CONFIG.read_text())[scale]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Data:
    """Generated splits and the vocabulary.

    pool_frac shrinks only the module-training pool. The vocabulary and the
    core are always built from the full training pool, so the low-data
    condition measures module-level data efficiency, not whole-model.
    """

    def __init__(self, cfg, pool_frac=1.0):
        self.splits = gen.build_all(cfg["data_seed"], cfg["n_train"], cfg["n_val"], cfg["n_exam"])
        self.itos = gen.vocabulary(self.splits["train"])
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.hashes = {k: sha([[i["prompt"], i["answer"]] for i in v]) for k, v in self.splits.items()}
        self.hashes["vocabulary"] = sha(self.itos)
        keep = max(1, int(len(self.splits["train"]) * pool_frac))
        self.train = self.splits["train"][:keep]

    def ids(self, tokens):
        return [self.stoi.get(t, 1) for t in tokens]


def pad(rows, value=0):
    width = max(len(r) for r in rows)
    return torch.tensor([r + [value] * (width - len(r)) for r in rows])


def encode_example(data, item, style, max_len):
    """Token ids and next-token labels. Labels are -100 where nothing is learned."""
    prompt = data.ids(item["prompt"])
    target, mask = gen.target_for(item, style)
    ids = prompt + data.ids(target)
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for j, flag in enumerate(mask):
        if flag:
            labels[len(prompt) + j - 1] = ids[len(prompt) + j]
    return {"ids": ids, "labels": labels, "plen": len(prompt), "supervised": sum(mask)}


class Stopped(Exception):
    pass


class Mismatch(RuntimeError):
    """A saved file was made with different settings, data or code."""


def atomic_save(obj, path):
    """torch.save to a temporary file, then rename, so a kill never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_checkpoint(folder, payload):
    """Write the new checkpoint safely, keeping the previous one."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp, latest, prev = folder / "tmp.pt", folder / "latest.pt", folder / "prev.pt"
    torch.save(payload, tmp)
    if latest.exists():
        os.replace(latest, prev)
    os.replace(tmp, latest)


def load_checkpoint(folder):
    """Newest readable checkpoint, falling back to the previous one if the newest is damaged."""
    errors = []
    for name in ("latest.pt", "prev.pt"):
        path = folder / name
        if not path.exists():
            continue
        try:
            return torch.load(path, weights_only=False)
        except Exception as exc:  # a truncated or corrupted file
            errors.append(f"{name}: {type(exc).__name__}")
    if errors:
        raise RuntimeError(f"no readable checkpoint in {folder} ({'; '.join(errors)})")
    return None


def check_fingerprint(saved, fingerprint, what):
    if saved.get("fingerprint") != fingerprint:
        raise Mismatch(f"{what} was made with different settings, data, vocabulary or code "
                       f"({saved.get('fingerprint')} != {fingerprint}). Use a new --out folder.")


def train_loop(model, step_fn, budget, cfg, folder, fingerprint, budget_by="tokens",
               on_quarter=None, sigterm_at=None):
    """Train until the budget is used, counted in `budget_by` units.

    step_fn returns (loss, counts) where counts has tokens, padded, supervised
    and ops. Resumes from `folder` only if the checkpoint's fingerprint matches.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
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
                group["lr"] = cfg["lr"] * min(1.0, (state["step"] + 1) / cfg["warmup"])
            began = time.perf_counter()
            loss, counts = step_fn(state["step"])
            opt.zero_grad()
            loss.backward()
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


def core_ops_per_token(core):
    return 2 * count(core.blocks)


def get_core(data, cfg, seed, folder, fingerprint):
    """Train the core for this seed once, then reuse it. It is frozen afterwards."""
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
        prompts = [data.ids(i["prompt"]) for i in data.splits["train"]]
        per_token = 6 * count(core)

        def step_fn(step):
            rng = random.Random(f"{seed}/core/{step}")
            rows = rng.sample(prompts, min(cfg["batch"], len(prompts)))
            x = pad(rows)
            logits = core(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), ignore_index=0)
            used = sum(len(r) for r in rows)
            return loss, {"tokens": used, "padded": x.numel(), "supervised": used - len(rows), "ops": used * per_token}

        state = train_loop(core, step_fn, cfg["core_tokens"], cfg, folder / "core_ckpt", fingerprint)
        info = {"tokens": state["tokens"], "padded": state["padded"], "seconds": round(state["seconds"], 2),
                "steps": state["step"], "final_loss": state["last_loss"], "resumes": state["resumes"],
                "params": count(core), "est_operations": state["ops"]}
        atomic_save({"model": core.state_dict(), "info": info, "fingerprint": fingerprint}, done)
    for p in core.parameters():
        p.requires_grad_(False)
    core.eval()
    return core, info


def calc_reply(generated, facts):
    """If the last token closes a calc call, return the tokens the tool writes back."""
    depth = 0
    for i in range(len(generated) - 1, -1, -1):
        if generated[i] == ")":
            depth += 1
        elif generated[i] == "(":
            depth -= 1
            if depth == 0:
                if i > 0 and generated[i - 1] == "calc":
                    try:
                        return ["="] + digits(evaluate(generated[i + 1:-1], facts))
                    except ExprError:
                        return ["=", "err"]
                return None
    return None


@torch.no_grad()
def route_weights(arm, core, data, items, batch):
    """Router mixture weights per item, from the prompt alone.

    The same policy is used on every exam: the exam's name, the profession and
    the task type are never looked at. Single-module arms get weight 1.
    """
    if arm.router is None:
        return torch.ones(len(items), 1)
    out = []
    for start in range(0, len(items), batch):
        rows = [data.ids(i["prompt"]) for i in items[start:start + batch]]
        feats = core.features(pad(rows))
        logits = arm.route_logits(feats, torch.tensor([len(r) for r in rows]))
        out.append(torch.softmax(logits, -1))
    return torch.cat(out)


def router_accuracy(arm, weights, items):
    """Share of items whose top route is the gold one, where a gold route exists."""
    if arm.router is None:
        return None
    pairs = [(int(w.argmax()), arm.routes.index(i[arm.route_field]))
             for w, i in zip(weights, items) if i[arm.route_field] in arm.routes]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


@torch.no_grad()
def generate(arm, core, data, items, weights, cfg):
    """Greedy decoding with the calc tool in the loop. Returns token lists and tool-call counts."""
    outputs, calls = [None] * len(items), [0] * len(items)
    eos = data.stoi[gen.EOS]
    for start in range(0, len(items), cfg["eval_batch"]):
        chunk = list(range(start, min(start + cfg["eval_batch"], len(items))))
        seqs = [data.ids(items[i]["prompt"]) for i in chunk]
        plens = [len(s) for s in seqs]
        forced = [[] for _ in chunk]
        live = [len(s) < cfg["max_len"] for s in seqs]
        for _ in range(cfg["max_new"]):
            if not any(live):
                break
            active = [k for k in range(len(chunk)) if live[k]]
            x = pad([seqs[k] for k in active])
            logits = arm.mixed_logits(core.features(x), weights[[chunk[k] for k in active]])
            for row, k in enumerate(active):
                if forced[k]:
                    token = forced[k].pop(0)
                else:
                    token = int(logits[row, len(seqs[k]) - 1].argmax())
                seqs[k].append(token)
                word = data.itos[token]
                if token == eos or len(seqs[k]) >= cfg["max_len"]:
                    live[k] = False
                elif word == ")" and not forced[k]:
                    made = [data.itos[t] for t in seqs[k][plens[k]:]]
                    reply = calc_reply(made, items[chunk[k]]["facts"])
                    if reply:
                        forced[k] = data.ids(reply)
                        calls[chunk[k]] += 1
        for k, index in enumerate(chunk):
            outputs[index] = [data.itos[t] for t in seqs[k][plens[k]:]]
    return outputs, calls


def _pct(part, whole):
    return round(100 * part / whole, 2) if whole else None


def evaluate_items(arm, core, data, items, cfg):
    """Score items with checker 1 and re-verify every twentieth with checker 2."""
    began = time.perf_counter()
    weights = route_weights(arm, core, data, items, cfg["eval_batch"])
    outputs, calls = generate(arm, core, data, items, weights, cfg)
    seconds = time.perf_counter() - began
    stats = {"n": len(items), "verified": 0, "answer_correct": 0, "unanswerable": 0, "declined_right": 0,
             "wrongly_declined": 0, "confident_errors": 0, "second_checked": 0}
    groups = {}
    for index, (item, out) in enumerate(zip(items, outputs)):
        graded = check1.grade(out, item)
        ok, declined, answer, verified = graded
        if index % 20 == 0:
            again = check2.grade(out, item)
            stats["second_checked"] += 1
            if graded != again:
                raise RuntimeError(f"checkers disagree on {item['id']}: {graded} vs {again}")
        stats["verified"] += verified
        stats["answer_correct"] += ok
        if not item["answerable"]:
            stats["unanswerable"] += 1
            stats["declined_right"] += ok
        elif declined:
            stats["wrongly_declined"] += 1
        if not verified and not declined:
            stats["confident_errors"] += 1
        for key in ("task:" + ("unanswerable" if not item["answerable"] else item["task"]),
                    "structure:" + str(item.get("structure"))):
            hit = groups.setdefault(key, [0, 0])
            hit[0] += verified
            hit[1] += 1
    n = stats["n"]
    stats.update({
        "score": _pct(stats["verified"], n),
        "answer_score": _pct(stats["answer_correct"], n),
        "confident_error_rate": _pct(stats["confident_errors"], n),
        "groups": {k: {"verified": v[0], "n": v[1], "score": _pct(*v)} for k, v in sorted(groups.items())},
        "tokens_per_answer": round(sum(len(o) for o in outputs) / n, 2),
        "tool_calls_per_answer": round(sum(calls) / n, 3),
        "ms_per_answer": round(1000 * seconds / n, 2),
        "router_accuracy": None if router_accuracy(arm, weights, items) is None
        else round(100 * router_accuracy(arm, weights, items), 2),
        "sample_output": " ".join(outputs[0]),
    })
    return stats


def evaluate_split(arm, core, data, exam, cfg):
    return evaluate_items(arm, core, data, data.splits[exam], cfg)


@torch.no_grad()
def val_loss(arm, core, data, cfg):
    """Mean training loss on the validation split, using gold routes."""
    total, n = 0.0, 0
    for item in data.splits["val"]:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is None:
            continue
        x = torch.tensor([ex["ids"]])
        logits = arm.logits(core.features(x), arm.route_of(item))
        total += float(F.cross_entropy(logits[0], torch.tensor(ex["labels"]), ignore_index=-100))
        n += 1
    return total / n


def run_tag(name, pool_frac, budget_by):
    tag = name
    if pool_frac != 1.0:
        tag += f"-pool{pool_frac}"
    if budget_by != "tokens":
        tag += f"-{budget_by}"
    return tag


def run_arm(name, seed, scale, out, pool_frac=1.0, sigterm_at=None, exams=None, budget_by="tokens"):
    if budget_by not in BUDGETS:
        raise ValueError(f"budget must be one of {BUDGETS}")
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # one thread, so the same seed gives the same numbers on any CPU
    data = Data(cfg, pool_frac)
    commit = git_commit()
    seed_dir = Path(out) / scale / f"seed{seed}"
    tag = run_tag(name, pool_frac, budget_by)
    folder = seed_dir / tag
    exams = exams or gen.EXAMS
    core_fp = sha({"cfg": cfg, "data": data.hashes, "seed": seed, "commit": commit, "part": "core"})
    fingerprint = sha({"cfg": cfg, "data": data.hashes, "seed": seed, "commit": commit, "arm": name,
                       "tag": tag, "pool_frac": pool_frac, "budget_by": budget_by, "exams": exams})

    done = folder / "result.json"
    if done.exists():
        result = json.loads(done.read_text())
        check_fingerprint(result, fingerprint, f"result in {folder}")
        return result

    core, core_info = get_core(data, cfg, seed, seed_dir, core_fp)
    torch.manual_seed(seed * 1000 + sorted(ARMS).index(name))
    arm = Arm(name, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"])

    pools, skipped = [[] for _ in arm.routes], 0
    for item in data.train:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is None:
            skipped += 1
        else:
            pools[arm.route_of(item)].append(ex)
    sizes = [len(p) for p in pools]
    module_params = count(arm)
    active = module_params / len(arm.routes)
    per_token = core_ops_per_token(core) + 6 * active
    # Equal compute: every arm gets the operations the single-module arm would use on arm_tokens.
    reference_per_token = core_ops_per_token(core) + 6 * cfg["module_params"]
    budget = cfg["arm_tokens"] if budget_by == "tokens" else cfg["arm_tokens"] * reference_per_token

    def step_fn(step):
        rng = random.Random(f"{seed}/{tag}/{step}")
        route = rng.choices(range(len(pools)), weights=sizes)[0]
        rows = rng.sample(pools[route], min(cfg["batch"], sizes[route]))
        x = pad([r["ids"] for r in rows])
        feats = core.features(x)
        logits = arm.logits(feats, route)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), pad([r["labels"] for r in rows], -100).reshape(-1),
                               ignore_index=-100)
        if arm.router is not None:
            lengths = torch.tensor([r["plen"] for r in rows])
            loss = loss + F.cross_entropy(arm.route_logits(feats, lengths), torch.full((len(rows),), route))
        used = sum(len(r["ids"]) for r in rows)
        return loss, {"tokens": used, "padded": x.numel(), "supervised": sum(r["supervised"] for r in rows),
                      "ops": int(used * per_token)}

    start_file = folder / "start.json"
    start = json.loads(start_file.read_text()) if start_file.exists() else None
    if start is not None:
        check_fingerprint(start, fingerprint, f"starting scores in {folder}")
    else:
        arm.eval()
        start = {e: evaluate_split(arm, core, data, e, cfg) for e in ["val"] + exams}
        start["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
        start["fingerprint"] = fingerprint
        atomic_write_text(start_file, json.dumps(start))

    def on_quarter():
        return {"unseen_score": evaluate_split(arm, core, data, "unseen", cfg)["score"]}

    state = train_loop(arm, step_fn, budget, cfg, folder / "ckpt", fingerprint, budget_by,
                       on_quarter if "unseen" in exams else None, sigterm_at)

    arm.eval()
    final = {e: evaluate_split(arm, core, data, e, cfg) for e in ["val"] + exams}
    final["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
    hours = state["seconds"] / 3600
    result = {
        "run_id": f"{scale}-seed{seed}-{tag}", "arm": name, "seed": seed, "scale": scale,
        "pool_frac": pool_frac, "budget_by": budget_by, "git_commit": commit, "config_hash": sha(cfg),
        "fingerprint": fingerprint, "data_hashes": data.hashes, "device": "cpu",
        "threads": torch.get_num_threads(), "provider": "local", "provider_terms": None,
        "billed_usd": {"free_credit": 0.0, "cash": 0.0},
        "params": {"core": core_info["params"], "trainable": module_params, "active_per_example": int(active)},
        "core": core_info,
        "train": {"tokens": state["tokens"], "padded_tokens": state["padded"],
                  "supervised_tokens": state["supervised"], "steps": state["step"],
                  "seconds": round(state["seconds"], 2), "resumes": state["resumes"],
                  "last_loss": state["last_loss"], "skipped_too_long": skipped,
                  "est_operations": state["ops"], "est_operations_formula": FLOPS_FORMULA,
                  "budget": budget},
        "start": start, "final": final, "curve": state["curve"],
        "checkpoint": str(folder / "ckpt" / "latest.pt"),
    }
    if "unseen" in exams:
        gain = final["unseen"]["score"] - start["unseen"]["score"]
        result["unseen_gain_points"] = round(gain, 2)
        result["unseen_gain_per_cpu_hour"] = round(gain / hours, 2) if hours else None
    if name == "M":
        result["validity_gate_val_score"] = final["val"]["score"]
        result["validity_gate_passed"] = final["val"]["score"] >= 60.0
    atomic_write_text(done, json.dumps(result, indent=1))
    with open(Path(out) / scale / "ledger.jsonl", "a") as ledger:
        ledger.write(json.dumps(result) + "\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--arm", default="all", help="M, T, C, A, B or all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--pool-frac", type=float, default=1.0)
    ap.add_argument("--budget", choices=BUDGETS, default="tokens",
                    help="tokens: equal training tokens; ops: equal estimated operations")
    ap.add_argument("--sigterm-at-step", type=int, default=None, help="testing: send SIGTERM to self at this step")
    args = ap.parse_args()
    if args.scale == "full":
        raise SystemExit("The full scale needs a GPU and the owner's approval. It is not run from this command yet.")
    for name in (sorted(ARMS) if args.arm == "all" else [args.arm]):
        try:
            r = run_arm(name, args.seed, args.scale, args.out, args.pool_frac, args.sigterm_at_step,
                        budget_by=args.budget)
        except Stopped as stop:
            print(f"{name}: {stop}; run the same command again to resume")
            raise SystemExit(143)
        print(name, "val", r["final"]["val"]["score"], {e: r["final"][e]["score"] for e in gen.EXAMS},
              "start_unseen", r["start"]["unseen"]["score"], f"{r['train']['seconds']:.0f}s")


if __name__ == "__main__":
    main()
