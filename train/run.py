"""Train and evaluate one arm of EXP-001. CPU by default.

    python -m train.run --scale smoke --arm M --seed 0

A run that is stopped (for example by SIGTERM) resumes from its last
checkpoint when the same command is run again.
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
FLOPS_FORMULA = ("tokens * (2 * core_block_params + 6 * active_module_params); "
                 "forward ~ 2 operations per parameter per token, training a module ~ 3 forwards; "
                 "ignores embeddings, attention's quadratic term and evaluation")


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
    def __init__(self, cfg, pool_frac=1.0):
        self.splits = gen.build_all(cfg["data_seed"], cfg["n_train"], cfg["n_val"], cfg["n_exam"])
        self.itos = gen.vocabulary(self.splits["train"])
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.hashes = {k: sha([[i["prompt"], i["answer"]] for i in v]) for k, v in self.splits.items()}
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
    return {"ids": ids, "labels": labels, "plen": len(prompt)}


class Stopped(Exception):
    pass


def save_checkpoint(folder, payload):
    """Write to a temporary file, then rename, keeping the previous checkpoint."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp, latest, prev = folder / "tmp.pt", folder / "latest.pt", folder / "prev.pt"
    torch.save(payload, tmp)
    if latest.exists():
        os.replace(latest, prev)
    os.replace(tmp, latest)


def load_checkpoint(folder):
    for name in ("latest.pt", "prev.pt"):
        path = folder / name
        if path.exists():
            return torch.load(path, weights_only=False)
    return None


def train_loop(model, step_fn, budget, cfg, folder, on_quarter=None, sigterm_at=None):
    """Train until `budget` tokens are used. Resumes from `folder` if a checkpoint is there."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    state = {"step": 0, "tokens": 0, "seconds": 0.0, "resumes": 0, "curve": [], "last_loss": None}
    saved = load_checkpoint(folder)
    if saved:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["torch_rng"])
        state = saved["state"]
        state["resumes"] += 1

    stop = {"flag": False}
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))

    def checkpoint():
        save_checkpoint(folder, {"model": model.state_dict(), "opt": opt.state_dict(),
                                 "torch_rng": torch.get_rng_state(), "state": state})

    try:
        while state["tokens"] < budget:
            for group in opt.param_groups:
                group["lr"] = cfg["lr"] * min(1.0, (state["step"] + 1) / cfg["warmup"])
            began = time.perf_counter()
            loss, used = step_fn(state["step"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            before = state["tokens"]
            state["step"] += 1
            state["tokens"] += used
            state["seconds"] += time.perf_counter() - began
            state["last_loss"] = float(loss.detach())
            if on_quarter:
                for q in (0.25, 0.5, 0.75):
                    if before < q * budget <= state["tokens"]:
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


def get_core(data, cfg, seed, folder):
    """Train the core for this seed once, then reuse it. It is frozen afterwards."""
    torch.manual_seed(seed)
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    done = folder / "core.pt"
    if done.exists():
        saved = torch.load(done, weights_only=False)
        core.load_state_dict(saved["model"])
        info = saved["info"]
    else:
        prompts = [data.ids(i["prompt"]) for i in data.splits["train"]]

        def step_fn(step):
            rng = random.Random(f"{seed}/core/{step}")
            rows = rng.sample(prompts, min(cfg["batch"], len(prompts)))
            x = pad(rows)
            logits = core(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), ignore_index=0)
            return loss, sum(len(r) for r in rows)

        state = train_loop(core, step_fn, cfg["core_tokens"], cfg, folder / "core_ckpt")
        info = {"tokens": state["tokens"], "seconds": round(state["seconds"], 2), "steps": state["step"],
                "final_loss": state["last_loss"], "resumes": state["resumes"], "params": count(core)}
        torch.save({"model": core.state_dict(), "info": info}, done)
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
def generate(arm, core, data, items, routes, cfg):
    """Greedy decoding with the calc tool in the loop. Returns token lists and tool-call counts."""
    outputs, calls = [None] * len(items), [0] * len(items)
    groups = {}
    for index, route in enumerate(routes):
        groups.setdefault(route, []).append(index)
    eos = data.stoi[gen.EOS]
    for route, members in groups.items():
        for start in range(0, len(members), cfg["eval_batch"]):
            chunk = members[start:start + cfg["eval_batch"]]
            seqs = [data.ids(items[i]["prompt"]) for i in chunk]
            plens = [len(s) for s in seqs]
            forced = [[] for _ in chunk]
            live = [len(s) < cfg["max_len"] for s in seqs]
            for _ in range(cfg["max_new"]):
                if not any(live):
                    break
                active = [k for k in range(len(chunk)) if live[k]]
                x = pad([seqs[k] for k in active])
                logits = arm.logits(core.features(x), route)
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


@torch.no_grad()
def pick_routes(arm, core, data, items, exam):
    """Routes used at test time. Gold labels are never used here."""
    if len(arm.routes) == 1:
        return [0] * len(items), None
    rows = [data.ids(i["prompt"]) for i in items]
    feats = core.features(pad(rows))
    chosen = arm.route_logits(feats, torch.tensor([len(r) for r in rows])).argmax(-1).tolist()
    gold = [arm.routes.index(i[arm.route_field]) if i[arm.route_field] in arm.routes else None for i in items]
    known = [(c, g) for c, g in zip(chosen, gold) if g is not None]
    accuracy = sum(c == g for c, g in known) / len(known) if known else None
    if arm.name == "A" and exam in ("unseen", "cross"):
        return ["avg"] * len(items), accuracy
    return chosen, accuracy


def evaluate_split(arm, core, data, exam, cfg):
    """Score one exam with checker 1 and re-verify every 20th item with checker 2."""
    items = data.splits[exam]
    began = time.perf_counter()
    routes, router_acc = pick_routes(arm, core, data, items, exam)
    outputs, calls = generate(arm, core, data, items, routes, cfg)
    seconds = time.perf_counter() - began
    stats = {"n": len(items), "correct": 0, "unanswerable": 0, "declined_right": 0,
             "wrongly_declined": 0, "confident_errors": 0, "second_checked": 0}
    for index, (item, out) in enumerate(zip(items, outputs)):
        ok, declined, answer = check1.grade(out, item)
        if index % 20 == 0:
            ok2, declined2, answer2 = check2.grade(out, item)
            stats["second_checked"] += 1
            if (ok, declined, answer) != (ok2, declined2, answer2):
                raise RuntimeError(f"checkers disagree on {item['id']}: {answer!r}/{ok} vs {answer2!r}/{ok2}")
        stats["correct"] += ok
        if not item["answerable"]:
            stats["unanswerable"] += 1
            stats["declined_right"] += ok
        elif declined:
            stats["wrongly_declined"] += 1
        if not ok and not declined:
            stats["confident_errors"] += 1
    n = stats["n"]
    stats.update({
        "score": round(100 * stats["correct"] / n, 2),
        "confident_error_rate": round(100 * stats["confident_errors"] / n, 2),
        "tokens_per_answer": round(sum(len(o) for o in outputs) / n, 2),
        "tool_calls_per_answer": round(sum(calls) / n, 3),
        "ms_per_answer": round(1000 * seconds / n, 2),
        "router_accuracy": None if router_acc is None else round(100 * router_acc, 2),
        "sample_output": " ".join(outputs[0]),
    })
    return stats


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


def run_arm(name, seed, scale, out, pool_frac=1.0, sigterm_at=None, exams=None):
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # one thread, so the same seed gives the same numbers on any CPU
    data = Data(cfg, pool_frac)
    seed_dir = Path(out) / scale / f"seed{seed}"
    tag = name if pool_frac == 1.0 else f"{name}-pool{pool_frac}"
    folder = seed_dir / tag
    done = folder / "result.json"
    if done.exists():
        return json.loads(done.read_text())

    core, core_info = get_core(data, cfg, seed, seed_dir)
    torch.manual_seed(seed * 1000 + sorted(ARMS).index(name))
    arm = Arm(name, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"])
    exams = exams or gen.EXAMS

    pools, skipped = [[] for _ in arm.routes], 0
    for item in data.train:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is None:
            skipped += 1
        else:
            pools[arm.route_of(item)].append(ex)
    sizes = [len(p) for p in pools]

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
        return loss, sum(len(r["ids"]) for r in rows)

    start_file = folder / "start.json"
    if start_file.exists():
        start = json.loads(start_file.read_text())
    else:
        arm.eval()
        start = {e: evaluate_split(arm, core, data, e, cfg) for e in ["val"] + exams}
        start["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
        folder.mkdir(parents=True, exist_ok=True)
        start_file.write_text(json.dumps(start))

    def on_quarter():
        return {"unseen_score": evaluate_split(arm, core, data, "unseen", cfg)["score"]}

    state = train_loop(arm, step_fn, cfg["arm_tokens"], cfg, folder / "ckpt",
                       on_quarter if "unseen" in exams else None, sigterm_at)

    arm.eval()
    final = {e: evaluate_split(arm, core, data, e, cfg) for e in ["val"] + exams}
    final["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
    hours = state["seconds"] / 3600
    module_params = count(arm)
    active = module_params / len(arm.routes)
    result = {
        "run_id": f"{scale}-seed{seed}-{tag}", "arm": name, "seed": seed, "scale": scale,
        "pool_frac": pool_frac, "git_commit": git_commit(), "config_hash": sha(cfg),
        "data_hashes": data.hashes, "device": "cpu", "threads": torch.get_num_threads(),
        "provider": "local", "provider_terms": None, "billed_usd": {"free_credit": 0.0, "cash": 0.0},
        "params": {"core": core_info["params"], "trainable": module_params},
        "core": core_info,
        "train": {"tokens": state["tokens"], "steps": state["step"], "seconds": round(state["seconds"], 2),
                  "resumes": state["resumes"], "last_loss": state["last_loss"], "skipped_too_long": skipped,
                  "est_operations": int(state["tokens"] * (2 * count(core.blocks) + 6 * active)),
                  "est_operations_formula": FLOPS_FORMULA},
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
    done.write_text(json.dumps(result, indent=1))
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
    ap.add_argument("--sigterm-at-step", type=int, default=None, help="testing: send SIGTERM to self at this step")
    args = ap.parse_args()
    if args.scale == "full":
        raise SystemExit("The full scale needs a GPU and the owner's approval. It is not run from this command yet.")
    for name in (sorted(ARMS) if args.arm == "all" else [args.arm]):
        try:
            r = run_arm(name, args.seed, args.scale, args.out, args.pool_frac, args.sigterm_at_step)
        except Stopped as stop:
            print(f"{name}: {stop}; run the same command again to resume")
            raise SystemExit(143)
        print(name, "val", r["final"]["val"]["score"], {e: r["final"][e]["score"] for e in gen.EXAMS},
              "start_unseen", r["start"]["unseen"]["score"], f"{r['train']['seconds']:.0f}s")


if __name__ == "__main__":
    main()
