"""EXP-002a measurement (PLAN.md): solve and plan scores on development-only control sets.

    python -I experiments/exp002_width/probe.py runs/exp002            # every finished run
    python -I experiments/exp002_width/probe.py runs/exp002 --decide   # also apply the decision rule

Writes experiments/exp002_width/results.jsonl, one line per run, and prints them.
The sets are built here, in memory, from the generator; no generator file is changed and
the sealed final exams are never built.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.net import Core  # noqa: E402
from tasks import check1, gen  # noqa: E402
from train import common, evaluate as ev  # noqa: E402

N = 300
TASKS = ("solve", "plan")
OUT = ROOT / "experiments" / "exp002_width" / "results.jsonl"


def all_rules(item, rng):
    """The same item with every rule of its profession printed (unused ones in the item's form)."""
    cut = item["prompt"].index("facts")
    lines = [gen.render_rule(n, f, item["form"]) for n, f in gen.instantiate(item["chain"])]
    for t in gen.by_prof(item["prof"]):
        if t.name not in item["chain"]:
            lines.append(gen.render_rule(t.name, [t.slot if x == "X" else x for x in t.formula], item["form"]))
    rng.shuffle(lines)
    prompt = ["rules", ":"]
    for line in lines:
        prompt += line + ["."]
    return dict(item, prompt=prompt + item["prompt"][cut:])


def make_set(label, chains, hi, taken, widen=False):
    """N answerable solve/plan items on these chains, none sharing an instance with `taken`."""
    items, attempt = [], 0
    while len(items) < N:
        rng = random.Random(f"exp002a/{label}/{attempt}")
        attempt += 1
        if attempt > N * 200:
            raise RuntimeError(f"cannot build {N} fresh items for {label}")
        item = gen.make_item(rng.choice(chains), rng.choice(TASKS), rng, hi=hi)
        key = gen.canonical(item)
        if key in taken:
            continue
        taken.add(key)
        item["id"], item["split"], item["pair"] = f"{label}-{len(items)}", label, None
        items.append(all_rules(item, rng) if widen else item)
    return items


def control_sets(data):
    taken = {gen.canonical(i) for split in data.splits.values() for i in split}
    seen = gen.split_specs()["seen"]["chains"]
    by_depth = {d: [c for c in seen if len(c) == d] for d in (1, 2)}
    return {
        "plain1": make_set("plain1", by_depth[1], 99, taken),
        "plain2": make_set("plain2", by_depth[2], 99, taken),
        "three1": make_set("three1", by_depth[1], 99, taken, widen=True),
        "three2": make_set("three2", by_depth[2], 99, taken, widen=True),
        "deep": make_set("deep", gen.train_triples(), 99, taken),
        "big": make_set("big", seen, 999, taken),
    }


def rule_lines(item):
    return item["prompt"][:item["prompt"].index("facts")].count(".")


def load(seed_dir, cfg, data, name, seed):
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    core.load_state_dict(torch.load(seed_dir / "core.pt", weights_only=False)["model"])
    arm = common.new_arm(name, seed, data, cfg)
    arm.load_state_dict(torch.load(seed_dir / name / "ckpt" / "latest.pt", weights_only=False)["model"])
    return core.eval(), arm.eval()


def score(arm, core, data, items, cfg):
    weights = ev.route_weights(arm, core, data, items, cfg["eval_batch"])
    outs, _ = ev.generate(arm, core, data, items, weights, cfg)
    hit = defaultdict(lambda: [0, 0])
    for item, out in zip(items, outs):
        grounded = check1.grade(out, item)[4]
        hit[item["task"]][0] += grounded
        hit[item["task"]][1] += 1
    return {t: hit[t] for t in TASKS}


def finished_runs(out):
    for result in sorted(Path(out).glob("*/seed*/*/result.json")):
        r = json.loads(result.read_text())
        yield r["scale"], r["seed"], r["arm"], result.parent.parent, r


def rate(cells):
    got = sum(c[0] for c in cells)
    n = sum(c[1] for c in cells)
    return 100.0 * got / n if n else 0.0


def decide(rows):
    """PLAN.md's rule, per arm, on solve items."""
    verdicts = {}
    by = {(r["scale"], r["arm"], r["seed"]): r for r in rows}
    for arm in sorted({r["arm"] for r in rows}):
        seeds = sorted(s for (sc, a, s) in by if sc == "smoke_wide" and a == arm)
        checks = []
        for s in seeds:
            wide, base = by[("smoke_wide", arm, s)], by.get(("smoke", arm, s))
            three = rate([wide["sets"]["three1"]["solve"], wide["sets"]["three2"]["solve"]])
            plain = rate([wide["sets"]["plain1"]["solve"], wide["sets"]["plain2"]["solve"]])
            base_plain = rate([base["sets"]["plain1"]["solve"], base["sets"]["plain2"]["solve"]]) if base else None
            checks.append({"seed": s, "three_solve": round(three, 1), "plain_solve": round(plain, 1),
                           "baseline_plain_solve": None if base_plain is None else round(base_plain, 1),
                           "half_kept": three >= plain / 2,
                           "plain_held": base_plain is not None and plain >= base_plain - 10})
        if len(checks) < 3 or any(c["baseline_plain_solve"] is None for c in checks):
            verdict = "incomplete"
        elif all(c["half_kept"] and c["plain_held"] for c in checks):
            verdict = "positive"
        elif all(c["three_solve"] < 20 for c in checks):
            verdict = "negative"
        else:
            verdict = "inconclusive"
        verdicts[arm] = {"verdict": verdict, "seeds": checks}
    return verdicts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="run folder, e.g. runs/exp002")
    ap.add_argument("--decide", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    cache = {}
    rows = []
    for scale, seed, name, seed_dir, result in finished_runs(args.out):
        cfg = common.load_config(scale)
        if scale not in cache:
            data = common.Data(cfg)
            cache[scale] = (data, control_sets(common.Data(dict(cfg, decoy_lines=0))))
        data, sets = cache[scale]
        core, arm = load(seed_dir, cfg, data, name, seed)
        row = {"scale": scale, "arm": name, "seed": seed, "run_id": result["run_id"],
               "fingerprint": result["fingerprint"],
               "train_rule_lines": dict(sorted(
                   {k: sum(1 for i in data.splits["train"] if rule_lines(i) == k) for k in range(1, 6)}.items())),
               "sets": {k: score(arm, core, data, v, cfg) for k, v in sets.items()},
               "dev": {e: result["final"][e]["score"] for e in ["val"] + gen.DEV_EXAMS}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if args.decide:
        print(json.dumps(decide(rows), indent=1))


if __name__ == "__main__":
    main()
