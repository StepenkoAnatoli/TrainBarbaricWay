"""Measure how much decoy_lines lengthens training examples, and the token budgets that give
cpu_m1_wide the same examples, optimizer steps and supervised tokens as cpu_m1 / cpu_m1_ctl.

No model is built or trained. It rebuilds the training pools exactly as train/run.py does
(core: lm_examples over gen.STYLES; arm M: encode_example routed by the arm), checks that the two
scales hold the same items in the same order with the same supervised tokens, then replays the
exact per-step sampling (random.Random(f"{seed}/core/{step}") and f"{seed}/{tag}/{step}") to find
where each budget stops.

    python experiments/arm_m_capacity/measure_budget.py [--base cpu_m1] [--wide cpu_m1_wide]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tasks import gen  # noqa: E402
from train.common import Data, encode_example, load_config, new_arm, run_tag  # noqa: E402
from train.run import lm_examples  # noqa: E402


def replay(pools, budget, seed, key, batch, routed):
    """Steps of train_loop until `budget` tokens; returns per-step (tokens, supervised, examples).
    routed: the arm step function draws a route with rng.choices even when there is one route;
    the core step function does not."""
    sizes = [len(p) for p in pools]
    steps, total = [], 0
    while total < budget:
        rng = random.Random(f"{seed}/{key}/{len(steps)}")
        route = rng.choices(range(len(pools)), weights=sizes)[0] if routed else 0
        rows = rng.sample(pools[route], min(batch, sizes[route]))
        t = sum(len(r["ids"]) for r in rows)
        steps.append((t, sum(r["supervised"] for r in rows), len(rows)))
        total += t
    return steps


def walk(pools, n, seed, key, batch, routed):
    """The same sampling for exactly n steps, on other pools (same items, other lengths)."""
    sizes = [len(p) for p in pools]
    out = []
    for step in range(n):
        rng = random.Random(f"{seed}/{key}/{step}")
        route = rng.choices(range(len(pools)), weights=sizes)[0] if routed else 0
        rows = rng.sample(pools[route], min(batch, sizes[route]))
        out.append((sum(len(r["ids"]) for r in rows), sum(r["supervised"] for r in rows), len(rows)))
    return out


def build(scale):
    cfg = load_config(scale)
    data = Data(cfg)
    core = lm_examples(data, data.splits["train"], cfg["max_len"], gen.STYLES)
    arm = new_arm("M", 0, data, cfg)
    pools, skipped = [[] for _ in arm.routes], 0
    for item in data.train:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is None:
            skipped += 1
        else:
            pools[arm.route_of(item)].append(ex)
    return cfg, data, core, pools, skipped


def mean(xs):
    return sum(xs) / len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cpu_m1")
    ap.add_argument("--wide", default="cpu_m1_wide")
    args = ap.parse_args()
    bcfg, bdata, bcore, bpools, bskip = build(args.base)
    wcfg, wdata, wcore, wpools, wskip = build(args.wide)

    # Same items, same order, same answers: only prompts may differ.
    same_items = [(i["id"], i["answer"]) for i in bdata.train] == [(i["id"], i["answer"]) for i in wdata.train]
    same_core = len(bcore) == len(wcore) and all(a["supervised"] - (a["plen"] - 1) == b["supervised"] - (b["plen"] - 1)
                                                 for a, b in zip(bcore, wcore))
    same_arm = [len(p) for p in bpools] == [len(p) for p in wpools] and all(
        a["supervised"] == b["supervised"] for p, q in zip(bpools, wpools) for a, b in zip(p, q))
    decoys = [i.get("decoys", 0) for i in wdata.train]

    out = {"base": args.base, "wide": args.wide, "decoy_lines": wcfg.get("decoy_lines", 0),
           "same_items_and_answers": same_items, "core_pool_aligned": same_core, "arm_pool_aligned": same_arm,
           "skipped_too_long": {"base": bskip, "wide": wskip},
           "mean_decoys_per_train_item": round(mean(decoys), 4),
           "vocabulary": {"base": len(bdata.itos), "wide": len(wdata.itos)}}
    pool_ratio = {}
    for name, b, w in (("core", bcore, wcore), ("arm", [e for p in bpools for e in p], [e for p in wpools for e in p])):
        mb, mw = mean([len(e["ids"]) for e in b]), mean([len(e["ids"]) for e in w])
        pool_ratio[name] = mw / mb
        out[f"{name}_pool_mean_len"] = {"base": round(mb, 3), "wide": round(mw, 3), "ratio": round(mw / mb, 5)}

    seeds = bcfg["seeds"]
    for name, key, bp, wp, budget_key, is_routed in (
            ("core", "core", [bcore], [wcore], "core_tokens", False),
            ("arm", run_tag("M", 1.0, "tokens"), bpools, wpools, "arm_tokens", True)):
        per_seed = {}
        for seed in seeds:
            k = "core" if name == "core" else key
            base = replay(bp, bcfg[budget_key], seed, k, bcfg["batch"], is_routed)
            n = len(base)
            wide = walk(wp, n, seed, k, wcfg["batch"], is_routed)
            cum_w = 0
            for t, _, _ in wide[:-1]:
                cum_w += t
            per_seed[seed] = {"steps": n, "examples": sum(e for _, _, e in base),
                              "supervised_base": sum(s for _, s, _ in base),
                              "supervised_wide_same_steps": sum(s for _, s, _ in wide),
                              "tokens_base": sum(t for t, _, _ in base),
                              "tokens_wide_same_steps": sum(t for t, _, _ in wide),
                              "wide_budget_interval": [cum_w + 1, cum_w + wide[-1][0]],
                              "sampled_ratio": round(sum(t for t, _, _ in wide) / sum(t for t, _, _ in base), 5)}
            at_cfg = replay(wp, wcfg[budget_key], seed, k, wcfg["batch"], is_routed)
            per_seed[seed]["wide_at_configured_budget"] = {
                "budget": wcfg[budget_key], "steps": len(at_cfg), "examples": sum(e for _, _, e in at_cfg),
                "supervised": sum(s for _, s, _ in at_cfg), "tokens": sum(t for t, _, _ in at_cfg),
                "matches_base": [x[1:] for x in at_cfg] == [x[1:] for x in wide] if name == "arm"
                else len(at_cfg) == n and sum(e for _, _, e in at_cfg) == per_seed[seed]["examples"]}
        lo = max(v["wide_budget_interval"][0] for v in per_seed.values())
        hi = min(v["wide_budget_interval"][1] for v in per_seed.values())
        out[name] = {"base_budget": bcfg[budget_key], "per_seed": per_seed,
                     "shared_exact_budget": [lo, hi] if lo <= hi else None,
                     "ratio_scaled_budget": round(bcfg[budget_key] * pool_ratio[name])}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
