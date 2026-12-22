"""Open the sealed final exams, but only after the validity gate has passed.

    python -m train.exam --scale smoke --budget ops

The gate (spec section 9): arm M must reach `gate_score` on the validation
split in at least 80% of its seeds, with at least `gate_seeds` seeds run.
Until then this command refuses to evaluate anything. Results go to their own
ledger, exam_ledger.jsonl, never into the training ledger.

Starting scores on the final exams are measured here too, by rebuilding each
arm's untrained starting weights, so no final exam is read before the gate.
"""
import argparse
import math
from pathlib import Path

import torch

from tasks import gen
from train.run import (ROOT, Data, check_fingerprint, evaluate_split, fingerprints, gate_passed, get_core,
                       load_checkpoint, load_config, new_arm, read_ledger, register, run_tag, source_hash)


class GateClosed(RuntimeError):
    """The validity gate has not passed, so the final exams stay sealed."""


def _runs(out, scale, budget_by):
    rows = read_ledger(Path(out) / scale / "ledger.jsonl")
    latest = {}
    for row in rows:
        if row.get("budget_by") == budget_by and row.get("pool_frac") == 1.0:
            latest[row["run_id"]] = row
    return list(latest.values())


def gate(runs, cfg):
    """(passed, explanation) for the validity gate over the plain model's seeds.

    The threshold and seed count come only from the config file, which is part
    of every run's fingerprint: changing them makes every existing run refused.
    There is deliberately no way to pass a different threshold in code.
    """
    plain = [r for r in runs if r["arm"] == "M"]
    passing = sum(gate_passed(r, cfg) for r in plain)
    needed = math.ceil(0.8 * len(plain))
    ok = len(plain) >= cfg["gate_seeds"] and passing >= needed
    return ok, (f"arm M reached {cfg['gate_score']} on validation in {passing} of {len(plain)} seeds; "
                f"the gate needs at least {cfg['gate_seeds']} seeds with 80% of them passing.")


def run_exams(scale, out, budget_by="ops"):
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    runs = _runs(out, scale, budget_by)
    ok, why = gate(runs, cfg)
    if not ok:
        raise GateClosed("Final exams stay sealed: " + why)
    data = Data(cfg)
    source = source_hash()
    ledger_path = Path(out) / scale / "exam_ledger.jsonl"
    results = []
    for run in sorted(runs, key=lambda r: (r["arm"], r["seed"])):
        name, seed = run["arm"], run["seed"]
        tag = run_tag(name, 1.0, budget_by)
        seed_dir = Path(out) / scale / f"seed{seed}"
        core_fp, run_fp = fingerprints(cfg, data, seed, name, tag, 1.0, budget_by, source)
        check_fingerprint(run, run_fp, f"run {run['run_id']}")
        core, _ = get_core(data, cfg, seed, seed_dir, core_fp)
        arm = new_arm(name, seed, data, cfg).eval()
        start = {e: evaluate_split(arm, core, data, e, cfg) for e in gen.EXAMS}
        saved = load_checkpoint(seed_dir / tag / "ckpt")
        check_fingerprint(saved, run_fp, f"checkpoint of {run['run_id']}")
        arm.load_state_dict(saved["model"])
        arm.eval()
        final = {e: evaluate_split(arm, core, data, e, cfg) for e in gen.EXAMS}
        hours = run["train"]["seconds"] / 3600
        gain = final["unseen"]["score"] - start["unseen"]["score"]
        result = {"run_id": run["run_id"], "fingerprint": run_fp, "arm": name, "seed": seed,
                  "budget_by": budget_by, "gate": why, "start": start, "final": final,
                  "unseen_gain_points": round(gain, 2),
                  "unseen_gain_per_hour": round(gain / hours, 2) if hours else None}
        register(ledger_path, result)
        results.append(result)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--budget", choices=("tokens", "ops"), default="ops")
    args = ap.parse_args()
    try:
        results = run_exams(args.scale, args.out, args.budget)
    except GateClosed as closed:
        raise SystemExit(str(closed))
    for r in results:
        print(r["run_id"], {e: r["final"][e]["score"] for e in gen.EXAMS}, "unseen gain", r["unseen_gain_points"])


if __name__ == "__main__":
    main()
