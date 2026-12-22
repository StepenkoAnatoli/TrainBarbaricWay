"""Open the sealed final exams, but only after the validity gate has passed.

    python -m train.exam --scale smoke --budget ops

The gate (spec section 9): arm M must reach `gate_score` on the validation
split in at least 80% of its seeds, with at least `gate_seeds` seeds run.

No recorded score is trusted. Before deciding the gate this command:
1. finds every finished run on disk for the scale and budget, and requires
   each one to match the current settings and source code;
2. requires the ledger to hold exactly one identical record for each of them;
3. reloads every arm M model from its fingerprinted checkpoint and measures
   its validation score again. The gate is decided on these measurements, and
   a measurement that differs from the recorded score stops everything.

Only then are the final exams generated, for the first time in the
experiment, and evaluated. Their results go to exam_ledger.jsonl.

What this protects against: opening the final exams by mistake, and passing
the gate by editing recorded results. It cannot protect against someone who
edits the code itself; that changes the source fingerprint, so every run
would have to be trained again under the new code.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from model.net import ARMS
from tasks import gen
from train.run import (ROOT, Data, Mismatch, evaluate_split, fingerprints, get_core, load_checkpoint, load_config,
                       new_arm, register, repaired_ledger, run_tag, sha, source_hash)


class GateClosed(RuntimeError):
    """The validity gate has not passed, so the final exams stay sealed."""


class EvidenceMismatch(GateClosed):
    """The runs on disk, the ledger and the measured scores do not agree."""


def gate(scores, cfg):
    """(passed, explanation) from arm M's measured validation scores, one per seed.

    The threshold and seed count come only from the config file, which is part
    of every run's fingerprint. There is deliberately no way to pass others in.
    """
    passing = sum(score >= cfg["gate_score"] for score in scores)
    ok = len(scores) >= cfg["gate_seeds"] and passing >= math.ceil(0.8 * len(scores))
    return ok, (f"arm M reached {cfg['gate_score']} on validation in {passing} of {len(scores)} seeds "
                f"(measured again from the saved models); the gate needs at least {cfg['gate_seeds']} seeds "
                f"with 80% of them passing.")


def _evidence(out, scale, budget_by, cfg, data, source):
    """Finished runs that the disk, the ledger and the current code all agree on."""
    base = Path(out) / scale
    found = []
    for seed_dir in sorted(base.glob("seed*")):
        seed = int(seed_dir.name[4:])
        for name in sorted(ARMS):
            tag = run_tag(name, 1.0, budget_by, cfg.get("copy", False))
            path = seed_dir / tag / "result.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            core_fp, run_fp = fingerprints(cfg, data, seed, name, tag, 1.0, budget_by, source)
            if result.get("fingerprint") != run_fp or result.get("run_id") != f"{scale}-seed{seed}-{tag}" \
                    or result.get("arm") != name or result.get("seed") != seed:
                raise Mismatch(f"{path} was made with other settings, data or code. Retrain it or move it away.")
            found.append((result, core_fp, run_fp, seed_dir, tag))
    current = {fp for _, _, fp, _, _ in found}
    ledger = [r for r in repaired_ledger(base / "ledger.jsonl") if r.get("fingerprint") in current]
    for result, _, run_fp, _, _ in found:
        matches = [r for r in ledger if r.get("fingerprint") == run_fp]
        if len(matches) != 1:
            raise EvidenceMismatch(f"the ledger holds {len(matches)} records for {result['run_id']}, not one")
        if sha(matches[0]) != sha(result):
            raise EvidenceMismatch(f"the ledger record for {result['run_id']} differs from its result.json")
    return found


def run_exams(scale, out, budget_by="ops"):
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = Data(cfg)
    if set(gen.EXAMS) & set(data.splits):
        raise RuntimeError("the training data loader holds a final exam; the seal is broken")
    source = source_hash()
    found = _evidence(out, scale, budget_by, cfg, data, source)

    models, measured = {}, []
    for result, core_fp, run_fp, seed_dir, tag in found:
        core, _ = get_core(data, cfg, result["seed"], seed_dir, core_fp)
        saved = load_checkpoint(seed_dir / tag / "ckpt")
        if saved is None or saved.get("fingerprint") != run_fp:
            raise Mismatch(f"the checkpoint of {result['run_id']} is missing or was made with other code")
        arm = new_arm(result["arm"], result["seed"], data, cfg)
        arm.load_state_dict(saved["model"])
        arm.eval()
        models[result["run_id"]] = (core, arm)
        if result["arm"] == "M":
            score = evaluate_split(arm, core, data, "val", cfg)["score"]
            if score != result["final"]["val"]["score"]:
                raise EvidenceMismatch(f"{result['run_id']} measures {score} on validation but records "
                                       f"{result['final']['val']['score']}")
            measured.append(score)
    ok, why = gate(measured, cfg)
    if not ok:
        raise GateClosed("Final exams stay sealed: " + why)

    finals = gen.build_final(cfg["data_seed"], cfg["n_exam"], data.splits)
    final_hashes = {k: sha([[i["prompt"], i["answer"]] for i in v]) for k, v in finals.items()}
    data.splits.update(finals)
    ledger_path = Path(out) / scale / "exam_ledger.jsonl"
    results = []
    for result, _, run_fp, _, _ in sorted(found, key=lambda f: (f[0]["arm"], f[0]["seed"])):
        core, arm = models[result["run_id"]]
        name, seed = result["arm"], result["seed"]
        final = {e: evaluate_split(arm, core, data, e, cfg) for e in gen.EXAMS}
        untrained = new_arm(name, seed, data, cfg).eval()
        start = {e: evaluate_split(untrained, core, data, e, cfg) for e in gen.EXAMS}
        hours = result["train"]["seconds"] / 3600
        gain = final["unseen"]["score"] - start["unseen"]["score"]
        record = {"run_id": result["run_id"], "fingerprint": run_fp, "arm": name, "seed": seed,
                  "budget_by": budget_by, "gate": why, "final_exam_hashes": final_hashes,
                  "start": start, "final": final, "unseen_gain_points": round(gain, 2),
                  "unseen_gain_per_hour": round(gain / hours, 2) if hours else None}
        register(ledger_path, record)
        results.append(record)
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
