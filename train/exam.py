"""Open the sealed final exams, but only after the validity gate has passed.

    python -m train.exam --scale full --budget ops --secret-file /path/outside/repo
    python -m train.exam --make-secret /path/outside/repo   # owner, once, before training

The gate (spec section 9): arm M must reach `gate_score` on the validation
split in at least 80% of the seeds listed in the config's `seeds`. A second
gate (spec 19.3) then needs arm M to beat the guessing floor of the
development-transfer exam by `transfer_margin` points in 80% of those seeds.

No recorded score is trusted, and no folder is taken at its word:
1. The run folder is inventoried. It may hold only the ledgers and one folder
   per listed seed, named exactly `seed<N>`. Each seed folder may hold only
   its core and run folders with recognised names. Anything else, such as a
   copied `seed00`, a half-finished run or a stray file, stops everything.
2. Every finished run must match the current training settings and code, and
   be scored under the current evaluation code and settings (spec 20.7; after
   an evaluation-only change, `python -m train.run --rescore` first). Every
   listed seed must have all six arms for the budget being examined.
3. The ledger must hold exactly one identical record for each finished run,
   and no current record without a run on disk.
4. Every checkpoint's weights must hash to the value in its result.
5. Every arm M model is reloaded and its validation score measured again.
   The gate is decided on these measurements; any difference from the
   recorded score stops everything.

Only after the gate passes is the owner's secret needed. The final exams are
drawn from a stream keyed by that secret, so without it they cannot be
produced at all, by this command or by any other code. The secret is checked
against the SHA-256 commitment in the config, which is part of every run's
fingerprint, so the exams were fixed before training began.

What this protects against: opening the final exams by mistake, passing the
gate by editing or copying recorded results, and anyone without the secret
seeing the final exams. It cannot protect against someone who holds the
secret and also edits the code; editing the code changes the source
fingerprint, so every run would have to be trained again.
"""
import argparse
import json
import math
import re
import secrets
from pathlib import Path

import torch

from model.net import ARMS
from train import common
from tasks import floors, gen
from train.run import (ROOT, Data, Mismatch, eval_fingerprint, evaluate_split, fingerprints, get_core,
                       load_checkpoint, load_config, new_arm, register, repaired_ledger, run_tag, sha,
                       state_hash, train_source_hash)

TAG = re.compile(r"(?P<arm>[A-Z])(?:-pool(?P<pool>[0-9.]+))?(?:-(?P<budget>ops))?")
TOP_LEVEL_FILES = {"ledger.jsonl", "ledger.jsonl.lock", "ledger.jsonl.partial",
                   "exam_ledger.jsonl", "exam_ledger.jsonl.lock", "exam_ledger.jsonl.partial"}
SEED_LEVEL = {"core.pt", "core_ckpt"}


class GateClosed(RuntimeError):
    """The validity gate has not passed, so the final exams stay sealed."""


class EvidenceMismatch(GateClosed):
    """The runs on disk, the ledger and the measured scores do not agree."""


class SecretRefused(GateClosed):
    """The gate passed, but the owner's final-exam secret is missing or wrong."""


def gate(scores, cfg):
    """(passed, explanation) from arm M's measured validation scores, one per listed seed.

    The threshold and the seed list come only from the config file, which is
    part of every run's fingerprint. There is deliberately no way to pass others in.
    """
    seeds = len(cfg["seeds"])
    passing = sum(score >= cfg["gate_score"] for score in scores)
    ok = len(scores) == seeds and passing >= math.ceil(0.8 * seeds)
    return ok, (f"arm M reached {cfg['gate_score']} on validation in {passing} of {len(scores)} seeds "
                f"(measured again from the saved models); the gate needs all {seeds} listed seeds "
                f"with 80% of them passing.")


def transfer_gate(scores, floor, cfg):
    """(passed, explanation) for the second gate: arm M beats guessing on an unfamiliar profession.

    Spec 19.3. `scores` are arm M's grounded dev_transfer scores, measured
    again from the saved models; `floor` is the grounded guessing floor of
    the same exam. The margin comes only from the config.
    """
    seeds = len(cfg["seeds"])
    need = floor + cfg["transfer_margin"]
    passing = sum(score >= need for score in scores)
    ok = len(scores) == seeds and passing >= math.ceil(0.8 * seeds)
    return ok, (f"arm M reached {need:g} (guessing floor {floor:g} plus {cfg['transfer_margin']}) on the "
                f"development-transfer exam in {passing} of {len(scores)} seeds; the second gate needs 80%.")


def _inventory(base, cfg):
    """Every finished run folder under `base`, after refusing anything unexpected."""
    if not base.exists():
        return []
    allowed_seeds = {f"seed{n}": n for n in cfg["seeds"]}
    runs = []
    for entry in sorted(base.iterdir()):
        if entry.name in TOP_LEVEL_FILES and entry.is_file():
            continue
        if entry.name not in allowed_seeds or not entry.is_dir():
            raise EvidenceMismatch(f"unexpected entry {entry} (allowed: the ledgers and {sorted(allowed_seeds)})")
        seed = allowed_seeds[entry.name]
        for item in sorted(entry.iterdir()):
            if item.name in SEED_LEVEL:
                continue
            match = TAG.fullmatch(item.name)
            if not item.is_dir() or not match or match["arm"] not in ARMS:
                raise EvidenceMismatch(f"unexpected entry {item}")
            if not (item / "result.json").exists():
                raise EvidenceMismatch(f"{item} is an unfinished run; finish it or move it away")
            pool = float(match["pool"]) if match["pool"] else 1.0
            budget = match["budget"] or "tokens"
            if run_tag(match["arm"], pool, budget) != item.name:
                raise EvidenceMismatch(f"{item} is not named the way the training command names runs")
            runs.append({"seed": seed, "arm": match["arm"], "pool": pool, "budget": budget, "folder": item})
    return runs


def _evidence(out, scale, budget_by, cfg, data, source):
    """The finished runs to examine, after checking the inventory, the ledger and the weights."""
    base = Path(out) / scale
    inventory = _inventory(base, cfg)
    checked, current = [], set()
    for run in inventory:
        result = json.loads((run["folder"] / "result.json").read_text())
        core_fp, run_fp = common.fingerprints(cfg, data, run["seed"], run["arm"], run["folder"].name,
                                       run["pool"], run["budget"], source)
        expected_id = f"{scale}-seed{run['seed']}-{run['folder'].name}"
        if result.get("fingerprint") != run_fp or result.get("run_id") != expected_id \
                or result.get("arm") != run["arm"] or result.get("seed") != run["seed"]:
            raise Mismatch(f"{run['folder']} was made with other settings, data or code. Retrain it or move it away.")
        if result.get("eval_fingerprint") != common.eval_fingerprint(run_fp, cfg):
            raise Mismatch(f"{run['folder']} was scored with other evaluation code or settings. "
                           f"Run `python -m train.run --scale {scale} --rescore` first.")
        current.add(run_fp)
        checked.append(dict(run, result=result, core_fp=core_fp, run_fp=run_fp))
    ids = [c["result"]["run_id"] for c in checked]
    if len(ids) != len(set(ids)):
        raise EvidenceMismatch("two run folders claim the same run")

    ledger = repaired_ledger(base / "ledger.jsonl")
    for c in checked:
        matches = [r for r in ledger if r.get("fingerprint") == c["run_fp"]
                   and r.get("eval_fingerprint") == c["result"]["eval_fingerprint"]]
        if len(matches) != 1:
            raise EvidenceMismatch(f"the ledger holds {len(matches)} records for {c['result']['run_id']}, not one")
        if sha(matches[0]) != sha(c["result"]):
            raise EvidenceMismatch(f"the ledger record for {c['result']['run_id']} differs from its result.json")
    known = {c["result"]["run_id"] for c in checked}
    for record in ledger:
        if record.get("run_id", "").startswith(f"{scale}-") and record.get("train_hash") == source \
                and record.get("run_id") not in known:
            raise EvidenceMismatch(f"the ledger lists {record.get('run_id')} but no such run is on disk")

    chosen = [c for c in checked if c["budget"] == budget_by and c["pool"] == 1.0]
    for seed in cfg["seeds"]:
        arms = sorted(c["arm"] for c in chosen if c["seed"] == seed)
        if arms != sorted(ARMS):
            raise GateClosed(f"seed {seed} has arms {arms} at budget {budget_by}; every listed seed needs all six")
    return chosen


def _load_secret(path, cfg):
    if cfg.get("final_commitment") is None:
        raise SecretRefused("this scale has no sealed final exams (final_commitment is null in the config)")
    if path is None:
        raise SecretRefused("the gate passed; the owner's secret file is needed to draw the final exams")
    secret = Path(path).read_text().strip()
    if gen.commitment(secret) != cfg["final_commitment"]:
        raise SecretRefused("the secret does not match the commitment in the config")
    return secret


def run_exams(scale, out, budget_by="ops", secret_file=None):
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = Data(cfg)
    if set(gen.EXAMS) & set(data.splits):
        raise RuntimeError("the training data loader holds a final exam; the seal is broken")
    from train import common
    source = common.train_source_hash()
    chosen = _evidence(out, scale, budget_by, cfg, data, source)

    models, measured, transfer = {}, [], []
    for c in sorted(chosen, key=lambda c: (c["arm"], c["seed"])):
        result = c["result"]
        core, _ = get_core(data, cfg, c["seed"], c["folder"].parent, c["core_fp"])
        saved = load_checkpoint(c["folder"] / "ckpt")
        if saved is None or saved.get("fingerprint") != c["run_fp"]:
            raise Mismatch(f"the checkpoint of {result['run_id']} is missing or was made with other code")
        if state_hash(saved["model"]) != result.get("checkpoint_sha"):
            raise EvidenceMismatch(f"the weights in {result['run_id']}'s checkpoint are not the ones it recorded")
        arm = new_arm(c["arm"], c["seed"], data, cfg)
        arm.load_state_dict(saved["model"])
        arm.eval()
        models[result["run_id"]] = (core, arm)
        if c["arm"] == "M":
            score = evaluate_split(arm, core, data, "val", cfg)["score"]
            if score != result["final"]["val"]["score"]:
                raise EvidenceMismatch(f"{result['run_id']} measures {score} on validation but records "
                                       f"{result['final']['val']['score']}")
            measured.append(score)
            stats = evaluate_split(arm, core, data, "dev_transfer", cfg)
            if stats["score"] != result["final"]["dev_transfer"]["score"]:
                raise EvidenceMismatch(f"{result['run_id']} measures {stats['score']} on dev_transfer but records "
                                       f"{result['final']['dev_transfer']['score']}")
            transfer.append(stats["score"])
    ok, why = gate(measured, cfg)
    if not ok:
        raise GateClosed("Final exams stay sealed: " + why)
    floor = floors.guessing_floor(data.splits["dev_transfer"])["grounded"]
    ok, why_transfer = transfer_gate(transfer, floor, cfg)
    if not ok:
        raise GateClosed("Final exams stay sealed by the second gate: " + why_transfer)
    why = why + " " + why_transfer

    secret = _load_secret(secret_file, cfg)
    finals = gen.build_final(cfg["data_seed"], cfg["n_exam"], data.splits, secret)
    final_hashes = {k: sha([[i["prompt"], i["answer"]] for i in v]) for k, v in finals.items()}
    data.splits.update(finals)
    ledger_path = Path(out) / scale / "exam_ledger.jsonl"
    results = []
    for c in sorted(chosen, key=lambda c: (c["arm"], c["seed"])):
        result = c["result"]
        core, arm = models[result["run_id"]]
        final = {e: evaluate_split(arm, core, data, e, cfg) for e in gen.EXAMS}
        untrained = new_arm(c["arm"], c["seed"], data, cfg).eval()
        start = {e: evaluate_split(untrained, core, data, e, cfg) for e in gen.EXAMS}
        hours = result["train"]["seconds"] / 3600
        # The primary metric uses the reordered rule form (spec 20.3); the same-order gain is reported beside it.
        gains = {f: round(final["unseen"]["score_by_form"][f] - start["unseen"]["score_by_form"][f], 2)
                 for f in gen.FORMS}
        record = {"run_id": result["run_id"], "fingerprint": c["run_fp"],
                  "eval_fingerprint": result["eval_fingerprint"], "arm": c["arm"], "seed": c["seed"],
                  "budget_by": budget_by, "gate": why, "final_exam_hashes": final_hashes,
                  "start": start, "final": final, "unseen_gain_points": gains["reordered"],
                  "unseen_gain_points_words": gains["words"],
                  "unseen_gain_per_hour": round(gains["reordered"] / hours, 2) if hours else None}
        register(ledger_path, record)
        results.append(record)
    return results


def make_secret(path):
    """Write a new secret to `path` (outside the repository) and return its commitment."""
    path = Path(path).resolve()
    if ROOT.resolve() in path.parents or path == ROOT.resolve():
        raise SystemExit("keep the secret outside the repository")
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting a secret")
    secret = secrets.token_hex(32)
    path.write_text(secret + "\n")
    path.chmod(0o600)
    return gen.commitment(secret)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--budget", choices=("tokens", "ops"), default="ops")
    ap.add_argument("--secret-file", default=None, help="the owner's final-exam secret, kept outside the repository")
    ap.add_argument("--make-secret", metavar="PATH", default=None,
                    help="owner only: write a new secret to PATH and print the commitment for the config")
    args = ap.parse_args()
    if args.make_secret:
        print("final_commitment:", make_secret(args.make_secret))
        print("Put this value in the config's final_commitment before any training. Never share the file.")
        return
    try:
        results = run_exams(args.scale, args.out, args.budget, args.secret_file)
    except GateClosed as closed:
        raise SystemExit(str(closed))
    for r in results:
        print(r["run_id"], {e: r["final"][e]["score"] for e in gen.EXAMS}, "unseen gain", r["unseen_gain_points"])


if __name__ == "__main__":
    main()
