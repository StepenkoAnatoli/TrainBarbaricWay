"""Reload a finished run and show where it succeeds and fails on one exam.

    python -m train.inspect --scale smoke --seed 0 --arm C --exam dev_unseen

Only the validation split and the development exams can be inspected. The
final exams are sealed until the validity gate passes (train/exam.py).
"""
import argparse
from collections import Counter
from pathlib import Path

import torch

from model.net import Arm
from tasks import check1
from tasks import gen
from train.run import ROOT, Data, generate, load_checkpoint, load_config, paired, route_weights, run_tag


def _load_core(data, cfg, seed, seed_dir):
    """Load a finished core without retraining or fingerprint checks: inspection only."""
    from model.net import Core
    saved = torch.load(seed_dir / "core.pt", weights_only=False)
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    core.load_state_dict(saved["model"])
    core.eval()
    return core


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exam", default="dev_unseen")
    ap.add_argument("--budget", default="tokens", help="tokens or ops: which run to load")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--show", type=int, default=4)
    args = ap.parse_args()
    if args.exam in gen.EXAMS:
        raise SystemExit(f"{args.exam} is a sealed final exam. Inspect dev_{args.exam} instead.")

    cfg = load_config(args.scale)
    torch.set_num_threads(1)
    data = Data(cfg)
    seed_dir = Path(args.out) / args.scale / f"seed{args.seed}"
    core = _load_core(data, cfg, args.seed, seed_dir)
    arm = Arm(args.arm, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"],
              core_shape=(cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]),
              bind=cfg.get("bind_head", False))
    saved = load_checkpoint(seed_dir / run_tag(args.arm, 1.0, args.budget) / "ckpt")
    if saved is None:
        raise SystemExit("no finished run found; train it first")
    arm.load_state_dict(saved["model"])
    arm.eval()

    items = data.splits[args.exam]
    weights = route_weights(arm, core, data, items, cfg["eval_batch"])
    outputs, _ = generate(arm, core, data, items, weights, cfg)
    single = [check1.grade(out, item) for item, out in zip(items, outputs)]
    grades = paired(items, single)  # check items count only with their twin, as in scoring
    right, total, kinds, shown, verdicts = Counter(), Counter(), Counter(), Counter(), Counter()
    for item, out, graded, alone in zip(items, outputs, grades, single):
        _, _, answer, _, ok = graded
        if item["task"] == "check" and item["answerable"]:
            truth = "right proposal" if item["wrong_step"] is None else "wrong proposal"
            verdicts[(truth, "said ok" if answer == "ok" else "said wrong" if answer.startswith("wrong") else "other",
                      "grounded alone" if alone[4] else "not grounded alone")] += 1
        group = ("unanswerable" if not item["answerable"] else item["task"]) + f" ({item['form']})"
        total[group] += 1
        right[group] += ok
        if not ok:
            kinds["declined" if answer.startswith("missing") else "program error" if answer == "error"
                  else "no answer" if answer == "none" else "wrong value"] += 1
            if shown[group] < args.show:
                shown[group] += 1
                print(f"[{group}] {' '.join(item['prompt'])}\n    wrote: {' '.join(out)}\n    read as: {answer}   truth: {item['answer']}")
    print()
    for group in sorted(total):
        print(f"{group:13s} {right[group]:3d} / {total[group]:3d}")
    print("failures:", dict(kinds))
    if verdicts:
        print("check items, one at a time (before pair scoring):")
        for key in sorted(verdicts):
            print("   ", " / ".join(key), verdicts[key])


if __name__ == "__main__":
    main()
