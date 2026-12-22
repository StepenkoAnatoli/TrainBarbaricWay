"""Reload a finished run and show where it succeeds and fails on one exam.

    python -m train.inspect --scale smoke --seed 0 --arm C --exam unseen
"""
import argparse
from collections import Counter
from pathlib import Path

import torch

from model.net import Arm
from tasks import check1
from train.run import ROOT, Data, generate, get_core, load_checkpoint, load_config, pick_routes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exam", default="unseen")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--show", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config(args.scale)
    torch.set_num_threads(1)
    data = Data(cfg)
    seed_dir = Path(args.out) / args.scale / f"seed{args.seed}"
    core, _ = get_core(data, cfg, args.seed, seed_dir)
    arm = Arm(args.arm, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"])
    saved = load_checkpoint(seed_dir / args.arm / "ckpt")
    if saved is None:
        raise SystemExit("no finished run found; train it first")
    arm.load_state_dict(saved["model"])
    arm.eval()

    items = data.splits[args.exam]
    routes, _ = pick_routes(arm, core, data, items, args.exam)
    outputs, _ = generate(arm, core, data, items, routes, cfg)
    right, total, kinds, shown = Counter(), Counter(), Counter(), Counter()
    for item, out in zip(items, outputs):
        ok, _, answer = check1.grade(out, item)
        group = "unanswerable" if not item["answerable"] else item["task"]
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


if __name__ == "__main__":
    main()
