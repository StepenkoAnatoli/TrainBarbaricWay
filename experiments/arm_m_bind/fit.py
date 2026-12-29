"""Teacher-forced fit on training items: the first --n answerable solve items of the training pool, as trained (all
names random in cpu_m1_rn and cpu_m1_bind). Accuracy by role, as in experiments/arm_m_rn/probes.py (for a bind arm an
operand is right if the head's copy is the right number). Reads checkpoints only.

    python experiments/arm_m_bind/fit.py --scale cpu_m1_bind --seed 0 --out runs
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "arm_m_rn"))
sys.path.insert(0, str(ROOT / "experiments" / "arm_m_capacity"))

import torch  # noqa: E402

import probes  # noqa: E402
from model.net import Arm  # noqa: E402
from train.inspect import _load_core  # noqa: E402
from train.run import Data, load_checkpoint, load_config, run_tag  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    cfg = load_config(args.scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = Data(cfg)
    seed_dir = Path(args.out) / args.scale / f"seed{args.seed}"
    core = _load_core(data, cfg, args.seed, seed_dir)
    arm = Arm("M", len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"],
              core_shape=(cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]), bind=cfg.get("bind_head", False))
    arm.load_state_dict(load_checkpoint(seed_dir / run_tag("M", 1.0, "tokens") / "ckpt")["model"])
    arm.eval()
    items = [i for i in data.splits["train"] if i.get("random_names") and i["answerable"]
             and i["task"] == "solve"][:args.n]
    print(json.dumps({"scale": args.scale, "seed": args.seed, "items": len(items),
                      "teacher_forced": probes.teacher_forced(arm, core, data, items, cfg)}))


if __name__ == "__main__":
    main()
