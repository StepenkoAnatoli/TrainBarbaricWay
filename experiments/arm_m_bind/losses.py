"""The two parts of arm M's training loss, apart, on a finished run: the language-model loss (mean next-token
cross-entropy over the answer tokens the module writes, as trained) and, for a bind arm, the bind loss (mean
cross-entropy of the head's choice per operand). On validation (every encodable item), on validation renamed with
training-pool names (as diagnose.py), and on the first --train-n training examples, as trained. Reads checkpoints only.

    python experiments/arm_m_bind/losses.py --scale cpu_m1_bind --seed 0 --out runs
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "arm_m_capacity"))

import torch  # noqa: E402

import diagnose as dg  # noqa: E402

from model.net import Arm  # noqa: E402
from train.common import bind_targets, encode_example  # noqa: E402
from train.inspect import _load_core  # noqa: E402
from train.common import pad  # noqa: E402
from train.run import Data, bind_loss, load_checkpoint, load_config, run_tag  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tasks import gen  # noqa: E402


@torch.no_grad()
def component_losses(arm, core, exs, batch):
    """Mean LM loss per supervised token and mean bind loss per operand, over `exs`, as in training."""
    lm, tokens, bind, operands = 0.0, 0, 0.0, 0
    for start in range(0, len(exs), batch):
        rows = exs[start:start + batch]
        x = pad([r["ids"] for r in rows])
        labels = pad([r["labels"] for r in rows], -100)
        logp, h = arm.mods[0](core.features(x), x, hidden=True)
        lm += float(F.nll_loss(logp.reshape(-1, logp.shape[-1]), labels.reshape(-1), ignore_index=-100,
                               reduction="sum"))
        tokens += int((labels != -100).sum())
        if arm.binds:
            n = sum(len(r["bind"][0]) for r in rows)
            if n:
                bind += float(bind_loss(arm.mods[0].bind, h, rows)) * n
                operands += n
    out = {"lm": round(lm / tokens, 5), "tokens": tokens, "examples": len(exs)}
    if arm.binds:
        out.update(bind=round(bind / operands, 5), operands=operands, total=round(lm / tokens + bind / operands, 5))
    return out


def examples(data, items, arm, cfg):
    out = []
    for item in items:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is not None:
            if arm.binds:
                ex["bind"] = bind_targets(item, item["prompt"] + gen.target_for(item, arm.style)[0], ex["plen"])
            out.append(ex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--train-n", type=int, default=2000)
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
    report = {"scale": args.scale, "seed": args.seed}
    sets = (("val", data.splits["val"]), ("val_poolnames", dg.pool_renamed(data.splits["val"])[0]),
            ("train", data.train[:args.train_n]))
    for name, items in sets:
        report[name] = component_losses(arm, core, examples(data, items, arm, cfg), cfg["eval_batch"])
    print(json.dumps(report))


if __name__ == "__main__":
    main()
