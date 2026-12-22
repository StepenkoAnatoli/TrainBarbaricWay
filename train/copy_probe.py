"""Mechanism check for the EXP-002 copy head (SPEC section 7.1).

    python -m train.copy_probe --scale exp002 --seed 0 --arm B

For one arm it loads the copy-off and copy-on checkpoints a matrix run already
wrote, runs both on the dev_unseen exam, and counts how many outputs emit a
"copyable" word: a real word that appears in the item's prompt but never in any
training answer. A copy-off model can only produce words from its vocabulary
head, so it should emit essentially none; a working copy head should emit some.
This is a diagnostic, not a score; it reads only checkpoints already on disk.
"""
import argparse
from pathlib import Path

import torch

from tasks import check1, gen
from train.run import (ROOT, Data, fingerprints, generate, get_core, load_checkpoint,
                       load_config, new_arm, route_weights, run_tag)


def _is_word(tok):
    return tok.isalpha()


def training_answer_words(data):
    """Every token that appears in a worked training answer (what a vocab head can emit)."""
    words = set()
    for item in data.splits["train"]:
        target, _ = gen.target_for(item, "worked")
        words.update(target)
    return words


def copyable_words(item, answer_words):
    """Real words in the prompt that never appear in a training answer."""
    return {t for t in item["prompt"] if _is_word(t) and t not in answer_words}


def load_arm(name, seed, scale, out, copy):
    cfg = load_config(scale)
    cfg["copy"] = copy
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = Data(cfg)
    seed_dir = Path(out) / scale / f"seed{seed}"
    tag = run_tag(name, 1.0, "tokens", copy)
    core_fp, _ = fingerprints(cfg, data, seed, name, tag, 1.0, "tokens")
    core, _ = get_core(data, cfg, seed, seed_dir, core_fp)
    arm = new_arm(name, seed, data, cfg)
    saved = load_checkpoint(seed_dir / tag / "ckpt")
    if saved is None:
        raise SystemExit(f"no checkpoint for {tag} under {seed_dir}; run the matrix first")
    arm.load_state_dict(saved["model"])
    arm.eval()
    return arm, core, data, cfg


def probe(name, seed, scale, out):
    answer_words = None
    rows = {}
    for copy in (False, True):
        arm, core, data, cfg = load_arm(name, seed, scale, out, copy)
        if answer_words is None:
            answer_words = training_answer_words(data)
        items = data.splits["dev_unseen"]
        weights = route_weights(arm, core, data, items, cfg["eval_batch"])
        outputs, _ = generate(arm, core, data, items, weights, cfg)
        named = graded_named = considered = 0
        for item, out_toks in zip(items, outputs):
            want = copyable_words(item, answer_words)
            if not want:
                continue
            considered += 1
            if want & set(out_toks):
                named += 1
                if check1.grade(out_toks, item)[4]:  # grounded (correct + rule-following reasoning)
                    graded_named += 1
        rows[copy] = {"considered": considered, "named_a_copyable_word": named, "grounded_and_named": graded_named}
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="exp002")
    ap.add_argument("--arm", default="B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    args = ap.parse_args()
    rows = probe(args.arm, args.seed, args.scale, args.out)
    print(f"arm {args.arm} seed {args.seed} scale {args.scale}: dev_unseen items that require naming a prompt word")
    for copy in (False, True):
        r = rows[copy]
        print(f"  copy={'on ' if copy else 'off'}  of {r['considered']} such items: "
              f"{r['named_a_copyable_word']} name a copyable word, {r['grounded_and_named']} are grounded")


if __name__ == "__main__":
    main()
