"""Score finished runs again under the current evaluation code (spec 20.7).

    python -m train.run --scale smoke --rescore

Part of the evaluation fingerprint: it decides which runs are rescored and how.
"""
import json
import re
from pathlib import Path

import torch

from train import common
from train.common import Data, load_checkpoint, load_config, new_arm, parse_tag
from train.evaluate import _scores_into, score_run
from train.records import atomic_write_text, register, state_hash
from train.run import get_core


def rescore(scale, out):
    """Score every finished run again under the current evaluation code (spec 20.7).

    Only runs whose training fingerprint still matches are rescored; a run made
    with other training code must be trained again. Returns (rescored, current, refused).
    """
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    ledger_path = Path(out) / scale / "ledger.jsonl"
    rescored, current, refused = [], [], []
    datasets = {}
    for done in sorted(Path(out, scale).glob("seed*/*/result.json")):
        parsed = parse_tag(done.parent.name)
        seed_match = re.fullmatch(r"seed(\d+)", done.parent.parent.name)
        if parsed is None or seed_match is None:
            refused.append((str(done), "not a run folder"))
            continue
        name, pool_frac, budget_by = parsed
        seed = int(seed_match[1])
        data = datasets.setdefault(pool_frac, Data(cfg, pool_frac))
        core_fp, fingerprint = common.fingerprints(cfg, data, seed, name, done.parent.name, pool_frac, budget_by)
        result = json.loads(done.read_text())
        if result.get("fingerprint") != fingerprint:
            refused.append((result.get("run_id"), "made with other training code or settings: train it again"))
            continue
        if result.get("eval_fingerprint") == common.eval_fingerprint(fingerprint, cfg):
            # A crash between writing result.json and the ledger line leaves a current result
            # without its record; registering again repairs that and is harmless otherwise.
            register(ledger_path, result)
            current.append(result["run_id"])
            continue
        core, _ = get_core(data, cfg, seed, done.parent.parent, core_fp)
        saved = load_checkpoint(done.parent / "ckpt")
        if saved is None or saved.get("fingerprint") != fingerprint:
            refused.append((result["run_id"], "its checkpoint is missing or does not match"))
            continue
        if state_hash(saved["model"]) != result.get("checkpoint_sha"):
            refused.append((result["run_id"], "its checkpoint's weights are not the ones it recorded"))
            continue
        arm = new_arm(name, seed, data, cfg)
        arm.load_state_dict(saved["model"])
        _scores_into(result, *score_run(arm, core, data, cfg, name, seed), cfg, fingerprint)
        atomic_write_text(done, json.dumps(result, indent=1))
        register(ledger_path, result)
        rescored.append(result["run_id"])
    return rescored, current, refused
