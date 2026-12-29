"""Settings, data and encoding shared by training and evaluation.

This file can change what a model learns, so it is part of the training
fingerprint (spec 20.7).
"""
import hashlib
import json
import os
import re
from pathlib import Path

import torch

from model.net import ARMS, Arm
from tasks import gen

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "experiments" / "exp001" / "config.json"


def load_config(scale):
    return json.loads(CONFIG.read_text())[scale]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


class Data:
    """Generated splits and the vocabulary.

    pool_frac shrinks only the module-training pool. The vocabulary and the
    core are always built from the full training pool, so the low-data
    condition measures module-level data efficiency, not whole-model.
    """

    def __init__(self, cfg, pool_frac=1.0):
        self.splits = gen.build_all(cfg["data_seed"], cfg["n_train"], cfg["n_val"], cfg["n_exam"],
                                    cfg.get("decoy_lines", 0),
                                    cfg.get("random_name_share", gen.RANDOM_NAME_SHARE))
        self.itos = gen.vocabulary(self.splits["train"])
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.hashes = {k: sha([[i["prompt"], i["answer"]] for i in v]) for k, v in self.splits.items()}
        self.hashes["vocabulary"] = sha(self.itos)
        keep = max(1, int(len(self.splits["train"]) * pool_frac))
        self.train = self.splits["train"][:keep]

    def ids(self, tokens):
        return [self.stoi.get(t, 1) for t in tokens]


def pad(rows, value=0):
    width = max(len(r) for r in rows)
    return torch.tensor([r + [value] * (width - len(r)) for r in rows])


def encode_example(data, item, style, max_len):
    """Token ids and next-token labels. Labels are -100 where nothing is learned."""
    prompt = data.ids(item["prompt"])
    target, mask = gen.target_for(item, style)
    ids = prompt + data.ids(target)
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for j, flag in enumerate(mask):
        if flag:
            labels[len(prompt) + j - 1] = ids[len(prompt) + j]
    return {"ids": ids, "labels": labels, "plen": len(prompt), "supervised": sum(mask)}


def encode_lm(data, item, style, max_len):
    """Token ids and next-token labels over the whole example: every prompt token
    and every answer token the model writes. Tool replies are not learned.
    Used for the core and for arm E (spec 20.4, 20.5)."""
    prompt = data.ids(item["prompt"])
    target, mask = gen.target_for(item, style)
    ids = prompt + data.ids(target)
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for j in range(len(prompt) - 1):
        labels[j] = ids[j + 1]
    for j, flag in enumerate(mask):
        if flag:
            labels[len(prompt) + j - 1] = ids[len(prompt) + j]
    return {"ids": ids, "labels": labels, "plen": len(prompt), "supervised": sum(1 for x in labels if x != -100)}


class Stopped(Exception):
    pass


class Mismatch(RuntimeError):
    """A saved file was made with different settings, data or code."""


def atomic_save(obj, path):
    """torch.save to a temporary file, then rename, so a kill never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(folder, payload):
    """Write the new checkpoint safely, keeping the previous one."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp, latest, prev = folder / "tmp.pt", folder / "latest.pt", folder / "prev.pt"
    torch.save(payload, tmp)
    if latest.exists():
        os.replace(latest, prev)
    os.replace(tmp, latest)


def load_checkpoint(folder):
    """Newest readable checkpoint, falling back to the previous one if the newest is damaged."""
    errors = []
    for name in ("latest.pt", "prev.pt"):
        path = folder / name
        if not path.exists():
            continue
        try:
            return torch.load(path, weights_only=False)
        except Exception as exc:  # a truncated or corrupted file
            errors.append(f"{name}: {type(exc).__name__}")
    if errors:
        raise RuntimeError(f"no readable checkpoint in {folder} ({'; '.join(errors)})")
    return None


def check_fingerprint(saved, fingerprint, what):
    if saved.get("fingerprint") != fingerprint:
        raise Mismatch(f"{what} was made with different settings, data, vocabulary or code "
                       f"({saved.get('fingerprint')} != {fingerprint}). Use a new --out folder.")


# Fingerprints (spec 20.7): which files and settings fix a checkpoint, and which fix its scores.
TRAIN_FILES = ("tasks/gen.py", "tasks/expr.py", "model/net.py", "train/common.py", "train/run.py")
# Grading, rescoring and the gates with the final-exam scoring: a change to any of these
# changes what a run's evidence means, but not its weights.
EVAL_FILES = ("tasks/check1.py", "tasks/check2.py", "tasks/floors.py", "train/evaluate.py", "train/rescore.py",
              "train/exam.py")
# Settings that change scores but not training. "note" and "seeds" change neither a run's
# weights nor its scores ("seeds" only lists which runs the exam command expects).
EVAL_KEYS = ("gate_score", "transfer_margin", "final_commitment", "max_new", "eval_batch")
IGNORED_KEYS = ("note", "seeds")


def _files_hash(files, root=ROOT):
    digest = hashlib.sha256()
    for name in files:
        path = Path(root, name)
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def train_source_hash(root=ROOT):
    """Hash of every file that can change what a model learns."""
    return _files_hash(TRAIN_FILES, root)


def eval_source_hash(root=ROOT):
    """Hash of every file that grades."""
    return _files_hash(EVAL_FILES, root)


def source_hash(root=ROOT):
    """Both, with the whole config: identifies the code a set of runs came from."""
    digest = hashlib.sha256()
    for part in (train_source_hash(root), eval_source_hash(root), Path(root, "experiments", "exp001",
                                                                       "config.json").read_text()):
        digest.update(part.encode())
    return digest.hexdigest()[:16]


def train_settings(cfg):
    return {k: v for k, v in cfg.items() if k not in EVAL_KEYS and k not in IGNORED_KEYS}


def eval_settings(cfg):
    return {k: cfg.get(k) for k in EVAL_KEYS}


def fingerprints(cfg, data, seed, name, tag, pool_frac, budget_by, source=None):
    """(core fingerprint, run fingerprint): the training fingerprints."""
    source = source or train_source_hash()
    settings = train_settings(cfg)
    core_fp = sha({"cfg": settings, "data": data.hashes, "seed": seed, "source": source, "part": "core"})
    run_fp = sha({"cfg": settings, "data": data.hashes, "seed": seed, "source": source, "arm": name,
                  "tag": tag, "pool_frac": pool_frac, "budget_by": budget_by})
    return core_fp, run_fp


def eval_fingerprint(run_fp, cfg, source=None):
    """The evaluation fingerprint of a run's scores."""
    return sha({"run": run_fp, "cfg": eval_settings(cfg), "source": source or eval_source_hash()})


def run_tag(name, pool_frac, budget_by):
    tag = name
    if pool_frac != 1.0:
        tag += f"-pool{pool_frac}"
    if budget_by != "tokens":
        tag += f"-{budget_by}"
    return tag


def parse_tag(tag):
    """(arm, pool_frac, budget_by) of a run folder name, or None."""
    m = re.fullmatch(r"(?P<arm>[A-Z])(?:-pool(?P<pool>[0-9.]+))?(?:-(?P<budget>ops))?", tag)
    if not m or m["arm"] not in ARMS:
        return None
    return m["arm"], float(m["pool"]) if m["pool"] else 1.0, m["budget"] or "tokens"


def new_arm(name, seed, data, cfg):
    """The arm with its starting weights. Deterministic, so exam.py can rebuild it."""
    torch.manual_seed(seed * 1000 + sorted(ARMS).index(name))
    return Arm(name, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"],
               core_shape=(cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]))
