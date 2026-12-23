"""Settings, data and encoding shared by training and evaluation.

This file can change what a model learns, so it is part of the training
fingerprint (spec 20.7).
"""
import hashlib
import json
import os
from pathlib import Path

import torch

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
        self.splits = gen.build_all(cfg["data_seed"], cfg["n_train"], cfg["n_val"], cfg["n_exam"])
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
