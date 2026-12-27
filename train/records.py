"""Run records: the ledger, weight checksums and git details.

Nothing here can change a trained model or a score, so this file is in
neither fingerprint (spec 20.7).
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKED = ("tasks", "model", "train", "experiments/exp001/config.json")


def state_hash(state_dict):
    """SHA-256 of a model's weights, independent of how the file was written."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def git_dirty():
    """True if any tracked source file or the config has uncommitted changes."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *TRACKED],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def atomic_write_text(path, text):
    """Write a file whole or not at all. Each call writes its own temporary file in the same
    folder, so several processes writing the same path never touch each other's half-written
    file; the last complete write wins."""
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)  # mkstemp makes the file private; keep the usual permissions
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


class LedgerDamaged(RuntimeError):
    """A ledger line other than the last cannot be read. Needs a person to look at it."""


# Ledger locking uses fcntl.flock, so it works on Linux and macOS, between
# processes on one machine, on a local filesystem. It is not a guarantee for
# a ledger shared by several machines over a network filesystem, and it does
# not run on Windows. Keep each experiment's ledger on the machine running it.


def _lock(ledger_path, exclusive):
    import fcntl

    handle = open(ledger_path.with_suffix(".jsonl.lock"), "a")
    fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    return handle


def _unlock(handle):
    import fcntl

    fcntl.flock(handle, fcntl.LOCK_UN)
    handle.close()


def _parse(data, ledger_path):
    """(records, unfinished last line or None). A newline marks a record as committed."""
    lines = data.split("\n")
    rows = []
    for number, line in enumerate(lines[:-1], 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise LedgerDamaged(f"{ledger_path} line {number} cannot be read: {exc}") from None
    return rows, (lines[-1] if lines[-1].strip() else None)


def _repair_tail(ledger_path):
    """Make the ledger end in a committed record. Call with the exclusive lock held.

    If the last line lacks its newline but is a complete record, the newline
    is added and the record kept. Otherwise the half-written bytes are copied
    to a .partial file, made durable, and only then cut from the ledger; the
    record is rebuilt by rerunning the command, from its result.json.
    Returns "clean", "completed" or "set aside".
    """
    data = ledger_path.read_bytes() if ledger_path.exists() else b""
    if not data or data.endswith(b"\n"):
        return "clean"
    cut = data.rfind(b"\n") + 1
    tail = data[cut:]
    try:
        record = json.loads(tail)
    except (json.JSONDecodeError, UnicodeDecodeError):
        record = None
    if isinstance(record, dict) and "run_id" in record and "fingerprint" in record:
        with open(ledger_path, "ab") as ledger:
            ledger.write(b"\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        return "completed"
    with open(ledger_path.with_suffix(".jsonl.partial"), "ab") as keep:
        keep.write(tail + b"\n")
        keep.flush()
        os.fsync(keep.fileno())
    with open(ledger_path, "r+b") as ledger:
        ledger.truncate(cut)
        ledger.flush()
        os.fsync(ledger.fileno())
    return "set aside"


def read_ledger(ledger_path):
    """(records, unfinished last line or None), read under a shared lock.

    An unfinished last line is reported, never hidden. Damage anywhere else
    raises LedgerDamaged.
    """
    if not ledger_path.exists():
        return [], None
    handle = _lock(ledger_path, exclusive=False)
    try:
        return _parse(ledger_path.read_text(), ledger_path)
    finally:
        _unlock(handle)


def repaired_ledger(ledger_path):
    """Records after repairing an unfinished last line, under the exclusive lock."""
    if not ledger_path.exists():
        return []
    handle = _lock(ledger_path, exclusive=True)
    try:
        _repair_tail(ledger_path)
        return _parse(ledger_path.read_text(), ledger_path)[0]
    finally:
        _unlock(handle)


def register(ledger_path, result):
    """Add a result to a ledger exactly once, under the exclusive lock.

    Safe to call again after a crash, and from several processes on one
    machine at once (see the locking note above): no record is lost or
    doubled, and an unfinished last line is repaired first.
    """
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    key = (result["run_id"], result["fingerprint"], result.get("eval_fingerprint"))
    handle = _lock(ledger_path, exclusive=True)
    try:
        _repair_tail(ledger_path)
        rows, _ = _parse(ledger_path.read_text() if ledger_path.exists() else "", ledger_path)
        if any((r.get("run_id"), r.get("fingerprint"), r.get("eval_fingerprint")) == key for r in rows):
            return False
        with open(ledger_path, "a") as ledger:
            ledger.write(json.dumps(result) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        return True
    finally:
        _unlock(handle)
