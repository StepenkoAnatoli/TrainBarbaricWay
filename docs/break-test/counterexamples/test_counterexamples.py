"""Break test 2026-12-25 of TrainBarbaricWay at d21bbcf: counterexamples (SKILL section 3A, steps 2-5).

Each test asserts the behaviour the code or its documentation claims. On a head where the hypothesis holds the
test FAILS (red), for the reason in its docstring; on a fixed head it passes. Run from the top of a clone:

    python -m pytest /path/to/test_counterexamples.py -q -p no:cacheprovider -rfEs

Hypotheses (H1..H14) are in hypotheses.md beside this file, written by a separate reviewer.
"""
import json
import os
import pickle
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from model.net import ARMS  # noqa: E402
from train import common  # noqa: E402


# ---------------------------------------------------------------- shared tiny runs (the suite's own recipe)

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from train.run import run_arm
    out = tmp_path_factory.mktemp("tiny")
    return out, {name: run_arm(name, 0, "tiny", out) for name in sorted(ARMS)}


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


@pytest.fixture
def secret_file(tmp_path):
    from conftest import TEST_SECRET
    path = tmp_path / "secret.txt"
    path.write_text(TEST_SECRET)
    return path


def _config_with(tmp_path, scale, **changes):
    """A copy of the committed config with some settings of one scale changed."""
    full = json.loads(common.CONFIG.read_text())
    full[scale] = dict(full[scale], **changes)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(full))
    return path


# ---------------------------------------------------------------- H2: commitment and threshold after training

def test_H2a_final_commitment_cannot_be_changed_after_training(tiny, tmp_path, monkeypatch):
    """exam.py:29-31: the commitment "is part of every run's fingerprint, so the exams were fixed before training
    began". Counterexample: after training, put a NEW secret's commitment in the config, rescore (no retraining),
    and open the exams with the new secret. Correct: refused, the runs were trained under another commitment."""
    from train.exam import make_secret, run_exams
    from train.rescore import rescore
    out = _copy(tiny[0], tmp_path / "runs")
    before = {a: json.loads((out / "tiny" / "seed0" / a / "result.json").read_text())["checkpoint_sha"] for a in ARMS}
    new_secret = tmp_path / "outside" / "new-secret.txt"
    new_secret.parent.mkdir()
    commitment = make_secret(new_secret)
    monkeypatch.setattr(common, "CONFIG", _config_with(tmp_path, "tiny", final_commitment=commitment))
    rescored, current, refused = rescore("tiny", out)
    after = {a: json.loads((out / "tiny" / "seed0" / a / "result.json").read_text())["checkpoint_sha"] for a in ARMS}
    assert after == before, "the probe must not retrain"
    opened = None
    try:
        opened = run_exams("tiny", out, budget_by="tokens", secret_file=new_secret)
    except Exception as exc:  # the correct outcome: any refusal
        return
    pytest.fail(f"REPRODUCED: exams under a commitment chosen after training opened for {len(opened)} runs "
                f"(rescored {len(rescored)}, refused {len(refused)}); weights unchanged")


def test_H2b_gate_threshold_is_bound_to_the_training_fingerprint():
    """exam.py:76-77: the threshold "comes only from the config file, which is part of every run's fingerprint".
    Correct: training fingerprints differ when gate_score, transfer_margin or final_commitment differ."""
    cfg = common.load_config("tiny")
    data = type("D", (), {"hashes": {"train": "x"}})()
    base = common.fingerprints(cfg, data, 0, "M", "M", 1.0, "tokens")[1]
    same = [k for k, v in (("gate_score", 101), ("transfer_margin", 50), ("final_commitment", "0" * 64))
            if common.fingerprints(dict(cfg, **{k: v}), data, 0, "M", "M", 1.0, "tokens")[1] == base]
    assert not same, f"REPRODUCED: the training fingerprint does not change with {same}"


# ---------------------------------------------------------------- H3: evaluation stamp read after scoring

def test_H3_a_grading_edit_during_scoring_is_not_stamped_as_current(tmp_path):
    """run.py:16 / SPEC 20.7: a result is accepted only if scored under the current evaluation code.
    Counterexample: in a copy of the tree, a run whose grading file is edited on disk while it is being scored
    (a comment only, so the scores are those of the loaded code either way; only the stamp is in question).
    The result must not carry the edited file's evaluation fingerprint. Real file edit, own process."""
    tree = tmp_path / "tree"
    for d in ("tasks", "model", "train", "experiments"):
        shutil.copytree(ROOT / d, tree / d)
    script = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(tree)!r})
        from pathlib import Path
        from train import run, common
        real = run.score_run
        def editing(*a, **k):
            out = real(*a, **k)            # scored by the code loaded at start
            p = Path({str(tree)!r}) / "tasks" / "check1.py"
            p.write_text(p.read_text() + "\\n# edited during scoring\\n")
            return out
        run.score_run = editing
        r = run.run_arm("M", 0, "tiny", Path({str(tmp_path / 'runs')!r}))
        print("EVAL_FP", r["eval_fingerprint"])
        print("FP_NOW", common.eval_fingerprint(r["fingerprint"], common.load_config("tiny")))
    """)
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tree)
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = dict(l.split(" ", 1) for l in proc.stdout.splitlines() if l.startswith(("EVAL_FP", "FP_NOW")))
    # the scores came from the unedited checker; the stamp must not say "edited checker"
    assert lines["EVAL_FP"] != lines["FP_NOW"], \
        "REPRODUCED: the result is stamped with the evaluation fingerprint of the file edited after scoring"


# ---------------------------------------------------------------- H1: training stamp read per run, not per load

def test_H1_a_long_process_does_not_stamp_a_later_run_with_an_edited_files_fingerprint(tmp_path):
    """run.py:10-17: a run whose fingerprint equals the tree's was trained by the tree's code. Counterexample:
    one process trains two runs; between them a TRAIN_FILES file is edited on disk (a comment only, so the
    behaviour is the same and only the stamp is in question). Correct: the second run is not stamped with the
    edited file's fingerprint while trained by the code loaded before the edit."""
    tree = tmp_path / "tree"
    for d in ("tasks", "model", "train", "experiments"):
        shutil.copytree(ROOT / d, tree / d)
    script = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(tree)!r})
        from pathlib import Path
        from train import run, common
        out = Path({str(tmp_path / 'runs')!r})
        loaded = common.train_source_hash()
        run.run_arm("M", 0, "tiny", out)
        p = Path({str(tree)!r}) / "train" / "run.py"
        p.write_text(p.read_text() + "\\n# edited between two runs of one process\\n")
        r = run.run_arm("C", 0, "tiny", Path({str(tmp_path / 'runs2')!r}))  # its own folder, as a sweep point has
        print("LOADED", loaded)
        print("STAMPED", r["train_hash"])
    """)
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tree)
    if proc.returncode != 0 and "Mismatch" in proc.stderr:
        return  # refused: the core of the first run no longer matches; the edit was noticed
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = dict(l.split(" ", 1) for l in proc.stdout.splitlines() if l.startswith(("LOADED", "STAMPED")))
    assert lines["STAMPED"] == lines["LOADED"], \
        "REPRODUCED: the second run carries the edited file's hash, not the hash of the code that trained it"


# ---------------------------------------------------------------- H4: exams opened twice

def test_H4_final_exams_are_not_opened_a_second_time(tiny, tmp_path, monkeypatch, secret_file):
    """SPEC 124/192: the final exams are sealed and opened once. Counterexample: open them, change an
    evaluation setting (max_new), rescore, open them again. Correct: the second opening is refused."""
    from train.exam import run_exams
    from train.rescore import rescore
    out = _copy(tiny[0], tmp_path / "runs")
    run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    cfg = common.load_config("tiny")
    monkeypatch.setattr(common, "CONFIG", _config_with(tmp_path, "tiny", max_new=cfg["max_new"] + 1))
    rescore("tiny", out)
    try:
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    except Exception:
        return
    lines = (out / "tiny" / "exam_ledger.jsonl").read_text().splitlines()
    pytest.fail(f"REPRODUCED: the final exams opened a second time; exam ledger now has {len(lines)} records")


# ---------------------------------------------------------------- H5: A -> B -> A rescore

def test_H5_rescoring_back_to_the_old_grading_leaves_a_usable_ledger(tiny, tmp_path, monkeypatch, secret_file):
    """records.register: "no record is lost or doubled"; README: after a grading change, --rescore is enough.
    Counterexample: grading A, rescore under B, back to A, rescore. Correct: the exams accept the runs."""
    from train.exam import run_exams
    from train.rescore import rescore
    out = _copy(tiny[0], tmp_path / "runs")
    real = common.eval_source_hash
    monkeypatch.setattr(common, "eval_source_hash", lambda root=None: "grading-B")
    rescore("tiny", out)
    monkeypatch.setattr(common, "eval_source_hash", real)
    second = rescore("tiny", out)
    try:
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    except Exception as exc:
        third = rescore("tiny", out)
        pytest.fail(f"REPRODUCED: {type(exc).__name__}: {exc}; rescore back to A gave {len(second[0])} rescored, "
                    f"and a further rescore says {len(third[1])} current, {len(third[0])} rescored")


# ---------------------------------------------------------------- H6: two writers of one checkpoint folder

def test_H6_two_writers_of_one_checkpoint_folder_leave_a_readable_checkpoint(tmp_path, monkeypatch):
    """common.save_checkpoint: "Write the new checkpoint safely". Counterexample: two processes' saves interleave
    (forced with events, no sleeps): A has written tmp.pt; B starts writing tmp.pt and is half done; A renames.
    Correct: latest.pt is a complete checkpoint and neither save fails."""
    folder = tmp_path / "ckpt"
    a_written, b_half, a_done = threading.Event(), threading.Event(), threading.Event()
    real_save = torch.save
    errors = {}

    def slow_save(obj, path, *a, **k):
        if threading.current_thread().name == "B":
            import io
            buf = io.BytesIO(); real_save(obj, buf, *a, **k); data = buf.getvalue()
            with open(path, "wb") as f:      # truncates A's tmp.pt; half of B's bytes, then wait while A renames
                f.write(data[: len(data) // 2]); f.flush()
                b_half.set()
                a_done.wait(5)
                f.write(data[len(data) // 2:])  # the same open file, now named latest.pt
            return None
        real_save(obj, path, *a, **k)
        a_written.set()
        b_half.wait(5)

    monkeypatch.setattr(common.torch, "save", slow_save)

    def writer(name, value):
        try:
            if name == "B":
                a_written.wait(5)
            common.save_checkpoint(folder, {"step": value, "w": torch.ones(4) * value})
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
        finally:
            if name == "A":
                a_done.set()

    ta, tb = threading.Thread(target=writer, args=("A", 1), name="A"), threading.Thread(target=writer, args=("B", 2), name="B")
    ta.start(); tb.start(); ta.join(10); tb.join(10)
    monkeypatch.setattr(common.torch, "save", real_save)
    readable = None
    try:
        readable = torch.load(folder / "latest.pt", weights_only=False)
    except Exception as exc:
        errors["latest.pt"] = f"missing or unreadable: {type(exc).__name__}"
    assert not errors and readable is not None, f"REPRODUCED: {errors}; files left: {sorted(x.name for x in folder.iterdir())}"


# ---------------------------------------------------------------- H8: core weights not bound

def test_H8_a_swapped_core_is_refused_by_the_exam(tiny, tmp_path, secret_file):
    """exam.py docstring: every checkpoint's weights must hash to the value in its result. Counterexample:
    replace seed0/core.pt with perturbed weights under the same fingerprint field. Correct: refused."""
    from train.exam import run_exams
    out = _copy(tiny[0], tmp_path / "runs")
    path = out / "tiny" / "seed0" / "core.pt"
    saved = torch.load(path, weights_only=False)
    saved["model"] = {k: v + 1e-4 if v.is_floating_point() else v for k, v in saved["model"].items()}
    torch.save(saved, path)
    try:
        opened = run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    except Exception:
        return
    pytest.fail(f"REPRODUCED: the exams opened for {len(opened)} runs on a core none of them was trained with")


# ---------------------------------------------------------------- H10: resume is exact

def test_H10_an_interrupted_arm_resumes_to_the_same_weights(tmp_path):
    """run.py: a stopped run resumes from its last checkpoint. The suite checks val_loss within 1%.
    Correct: the resumed run's checkpoint_sha equals the uninterrupted run's."""
    def run(out, extra):
        cmd = [sys.executable, "-m", "train.run", "--scale", "tiny", "--arm", "C", "--seed", "0", "--out", str(out),
               "--budget", "tokens"]
        return subprocess.run(cmd + extra, cwd=ROOT, capture_output=True, text=True)
    straight = run(tmp_path / "a", [])
    assert straight.returncode == 0, straight.stderr[-2000:]
    killed = run(tmp_path / "b", ["--sigterm-at-step", "7"])
    assert killed.returncode != 0, "the stop did not happen"
    resumed = run(tmp_path / "b", [])
    assert resumed.returncode == 0, resumed.stderr[-2000:]
    sha = lambda o: json.loads((o / "tiny" / "seed0" / "C" / "result.json").read_text())["checkpoint_sha"]
    assert sha(tmp_path / "a") == sha(tmp_path / "b"), "REPRODUCED: resumed weights differ from the straight run"


# ---------------------------------------------------------------- H11: sweep point names

def test_H11_sweep_points_never_share_a_name():
    """sweep.py:10: each point is its own scale, with its own run folder and ledger."""
    from train import sweep
    cfg = {"base_scale": "tiny", "overrides": {}, "module_params": [80000, 80500], "budgets_nd": [1e9], "seeds": [0]}
    try:
        names = [p[0] for p in sweep.points(cfg)]
    except Exception:
        return  # refused: correct
    assert len(names) == len(set(names)), f"REPRODUCED: two points share the name {names}"


# ---------------------------------------------------------------- H12: unpickling before verification

def test_H12_the_exam_runs_no_code_from_a_checkpoint_file(tiny, tmp_path, secret_file):
    """exam.py: no recorded score or folder is taken at its word. Counterexample: an arm's latest.pt replaced by a
    pickle that creates a marker file when loaded. Correct: the marker never appears (no code runs on load)."""
    from train.exam import run_exams
    out = _copy(tiny[0], tmp_path / "runs")
    marker = tmp_path / "MARKER-code-ran"

    class Payload:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    with open(out / "tiny" / "seed0" / "M" / "ckpt" / "latest.pt", "wb") as f:
        pickle.dump(Payload(), f)
    try:
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    except Exception:
        pass
    assert not marker.exists(), "REPRODUCED: loading the checkpoint ran code from it"


# ---------------------------------------------------------------- H13: secret file mode

def test_H13_a_new_secret_is_never_readable_by_others(tmp_path, monkeypatch):
    """README: nobody else should ever see the secret file. Correct: the file is never 0o644 with the secret in it."""
    import pathlib
    from train import exam
    seen = {}
    real_chmod = pathlib.Path.chmod

    def spy(self, mode, *a, **k):
        seen["mode_before_chmod"] = oct(os.stat(self).st_mode & 0o777)
        seen["content"] = bool(self.read_text().strip())
        return real_chmod(self, mode, *a, **k)

    monkeypatch.setattr(pathlib.Path, "chmod", spy)
    old = os.umask(0o022)
    try:
        exam.make_secret(tmp_path / "secret.txt")
    finally:
        os.umask(old)
    assert not (seen.get("content") and int(seen["mode_before_chmod"], 8) & 0o044), \
        f"REPRODUCED: the secret was written readable by others first ({seen})"


# ---------------------------------------------------------------- H14: sweep exit status

def test_H14_a_sweep_for_a_seed_it_does_not_have_fails(tmp_path):
    """Exit 0 from `python -m train.sweep --seed N` means the seed's points are trained. Correct: nonzero for a seed
    or budget that matches no point."""
    for extra in (["--seed", "5"], ["--seed", "0", "--budget", "1.23e45"]):
        proc = subprocess.run([sys.executable, "-m", "train.sweep", *extra, "--out", str(tmp_path / "o")],
                              cwd=ROOT, capture_output=True, text=True, timeout=600)
        trained = list((tmp_path / "o").rglob("result.json")) if (tmp_path / "o").exists() else []
        assert proc.returncode != 0, f"REPRODUCED: {' '.join(extra)} exited 0 having trained {len(trained)} points"


# ---------------------------------------------------------------- H7: CPU dispatch

def test_H7_weights_do_not_depend_on_the_cpu_kernels_chosen(tmp_path):
    """run.py:246: the same seed gives the same numbers on any CPU. Counterexample: a few training steps of a tiny
    arm in two fresh processes, one with ATEN_CPU_CAPABILITY=default. Correct: equal state hashes."""
    script = textwrap.dedent("""
        import sys, torch, random, json
        sys.path.insert(0, '.')
        torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
        from train import common
        from model.net import Core
        from train.records import state_hash
        cfg = common.load_config("tiny"); data = common.Data(cfg)
        torch.manual_seed(0)
        core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
        opt = torch.optim.AdamW(core.parameters(), lr=3e-3)
        ex = [common.encode_lm(data, i, "worked", cfg["max_len"]) for i in data.splits["train"][:64]]
        ex = [e for e in ex if e]
        for step in range(5):
            rows = random.Random(step).sample(ex, 16)
            x = common.pad([r["ids"] for r in rows]); y = common.pad([r["labels"] for r in rows], -100)
            loss = torch.nn.functional.cross_entropy(core(x).reshape(-1, len(data.itos)), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
        print("HASH", state_hash(core.state_dict()), torch.backends.cpu.get_cpu_capability())
    """)
    outs = {}
    for label, env in (("native", {}), ("default", {"ATEN_CPU_CAPABILITY": "default"})):
        proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True,
                              env=dict(os.environ, **env))
        assert proc.returncode == 0, proc.stderr[-2000:]
        outs[label] = [l for l in proc.stdout.splitlines() if l.startswith("HASH")][0].split()[1:]
    if outs["native"][1] == outs["default"][1]:
        pytest.skip(f"NOT PROBED: only one CPU dispatch level here ({outs['native'][1]})")
    assert outs["native"][0] == outs["default"][0], f"REPRODUCED: weights differ by CPU kernel choice: {outs}"
