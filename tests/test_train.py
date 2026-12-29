"""Tests for the six arms, checkpointing and reproducibility. CPU only, tiny scale."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from model.net import ARMS, Arm, count
from tasks import gen
from train.run import ROOT, load_config, run_arm


@pytest.mark.parametrize("scale", ["tiny", "smoke", "full"])
def test_every_arm_has_the_same_trainable_parameter_budget(scale):
    from model.net import Core
    cfg = load_config(scale)
    shape = (cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    sizes = {name: count(Arm(name, 600, cfg["dim"], cfg["heads"], cfg["module_params"], core_shape=shape))
             for name in ARMS}
    plain = {k: v for k, v in sizes.items() if k != "E"}
    assert max(plain.values()) / min(plain.values()) < 1.02, sizes
    for size in plain.values():
        assert abs(size - cfg["module_params"]) / cfg["module_params"] < 0.02
    # arm E is one model the size of the frozen core plus one module (spec 20.5)
    core = count(Core(600, cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]))
    assert abs(sizes["E"] - (core + cfg["module_params"])) / (core + cfg["module_params"]) < 0.02, sizes


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    return out, {name: run_arm(name, 0, "tiny", out) for name in sorted(ARMS)}


def test_every_arm_trains_and_is_scored_on_every_exam(tiny_runs):
    _, runs = tiny_runs
    assert set(runs) == {"A", "B", "C", "E", "M", "T"}
    for name, r in runs.items():
        assert r["train"]["tokens"] >= load_config("tiny")["arm_tokens"]
        for phase in ("start", "final"):
            assert not set(gen.EXAMS) & set(r[phase]), "a sealed final exam was opened during training"
            for exam in ["val"] + gen.DEV_EXAMS:
                stats = r[phase][exam]
                assert 0 <= stats["score"] <= stats["consistent_score"] <= stats["answer_score"] <= 100
                assert stats["second_checked"] >= 1
                assert sum(g["n"] for k, g in stats["groups"].items() if k.startswith("task:")) == stats["n"]
        unseen_groups = r["final"]["dev_unseen"]["groups"]
        assert "structure:renamed" in unseen_groups and "structure:novel" in unseen_groups
        assert [c["budget"] for c in r["curve"]] == [0.25, 0.5, 0.75]
        assert r["final"]["val_loss"] < r["start"]["val_loss"], name  # training did reduce the loss


def test_all_arms_spend_the_same_token_budget_within_two_percent(tiny_runs):
    _, runs = tiny_runs
    cfg = load_config("tiny")
    tokens = [r["train"]["tokens"] for name, r in runs.items() if name != "E"]
    assert max(tokens) / min(tokens) < 1.02, tokens
    # arm E learns the core's share as well as a module's (spec 20.5)
    assert cfg["core_tokens"] + cfg["arm_tokens"] <= runs["E"]["train"]["tokens"] \
        < 1.02 * (cfg["core_tokens"] + cfg["arm_tokens"])


def test_ledger_has_one_line_per_run(tiny_runs):
    out, runs = tiny_runs
    lines = [json.loads(line) for line in (out / "tiny" / "ledger.jsonl").read_text().splitlines()]
    assert sorted(line["arm"] for line in lines) == sorted(runs)
    for line in lines:
        for key in ("run_id", "git_commit", "config_hash", "data_hashes", "params", "train", "start", "final", "billed_usd"):
            assert key in line


def test_same_seed_gives_the_same_result(tiny_runs, tmp_path):
    _, runs = tiny_runs
    again = run_arm("M", 0, "tiny", tmp_path)
    first = runs["M"]
    assert again["train"]["last_loss"] == first["train"]["last_loss"]
    assert again["final"]["val_loss"] == first["final"]["val_loss"]
    for exam in gen.DEV_EXAMS:
        assert again["final"][exam]["score"] == first["final"][exam]["score"]
        assert again["final"][exam]["sample_output"] == first["final"][exam]["sample_output"]


def test_a_different_seed_gives_a_different_model(tiny_runs, tmp_path):
    _, runs = tiny_runs
    other = run_arm("M", 1, "tiny", tmp_path)
    assert other["train"]["last_loss"] != runs["M"]["train"]["last_loss"]


def test_a_run_killed_by_sigterm_resumes_and_matches_an_uninterrupted_run(tiny_runs, tmp_path):
    _, runs = tiny_runs
    cmd = [sys.executable, "-m", "train.run", "--scale", "tiny", "--arm", "C", "--seed", "0", "--out", str(tmp_path)]
    killed = subprocess.run(cmd + ["--sigterm-at-step", "7"], cwd=ROOT, capture_output=True, text=True)
    assert killed.returncode == 143, killed.stderr[-500:]
    assert (tmp_path / "tiny" / "seed0" / "C" / "ckpt" / "latest.pt").exists()
    assert not (tmp_path / "tiny" / "seed0" / "C" / "result.json").exists()
    resumed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert resumed.returncode == 0, resumed.stderr[-500:]
    result = json.loads((tmp_path / "tiny" / "seed0" / "C" / "result.json").read_text())
    straight = runs["C"]
    assert result["train"]["resumes"] == 1 and straight["train"]["resumes"] == 0
    assert result["train"]["steps"] == straight["train"]["steps"]
    a, b = result["final"]["val_loss"], straight["final"]["val_loss"]
    assert abs(a - b) / b < 0.01, (a, b)


def test_no_pretrained_weights_are_loaded_anywhere():
    banned = ("from_pretrained", "hub.load", "huggingface", "transformers", "load_state_dict_from_url")
    for path in list(Path(ROOT, "model").glob("*.py")) + list(Path(ROOT, "train").glob("*.py")) + list(Path(ROOT, "tasks").glob("*.py")):
        text = path.read_text()
        for word in banned:
            assert word not in text, (path.name, word)


def test_test_time_routing_reads_the_prompt_only():
    """The same prompt gets the same route and output whatever exam it is filed under."""
    import inspect as _inspect
    import torch
    from train.run import Data, evaluate_items, route_weights

    assert "exam" not in _inspect.signature(route_weights).parameters
    cfg = load_config("tiny")
    data = Data(cfg)
    torch.manual_seed(0)
    from model.net import Core
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]).eval()
    for name in ("A", "B"):
        arm = Arm(name, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"]).eval()
        items = data.splits["dev_seen"][:6]
        relabelled = [dict(i, split="unseen", prof="payroll", task="solve", structure="novel") for i in items]
        assert torch.equal(route_weights(arm, core, data, items, 64), route_weights(arm, core, data, relabelled, 64))
        a = evaluate_items(arm, core, data, items, cfg)["sample_output"]
        b = evaluate_items(arm, core, data, [dict(items[0], split="cross")] + items[1:], cfg)["sample_output"]
        assert a == b


def test_resume_refuses_a_checkpoint_made_with_different_settings(tmp_path):
    import torch
    from train.run import Mismatch, train_loop

    model = torch.nn.Linear(2, 1)
    cfg = {"lr": 0.01, "warmup": 1, "ckpt_every": 1, "optimizer": load_config("tiny")["optimizer"]}

    def step_fn(step):
        loss = model(torch.ones(1, 2)).sum()
        return loss, {"tokens": 1, "padded": 1, "supervised": 1, "ops": 1}

    train_loop(model, step_fn, 3, cfg, tmp_path, fingerprint="first")
    with pytest.raises(Mismatch):
        train_loop(model, step_fn, 6, cfg, tmp_path, fingerprint="second")
    state = train_loop(model, step_fn, 6, cfg, tmp_path, fingerprint="first")
    assert state["resumes"] == 1 and state["tokens"] == 6


def test_a_changed_config_is_not_silently_resumed(tiny_runs, tmp_path):
    out, _ = tiny_runs
    result = out / "tiny" / "seed0" / "M" / "result.json"
    saved = json.loads(result.read_text())
    tampered = dict(saved, fingerprint="something-else")
    result.write_text(json.dumps(tampered))
    try:
        from train.run import Mismatch
        with pytest.raises(Mismatch):
            run_arm("M", 0, "tiny", out)
    finally:
        result.write_text(json.dumps(saved))


def test_a_damaged_latest_checkpoint_falls_back_to_the_previous_one(tmp_path):
    from train.run import load_checkpoint, save_checkpoint

    save_checkpoint(tmp_path, {"n": 1})
    save_checkpoint(tmp_path, {"n": 2})
    (tmp_path / "latest.pt").write_bytes((tmp_path / "latest.pt").read_bytes()[:20])
    assert load_checkpoint(tmp_path) == {"n": 1}
    (tmp_path / "prev.pt").write_bytes(b"broken")
    with pytest.raises(RuntimeError):
        load_checkpoint(tmp_path)


def test_a_damaged_core_file_is_retrained_not_trusted(tmp_path):
    first = run_arm("T", 0, "tiny", tmp_path / "a")
    core = tmp_path / "b" / "tiny" / "seed0" / "core.pt"
    core.parent.mkdir(parents=True)
    core.write_bytes(b"half a file")
    second = run_arm("T", 0, "tiny", tmp_path / "b")
    assert second["final"]["val_loss"] == first["final"]["val_loss"]


def test_equal_compute_budget_gives_specialist_arms_more_tokens(tmp_path):
    a = run_arm("A", 0, "tiny", tmp_path, budget_by="ops")
    m = run_arm("M", 0, "tiny", tmp_path, budget_by="ops")
    # Equal within the last step's overshoot: at the tiny scale one step is about 2.5% of the budget.
    assert abs(a["train"]["est_operations"] - m["train"]["est_operations"]) / m["train"]["est_operations"] < 0.05
    assert a["train"]["tokens"] > 1.2 * m["train"]["tokens"]
    assert a["run_id"].endswith("-ops")


def test_supervised_and_padded_tokens_are_recorded(tiny_runs):
    _, runs = tiny_runs
    for r in runs.values():
        t = r["train"]
        assert 0 < t["supervised_tokens"] < t["tokens"] <= t["padded_tokens"]
    assert runs["C"]["train"]["supervised_tokens"] != runs["M"]["train"]["supervised_tokens"]


def test_an_uncommitted_source_edit_changes_the_fingerprint(tmp_path):
    import shutil
    from train.run import source_hash

    for folder in ("tasks", "model", "train"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    (tmp_path / "experiments" / "exp001").mkdir(parents=True)
    shutil.copy(ROOT / "experiments" / "exp001" / "config.json", tmp_path / "experiments" / "exp001")
    before = source_hash(tmp_path)
    assert before == source_hash(ROOT)
    path = tmp_path / "model" / "net.py"
    path.write_text(path.read_text() + "\n# a changed line\n")
    assert source_hash(tmp_path) != before


def test_a_run_made_with_other_source_code_is_refused(tiny_runs, monkeypatch):
    import train.run as run
    out, _ = tiny_runs
    from train import common
    monkeypatch.setattr(common, "train_source_hash", lambda root=None: "edited-source")
    with pytest.raises(run.Mismatch):
        run.run_arm("M", 0, "tiny", out)


def test_a_crash_between_result_and_ledger_is_repaired(tmp_path):
    cmd = [sys.executable, "-c",
           "from train.run import run_arm; import sys; "
           f"run_arm('B', 0, 'tiny', {str(tmp_path)!r}, crash_before_ledger=True)"]
    crashed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert crashed.returncode == 9, crashed.stderr[-400:]
    ledger = tmp_path / "tiny" / "ledger.jsonl"
    assert (tmp_path / "tiny" / "seed0" / "B" / "result.json").exists()
    assert not ledger.exists() or "tiny-seed0-B" not in ledger.read_text()
    run_arm("B", 0, "tiny", tmp_path)
    run_arm("B", 0, "tiny", tmp_path)
    lines = [json.loads(l) for l in ledger.read_text().splitlines()]
    assert [l["run_id"] for l in lines] == ["tiny-seed0-B"]


@pytest.fixture(scope="module")
def strict_run(tmp_path_factory):
    """All five arms, under a pass mark no model can reach."""
    out = tmp_path_factory.mktemp("strict")
    for name in sorted(ARMS):
        run_arm(name, 0, "tiny_strict", out)
    return out


@pytest.fixture()
def secret_file(tmp_path):
    from conftest import TEST_SECRET
    path = tmp_path / "secret.txt"
    path.write_text(TEST_SECRET)
    return path


def test_final_exams_stay_sealed_until_the_gate_passes(strict_run, tmp_path):
    from train.exam import GateClosed, run_exams
    with pytest.raises(GateClosed, match="sealed"):
        run_exams("tiny_strict", strict_run, budget_by="tokens")
    with pytest.raises(GateClosed):  # no runs at all: too few seeds
        run_exams("tiny", tmp_path, budget_by="tokens")
    assert not (strict_run / "tiny_strict" / "exam_ledger.jsonl").exists()


def _forge(path, score):
    """Set arm M's recorded validation score in a result file or a ledger."""
    lines = path.read_text().splitlines()
    if path.suffix == ".json":
        row = json.loads(path.read_text())
        row["final"]["val"]["score"] = score
        path.write_text(json.dumps(row, indent=1))
        return
    rows = [json.loads(line) for line in lines]
    for row in rows:
        if row["arm"] == "M":
            row["final"]["val"]["score"] = score
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("forged", ["ledger", "result", "both"])
def test_forged_scores_do_not_open_the_gate(strict_run, tmp_path, forged):
    import shutil
    from train.exam import EvidenceMismatch, run_exams
    out = tmp_path / "copy"
    shutil.copytree(strict_run, out)
    ledger = out / "tiny_strict" / "ledger.jsonl"
    result = out / "tiny_strict" / "seed0" / "M" / "result.json"
    if forged in ("ledger", "both"):
        _forge(ledger, 101.0)
    if forged in ("result", "both"):
        _forge(result, 101.0)
    with pytest.raises(EvidenceMismatch):
        run_exams("tiny_strict", out, budget_by="tokens")
    assert not (out / "tiny_strict" / "exam_ledger.jsonl").exists()


def test_a_run_missing_from_the_ledger_or_listed_twice_stops_the_exams(strict_run, tmp_path):
    import shutil
    from train.exam import EvidenceMismatch, run_exams
    for change in ("drop", "double"):
        out = tmp_path / change
        shutil.copytree(strict_run, out)
        ledger = out / "tiny_strict" / "ledger.jsonl"
        line = ledger.read_text()
        ledger.write_text("" if change == "drop" else line + line)
        with pytest.raises(EvidenceMismatch):
            run_exams("tiny_strict", out, budget_by="tokens")


def test_the_gate_threshold_cannot_be_overridden_in_code():
    import inspect as _inspect
    from train.exam import gate, run_exams
    assert list(_inspect.signature(gate).parameters) == ["scores", "cfg"]
    assert list(_inspect.signature(run_exams).parameters) == ["scale", "out", "budget_by", "secret_file"]


def test_training_never_evaluates_a_final_exam(tmp_path, monkeypatch):
    import train.run as run
    asked = []
    real = run.evaluate_split

    def spy(arm, core, data, exam, cfg):
        asked.append(exam)
        return real(arm, core, data, exam, cfg)

    monkeypatch.setattr(run, "evaluate_split", spy)
    run.run_arm("A", 0, "tiny", tmp_path)
    assert asked and not set(asked) & set(gen.EXAMS), sorted(set(asked))


def _register_in_child(args):
    path, barrier = args
    from train.run import register
    barrier.wait()
    register(Path(path), {"run_id": "same", "fingerprint": "f", "pad": "x" * 300000})


def test_many_processes_registering_one_run_write_one_line(tmp_path):
    import multiprocessing as mp
    path = tmp_path / "ledger.jsonl"
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(12)
    procs = [ctx.Process(target=_register_in_child, args=((str(path), barrier),)) for _ in range(12)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
        assert proc.exitcode == 0
    assert len(path.read_text().splitlines()) == 1


def test_a_half_written_last_line_is_reported_then_repaired_and_kept_aside(tmp_path):
    from train.run import read_ledger, register
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"run_id": "a", "fingerprint": "1"}) + "\n" + '{"run_id": "b", "finger')
    rows, unfinished = read_ledger(path)
    assert [r["run_id"] for r in rows] == ["a"] and unfinished == '{"run_id": "b", "finger'
    assert register(path, {"run_id": "c", "fingerprint": "2"})
    rows, unfinished = read_ledger(path)
    assert [r["run_id"] for r in rows] == ["a", "c"] and unfinished is None
    assert path.read_text().endswith("\n")
    assert '"finger' in (tmp_path / "ledger.jsonl.partial").read_text()


def test_damage_inside_the_ledger_stops_everything(tmp_path):
    from train.run import LedgerDamaged, read_ledger, register
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"run_id": "a", "fing\n' + json.dumps({"run_id": "b", "fingerprint": "1"}) + "\n")
    with pytest.raises(LedgerDamaged):
        read_ledger(path)
    with pytest.raises(LedgerDamaged):
        register(path, {"run_id": "c", "fingerprint": "2"})


def test_a_complete_record_that_only_lost_its_newline_is_kept(tmp_path):
    from train.run import read_ledger, register
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"run_id": "a", "fingerprint": "1"}) + "\n" + json.dumps({"run_id": "b", "fingerprint": "2"}))
    assert register(path, {"run_id": "c", "fingerprint": "3"})
    rows, unfinished = read_ledger(path)
    assert [r["run_id"] for r in rows] == ["a", "b", "c"] and unfinished is None
    assert not (tmp_path / "ledger.jsonl.partial").exists()


def test_final_exams_open_once_the_gate_passes(tiny_runs, secret_file):
    from train.exam import run_exams
    out, runs = tiny_runs
    results = run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)  # the tiny gate is set to 0
    assert sorted(r["arm"] for r in results) == sorted(runs)
    for r in results:
        assert set(r["final"]) == set(gen.EXAMS) and set(r["start"]) == set(gen.EXAMS)
    again = run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    lines = (out / "tiny" / "exam_ledger.jsonl").read_text().splitlines()
    assert len(lines) == len(runs)
    assert [r["final"]["unseen"]["score"] for r in again] == [r["final"]["unseen"]["score"] for r in results]


def test_the_gate_needs_enough_seeds():
    from train.exam import gate
    cfg = {"gate_score": 60, "seeds": list(range(10))}
    assert not gate([70] * 9, cfg)[0]
    assert gate([70] * 8 + [50] * 2, cfg)[0]
    assert not gate([70] * 7 + [50] * 3, cfg)[0]


def test_the_training_data_loader_holds_no_final_exam():
    from train.run import Data
    data = Data(load_config("tiny"))
    assert not set(gen.EXAMS) & set(data.splits)
    assert not set(gen.EXAMS) & set(data.hashes)


def test_operation_estimate_counts_padding_attention_and_router():
    import torch
    from model.net import Core
    from train.run import step_ops
    cfg = load_config("tiny")
    core = Core(100, cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    plain = Arm("M", 100, cfg["dim"], cfg["heads"], cfg["module_params"])
    routed = Arm("A", 100, cfg["dim"], cfg["heads"], cfg["module_params"])
    assert step_ops(core, plain, 8, 40) > step_ops(core, plain, 8, 20) * 2  # attention grows faster than length
    assert step_ops(core, plain, 8, 40) > step_ops(core, plain, 4, 40)  # padded rows are counted
    lone = Arm("A", 100, cfg["dim"], cfg["heads"], cfg["module_params"])
    lone.router = None
    assert step_ops(core, routed, 8, 40) > step_ops(core, lone, 8, 40)  # the router is counted


def _copy(src, dst):
    import shutil
    shutil.copytree(src, dst)
    return dst


def test_a_copied_seed_folder_is_not_counted_as_another_seed(tiny_runs, tmp_path, secret_file):
    import shutil
    from train.exam import EvidenceMismatch, run_exams
    out = _copy(tiny_runs[0], tmp_path / "alias")
    shutil.copytree(out / "tiny" / "seed0", out / "tiny" / "seed00")
    with pytest.raises(EvidenceMismatch, match="seed00"):
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)


@pytest.mark.parametrize("change", ["stray file", "stray folder", "unfinished run", "oddly named run", "unlisted seed"])
def test_anything_unexpected_in_the_run_folder_stops_the_exams(tiny_runs, tmp_path, secret_file, change):
    from train.exam import EvidenceMismatch, run_exams
    out = _copy(tiny_runs[0], tmp_path / "inv")
    seed = out / "tiny" / "seed0"
    if change == "stray file":
        (out / "tiny" / "notes.txt").write_text("x")
    elif change == "stray folder":
        (seed / "backup").mkdir()
    elif change == "unfinished run":
        (seed / "M-pool0.5").mkdir()
    elif change == "oddly named run":
        _copy(seed / "M", seed / "M-pool1.0")
    else:
        _copy(seed, out / "tiny" / "seed1")
    with pytest.raises(EvidenceMismatch):
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)


def test_a_missing_arm_stops_the_exams(tiny_runs, tmp_path, secret_file):
    import shutil
    from train.exam import GateClosed, run_exams
    out = _copy(tiny_runs[0], tmp_path / "missing")
    shutil.rmtree(out / "tiny" / "seed0" / "B")
    lines = [l for l in (out / "tiny" / "ledger.jsonl").read_text().splitlines() if '"tiny-seed0-B"' not in l]
    (out / "tiny" / "ledger.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(GateClosed, match="all six"):
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)


def test_a_ledger_record_with_no_run_on_disk_stops_the_exams(tiny_runs, tmp_path, secret_file):
    import shutil
    from train.exam import EvidenceMismatch, run_exams
    out = _copy(tiny_runs[0], tmp_path / "extra")
    shutil.rmtree(out / "tiny" / "seed0" / "B")
    with pytest.raises(EvidenceMismatch):
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)


def test_swapped_weights_under_the_same_fingerprint_are_caught(tiny_runs, tmp_path, secret_file):
    import torch
    from train.exam import EvidenceMismatch, run_exams
    from train.run import load_checkpoint
    out = _copy(tiny_runs[0], tmp_path / "swap")
    ckpt = out / "tiny" / "seed0" / "T" / "ckpt"
    saved = load_checkpoint(ckpt)
    saved["model"] = {k: v + 0.01 for k, v in saved["model"].items()}  # different weights, same fingerprint field
    torch.save(saved, ckpt / "latest.pt")
    with pytest.raises(EvidenceMismatch, match="weights"):
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)


def test_the_secret_is_needed_after_the_gate_and_must_match(tiny_runs, tmp_path):
    """The tiny gate is 0, so the gate passes and the secret is the only thing left in the way."""
    from train.exam import SecretRefused, run_exams
    out = _copy(tiny_runs[0], tmp_path / "secret")
    for leftover in (out / "tiny").glob("exam_ledger.jsonl*"):  # from an earlier test that opened the exams
        leftover.unlink()
    with pytest.raises(SecretRefused, match="the gate passed"):
        run_exams("tiny", out, budget_by="tokens")
    wrong = tmp_path / "wrong.txt"
    wrong.write_text("y" * 64)
    with pytest.raises(SecretRefused, match="commitment"):
        run_exams("tiny", out, budget_by="tokens", secret_file=wrong)
    assert not (out / "tiny" / "exam_ledger.jsonl").exists()


def test_smoke_has_no_final_exams_to_open():
    assert load_config("smoke")["final_commitment"] is None
    assert load_config("full")["final_commitment"] is None  # the owner sets this before any real training


def test_a_secret_is_never_written_inside_the_repository(tmp_path):
    from train.exam import make_secret
    with pytest.raises(SystemExit):
        make_secret(ROOT / "secret.txt")
    commitment = make_secret(tmp_path / "s.txt")
    from tasks import gen as _gen
    assert _gen.commitment((tmp_path / "s.txt").read_text().strip()) == commitment
    with pytest.raises(SystemExit):
        make_secret(tmp_path / "s.txt")  # never overwrites


def test_the_second_gate_needs_arm_m_to_beat_guessing_on_the_transfer_exam():
    from train.exam import transfer_gate
    cfg = {"seeds": list(range(10)), "transfer_margin": 5}
    assert transfer_gate([15] * 8 + [0] * 2, 10, cfg)[0]
    assert not transfer_gate([15] * 7 + [0] * 3, 10, cfg)[0]
    assert not transfer_gate([14.9] * 10, 10, cfg)[0]
    assert not transfer_gate([15] * 9, 10, cfg)[0]  # every listed seed is needed
    assert load_config("smoke")["transfer_margin"] == 5 == load_config("full")["transfer_margin"]


def test_every_run_records_the_guessing_floor_of_what_it_was_scored_on(tiny_runs):
    _, runs = tiny_runs
    for r in runs.values():
        assert set(r["floors"]) == {"val", *gen.DEV_EXAMS}
        for f in r["floors"].values():
            assert 0 <= f["grounded"] <= f["answer"] <= 100


# Redesign (spec 20): split fingerprints, rescoring, arm E, the optimiser, the copy head and the interpreter.

def test_an_evaluation_edit_changes_only_the_evaluation_hash_and_a_training_edit_only_the_training_hash(tmp_path):
    import shutil
    from train.run import eval_source_hash, train_source_hash
    for folder in ("tasks", "model", "train"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    train0, eval0 = train_source_hash(tmp_path), eval_source_hash(tmp_path)
    assert (train0, eval0) == (train_source_hash(ROOT), eval_source_hash(ROOT))
    for name in ("tasks/check2.py", "train/evaluate.py", "train/rescore.py", "train/exam.py"):
        path = tmp_path / name
        path.write_text(path.read_text() + "\n# a changed line\n")
        assert train_source_hash(tmp_path) == train0 and eval_source_hash(tmp_path) != eval0, name
        eval0 = eval_source_hash(tmp_path)
    for name in ("tasks/gen.py", "model/net.py", "train/run.py", "train/common.py"):
        path = tmp_path / name
        path.write_text(path.read_text() + "\n# a changed line\n")
        assert train_source_hash(tmp_path) != train0 and eval_source_hash(tmp_path) == eval0, name
        train0 = train_source_hash(tmp_path)
    for name in ("train/report.py", "train/inspect.py", "train/records.py"):
        path = tmp_path / name
        path.write_text(path.read_text() + "\n# a changed line\n")
        assert (train_source_hash(tmp_path), eval_source_hash(tmp_path)) == (train0, eval0), name


def test_an_evaluation_change_is_rescored_without_retraining_and_stale_scores_are_refused(tiny_runs, tmp_path,
                                                                                         monkeypatch, secret_file):
    import train.run as run
    from train import common
    from train.exam import run_exams
    from train.rescore import rescore
    out = _copy(tiny_runs[0], tmp_path / "rescore")
    before = {r: json.loads((out / "tiny" / "seed0" / r / "result.json").read_text()) for r in sorted(ARMS)}
    monkeypatch.setattr(common, "eval_source_hash", lambda root=None: "edited-grading")
    with pytest.raises(run.Mismatch, match="rescore"):
        run.run_arm("M", 0, "tiny", out)
    with pytest.raises(run.Mismatch, match="rescore"):
        run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)
    rescored, current, refused = rescore("tiny", out)
    assert sorted(rescored) == sorted(f"tiny-seed0-{a}" for a in ARMS) and not current and not refused
    for name, old in before.items():
        new = json.loads((out / "tiny" / "seed0" / name / "result.json").read_text())
        assert new["train"] == old["train"] and new["checkpoint_sha"] == old["checkpoint_sha"]  # not retrained
        assert new["final"]["val"]["score"] == old["final"]["val"]["score"]  # same grading code, same score
        assert new["eval_fingerprint"] != old["eval_fingerprint"]
    assert rescore("tiny", out) == ([], sorted(rescored), [])
    lines = (out / "tiny" / "ledger.jsonl").read_text().splitlines()
    assert len(lines) == 2 * len(ARMS)  # the old records stay; each run gets one record per scoring
    run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)  # accepted once rescored


def test_a_training_change_is_not_rescored(tiny_runs, tmp_path, monkeypatch):
    from train import common
    from train.rescore import rescore
    out = _copy(tiny_runs[0], tmp_path / "retrain")
    monkeypatch.setattr(common, "train_source_hash", lambda root=None: "edited-training")
    rescored, current, refused = rescore("tiny", out)
    assert not rescored and not current and len(refused) == len(ARMS)
    assert all("train it again" in why for _, why in refused)


def test_arm_e_trains_from_scratch_on_the_core_budget_plus_a_module_budget(tiny_runs):
    _, runs = tiny_runs
    e = runs["E"]
    assert e["params"]["core"] == 0 and e["params"]["trainable"] > runs["M"]["params"]["trainable"]
    assert e["train"]["budget"] == load_config("tiny")["core_tokens"] + load_config("tiny")["arm_tokens"]


def test_weight_decay_applies_to_linear_weights_only_and_the_schedule_warms_up_then_decays():
    import math
    import torch
    from model.net import Core
    from train.run import learning_rate, make_optimizer
    cfg = load_config("tiny")
    model = Core(50, cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    decay, plain = make_optimizer(model, cfg).param_groups
    decayed = {id(p) for p in decay["params"]}
    assert decay["weight_decay"] == cfg["optimizer"]["weight_decay"] > 0 and plain["weight_decay"] == 0
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            assert (id(p) in decayed) == (isinstance(module, torch.nn.Linear) and name == "weight"), (module, name)
    assert len(decay["params"]) + len(plain["params"]) == len(list(model.parameters()))
    peak, low = cfg["lr"], cfg["optimizer"]["min_lr_frac"]
    assert learning_rate(cfg, 0, 0.0) == pytest.approx(peak / cfg["warmup"])
    assert learning_rate(cfg, cfg["warmup"], 0.0) == pytest.approx(peak)
    assert learning_rate(cfg, 10 ** 6, 0.5) == pytest.approx(peak * (low + (1 - low) / 2))
    assert learning_rate(cfg, 10 ** 6, 1.0) == pytest.approx(peak * low)
    assert all(learning_rate(cfg, 10 ** 6, a) >= learning_rate(cfg, 10 ** 6, b)
               for a, b in zip([i / 10 for i in range(10)], [i / 10 for i in range(1, 11)]))
    assert not math.isnan(learning_rate(cfg, 0, 2.0))


def test_the_copy_head_can_write_a_word_that_was_never_a_target():
    import torch
    from model.net import CopyHead
    torch.manual_seed(0)
    head = CopyHead(8)
    with torch.no_grad():
        head.gate.bias.fill_(-50.0)  # all copying
    h = torch.randn(1, 5, 8)
    tokens = torch.tensor([[3, 7, 7, 9, 2]])
    gen_logits = torch.zeros(1, 5, 20)
    gen_logits[..., 11] = 50.0  # the output layer alone would always write word 11
    p = head(h, tokens, gen_logits).exp()
    assert torch.allclose(p.sum(-1), torch.ones(1, 5), atol=1e-6)
    for t in range(5):
        seen = set(tokens[0, : t + 1].tolist())
        assert p[0, t, sorted(seen)].sum() > 0.999  # only words already in the context
        assert p[0, t, 11] < 1e-3


def test_generation_lets_the_interpreter_answer_show_before_the_verdict():
    import torch
    from train.run import Data, generate
    cfg = load_config("tiny")
    data = Data(cfg)
    item = next(i for i in data.splits["val"] if i["task"] == "check" and i["answerable"])
    program = gen.target_for(item, "rules")[0]
    cut = program.index("end") + 1
    reply = gen.interpreter_reply(program[2:cut], item["facts"])
    script = program[:cut] + program[cut + len(reply):]  # what the model writes; the tool writes the reply

    class Scripted:
        router = None

        def logits(self, core, x, route):
            plen = len(item["prompt"])
            made = [data.itos[t] for t in x[0, plen:].tolist()]
            written = len(made) - (len(reply) if len(made) >= cut + len(reply) else 0)
            logits = torch.zeros(1, x.shape[1], len(data.itos))
            logits[0, -1, data.stoi[script[min(written, len(script) - 1)]]] = 1.0
            return logits

    outputs, calls = generate(Scripted(), None, data, [item], torch.ones(1, 1), cfg)
    assert outputs[0] == program and calls == [1]


# Review of PR #4 (8a5c5d8).

def test_the_copy_head_stays_normalised_with_a_large_vocabulary():
    import torch
    from model.net import CopyHead
    torch.manual_seed(1)
    head = CopyHead(4)
    vocab = 200000  # the old floor added vocab * 1e-9 = 0.0002 to the total
    out = head(torch.randn(1, 3, 4), torch.randint(0, vocab, (1, 3)), torch.zeros(1, 3, vocab))
    assert torch.allclose(torch.logsumexp(out.double(), -1), torch.zeros(1, 3, dtype=torch.float64), atol=2e-6)


def test_a_routed_arm_mixes_its_modules_probabilities_not_their_logs():
    import torch
    from train.evaluate import log_probs
    p1, p2 = torch.tensor([0.1554, 0.8250, 0.0196]), torch.tensor([0.4736, 0.0048, 0.5216])
    weights = torch.tensor([[0.5128, 0.4872]])

    class Fixed(torch.nn.Module):
        def __init__(self, p):
            super().__init__()
            self.p = p

        def forward(self, feats, tokens):
            return self.p.log().expand(1, tokens.shape[1], 3)

    class Core:
        def features(self, tokens):
            return torch.zeros(1, tokens.shape[1], 2)

    class Routed:
        router = object()
        mods = [Fixed(p1), Fixed(p2)]

    out = log_probs(Routed(), Core(), torch.zeros(1, 2, dtype=torch.long), weights).exp()
    mixture = 0.5128 * p1 + 0.4872 * p2
    assert torch.allclose(out[0, -1], mixture, atol=1e-5)  # the review's numbers
    assert int(out[0, -1].argmax()) == int(mixture.argmax()) == 1
    assert int((0.5128 * p1.log() + 0.4872 * p2.log()).argmax()) != 1  # what the old code picked


def test_a_rescore_interrupted_before_its_ledger_line_is_repaired_by_the_next_one(tiny_runs, tmp_path, monkeypatch,
                                                                                  secret_file):
    from train import common, rescore as rescoring
    from train.exam import run_exams
    out = _copy(tiny_runs[0], tmp_path / "crash")
    monkeypatch.setattr(common, "eval_source_hash", lambda root=None: "edited-grading-2")
    real = rescoring.register
    calls = {"n": 0}

    def crash_once(path, result):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt("killed between result.json and the ledger")
        return real(path, result)

    monkeypatch.setattr(rescoring, "register", crash_once)
    with pytest.raises(KeyboardInterrupt):
        rescoring.rescore("tiny", out)
    monkeypatch.setattr(rescoring, "register", real)
    rescored, current, refused = rescoring.rescore("tiny", out)
    assert len(current) == 1 and len(rescored) == len(ARMS) - 1 and not refused  # the interrupted run was current
    run_exams("tiny", out, budget_by="tokens", secret_file=secret_file)  # every run has exactly one current record


def test_an_edit_to_the_exam_command_makes_existing_evidence_stale(tiny_runs, tmp_path):
    import shutil
    from train.common import eval_source_hash
    for folder in ("tasks", "model", "train"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    before = eval_source_hash(tmp_path)
    path = tmp_path / "train" / "exam.py"
    path.write_text(path.read_text().replace("math.ceil(0.8 * seeds)", "math.ceil(0.5 * seeds)"))
    assert eval_source_hash(tmp_path) != before  # a gate rule changed after training is not silently accepted


# ---------- the bind head (experiments/arm_m_bind/PLAN.md) ----------

def _data(scale):
    from train.common import Data
    return Data(load_config(scale))


def test_without_the_bind_head_arm_m_starts_from_the_same_weights():
    """The scales that existed before the bind head keep their exact starting weights."""
    from train.common import new_arm
    from train.records import state_hash
    cfg = load_config("smoke")
    arm = new_arm("M", 0, _data("smoke"), cfg)
    assert count(arm) == 240013
    assert state_hash(arm.state_dict()) == "9af32d34d2fd696e1ab26b7b5d7adaeeb979e0329b8dfa49fe11c1c8d3e7e5c2"
    assert arm.mods[0].bind is None and not arm.binds


def test_the_bind_head_keeps_the_module_budget_and_needs_arm_m():
    for scale in ("smoke", "cpu_m1_rn"):
        cfg = load_config(scale)
        plain = count(Arm("M", 542, cfg["dim"], cfg["heads"], cfg["module_params"]))
        bound = count(Arm("M", 542, cfg["dim"], cfg["heads"], cfg["module_params"], bind=True))
        assert abs(plain - bound) <= 2 * cfg["dim"] + 1, (plain, bound)
    for name in ("A", "B", "C", "T"):
        with pytest.raises(ValueError):
            Arm(name, 542, 32, 4, 120000, bind=True)


def test_bind_targets_point_at_the_names_whose_values_the_answer_writes():
    from train.common import bind_targets, fact_slots
    prompt = ("rules : pago is quotient of product of dibo and zige and 1 0 0 . peda is difference of pago "
              "and zup . facts : zado 3 0 . dibo 1 1 . zup 5 9 . zige 1 . proposed : pago 0 . peda - 5 9 . "
              "ask : check peda ? =>").split()
    answer = "work : pago = calc ( 1 1 * 1 / 1 0 0 ) = 0 ; peda = calc ( 0 - 5 9 ) = - 5 9 ; answer ok <eos>"
    item = {"id": "x", "steps": [{"name": "pago", "formula": ["dibo", "*", "zige", "/", "1", "0", "0"]},
                                 {"name": "peda", "formula": ["pago", "-", "zup"]}]}
    tokens = prompt + answer.split()
    at = {tokens[p]: p for p, _ in fact_slots(prompt)}
    pago = len(prompt) + 2
    queries, chosen, slots = bind_targets(item, tokens, len(prompt))
    assert chosen == [at["dibo"], at["zige"], -1, pago, at["zup"]]
    assert [tokens[q + 1] for q in queries] == ["1", "1", "1", "0", "5"]
    assert slots == sorted(at.values()) + [pago, len(prompt) + 18]
    with pytest.raises(ValueError):  # a copy that would not write the answer's number
        bind_targets(item, prompt + answer.replace("calc ( 1 1", "calc ( 1 2").split(), len(prompt))


def test_bind_targets_copy_exactly_on_every_answer_of_every_split():
    from train.common import bind_targets
    data = _data("smoke")
    n = 0
    for items in data.splits.values():
        for item in items:
            target, _ = gen.target_for(item, "worked")
            queries, chosen, _ = bind_targets(item, item["prompt"] + target, len(item["prompt"]))
            n += sum(c >= 0 for c in chosen)
    assert n > 10000


def test_the_bind_head_chooses_only_earlier_slots_or_none():
    import torch
    from model.net import BindHead
    torch.manual_seed(0)
    head, h = BindHead(8), torch.randn(2, 6, 8)
    slots = torch.zeros(2, 6, dtype=torch.bool)
    slots[0, [1, 4]] = True
    scores = head(h, torch.tensor([0, 0, 1]), torch.tensor([3, 5, 5]), slots)
    finite = torch.isfinite(scores)
    assert finite[0].tolist() == [False, True, False, False, False, False, True]
    assert finite[1].tolist() == [False, True, False, False, True, False, True]
    assert finite[2].tolist() == [False] * 6 + [True]


def test_the_bind_loss_trains_the_head():
    import torch
    from model.net import Module
    from train.run import bind_loss
    torch.manual_seed(0)
    mod = Module(20, 16, 4, 32, bind=True)
    x = torch.randint(0, 20, (2, 7))
    rows = [{"bind": ([3, 5], [1, -1], [1, 2])}, {"bind": ([], [], [])}]
    _, h = mod(torch.randn(2, 7, 16), x, hidden=True)
    loss = bind_loss(mod.bind, h, rows)
    loss.backward()
    assert torch.isfinite(loss) and mod.bind.query.weight.grad.abs().sum() > 0


def test_the_decoder_copies_what_the_bind_head_chooses():
    """A module that writes the gold answer but a wrong digit at every copied operand, with a head
    that chooses the gold names: the decoder must write the gold answer exactly, tool replies included."""
    import torch
    from train.common import bind_targets
    from train.evaluate import generate
    data = _data("smoke")
    cfg = load_config("smoke")
    items = [i for i in data.splits["val"] if i["task"] in ("solve", "check") and i["answerable"]][:12]
    assert items
    for item in items:
        target, _ = gen.target_for(item, "worked")
        gold = data.ids(item["prompt"] + target)
        queries, chosen, _ = bind_targets(item, item["prompt"] + target, len(item["prompt"]))
        pick = dict(zip(queries, chosen))
        vocab = len(data.itos)

        class Head:
            def __call__(self, h, rows, cols, slots):
                col = int(cols[0])
                out = torch.full((1, h.shape[1] + 1), -1.0)
                c = pick.get(col, -1)
                out[0, h.shape[1] if c < 0 else c] = 1.0
                return out

        class Mod:
            bind = Head()

            def __call__(self, feats, x, hidden=False):
                logits = torch.zeros(x.shape[0], x.shape[1], vocab)
                for t in range(x.shape[1]):
                    nxt = gold[t + 1] if t + 1 < len(gold) else data.stoi[gen.EOS]
                    if pick.get(t, -1) >= 0:
                        nxt = data.stoi["9" if data.itos[nxt] != "9" else "8"]
                    logits[:, t, nxt] = 1.0
                return logits, torch.zeros(x.shape[0], x.shape[1], 1)

        class FakeArm:
            binds, router, mods = True, None, [Mod()]

        class FakeCore:
            def features(self, x):
                return x

        out, _ = generate(FakeArm(), FakeCore(), data, [item], torch.ones(1, 1), cfg)
        assert out[0] == target, (item["id"], out[0], target)


def test_a_bind_run_trains_and_is_scored_end_to_end(tmp_path):
    import torch
    from train.common import new_arm
    r = run_arm("M", 0, "tiny_bind", tmp_path)
    assert r["train"]["tokens"] >= load_config("tiny_bind")["arm_tokens"]
    assert set(gen.DEV_EXAMS) <= set(r["final"])
    cfg = load_config("tiny_bind")
    saved = torch.load(r["checkpoint"], weights_only=False)["model"]
    start = new_arm("M", 0, _data("tiny_bind"), cfg).state_dict()
    assert not torch.equal(saved["mods.0.bind.query.weight"], start["mods.0.bind.query.weight"])
    # The read-only tools that rebuild arm M by hand must load a bind run too.
    for cmd in ([sys.executable, "-m", "train.inspect", "--scale", "tiny_bind", "--seed", "0", "--arm", "M",
                 "--exam", "val", "--out", str(tmp_path)],
                [sys.executable, "experiments/arm_m_capacity/diagnose.py", "--scale", "tiny_bind", "--seed", "0",
                 "--out", str(tmp_path), "--splits", "val"]):
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]


# ---------- fresh names per exposure and the loss's parts (experiments/arm_m_fresh/PLAN.md) ----------

def test_the_training_code_renames_validation_exactly_as_the_diagnosis_does():
    sys.path.insert(0, str(ROOT / "experiments" / "arm_m_capacity"))
    import diagnose
    from train.common import pool_renamed
    items = _data("smoke").splits["val"]
    ours, theirs = pool_renamed(items), diagnose.pool_renamed(items)[0]
    assert [i["prompt"] for i in ours] == [i["prompt"] for i in theirs]
    assert [i["answer"] for i in ours] == [i["answer"] for i in theirs]


def test_fresh_names_change_only_the_names():
    import random
    from train.common import bind_targets, freshly_named
    data = _data("tiny_bind")
    pool = set(gen.NAME_POOL)
    changed = 0
    for item in data.train + data.splits["val"]:
        new = freshly_named(item, random.Random(item["id"]))
        assert len(new["prompt"]) == len(item["prompt"])
        for a, b in zip(item["prompt"], new["prompt"]):
            assert a == b or b in pool, (a, b)
            changed += a != b
        assert [t for t in new["prompt"] if t not in pool] == [t for t in item["prompt"] if t not in pool
                                                             and t not in gen.item_names(item)]
        old_t, new_t = gen.target_for(item, "worked")[0], gen.target_for(new, "worked")[0]
        assert len(old_t) == len(new_t)
        assert [t for t in new_t if t not in pool] == [t for t in old_t if t not in pool
                                                       and t not in gen.item_names(item)]
        if item["task"] in ("solve", "check") and item["answerable"]:
            assert bind_targets(new, new["prompt"] + new_t, len(new["prompt"]))[0] == \
                bind_targets(item, item["prompt"] + old_t, len(item["prompt"]))[0]
    assert changed > 1000
    item = data.train[0]
    assert freshly_named(item, random.Random(1))["prompt"] != freshly_named(item, random.Random(2))["prompt"]


def test_fresh_names_need_arm_m_with_its_bind_head(tmp_path, monkeypatch):
    import train.common as common
    cfg = dict(load_config("tiny"), fresh_names=True)
    monkeypatch.setattr("train.run.load_config", lambda scale: cfg)
    with pytest.raises(ValueError):
        run_arm("M", 0, "tiny", tmp_path)


def test_a_fresh_names_run_draws_the_same_batches_and_logs_the_loss_parts(tmp_path):
    bound = run_arm("M", 0, "tiny_bind", tmp_path / "b")
    fresh = run_arm("M", 0, "tiny_fresh", tmp_path / "f")
    for key in ("steps", "tokens", "padded_tokens", "supervised_tokens"):
        assert fresh["train"][key] == bound["train"][key], key
    assert fresh["checkpoint_sha"] != bound["checkpoint_sha"]
    for r in (bound, fresh):
        log = r["loss_log"]
        assert log and log[-1]["step"] == r["train"]["steps"]
        assert sum(e["train_steps"] for e in log) == r["train"]["steps"]
        for e in log:
            assert set(e["train"]) == {"lm", "bind"} and e["train"]["bind"] >= 0
            for split in ("val", "val_poolnames"):
                assert set(e[split]) >= {"lm", "bind", "total"} and e[split]["examples"] > 0
