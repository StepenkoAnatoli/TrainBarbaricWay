"""Tests for the five arms, checkpointing and reproducibility. CPU only, tiny scale."""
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
    cfg = load_config(scale)
    sizes = {name: count(Arm(name, 100, cfg["dim"], cfg["heads"], cfg["module_params"])) for name in ARMS}
    assert max(sizes.values()) / min(sizes.values()) < 1.02, sizes
    for size in sizes.values():
        assert abs(size - cfg["module_params"]) / cfg["module_params"] < 0.02


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny")
    return out, {name: run_arm(name, 0, "tiny", out) for name in sorted(ARMS)}


def test_every_arm_trains_and_is_scored_on_every_exam(tiny_runs):
    _, runs = tiny_runs
    assert set(runs) == {"A", "B", "C", "M", "T"}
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
    tokens = [r["train"]["tokens"] for r in runs.values()]
    assert max(tokens) / min(tokens) < 1.02, tokens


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
    cfg = {"lr": 0.01, "warmup": 1, "ckpt_every": 1}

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
    assert abs(a["train"]["est_operations"] - m["train"]["est_operations"]) / m["train"]["est_operations"] < 0.02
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
    monkeypatch.setattr(run, "source_hash", lambda root=None: "edited-source")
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


def test_final_exams_stay_sealed_until_the_gate_passes(tiny_runs, monkeypatch, tmp_path):
    import train.exam as exam
    out, _ = tiny_runs
    strict = dict(load_config("tiny"), gate_score=101)
    monkeypatch.setattr(exam, "load_config", lambda scale: strict)  # test-only: no code path accepts a threshold
    with pytest.raises(exam.GateClosed):
        exam.run_exams("tiny", out, budget_by="tokens")
    monkeypatch.undo()
    with pytest.raises(exam.GateClosed):  # no runs at all: too few seeds
        exam.run_exams("tiny", tmp_path, budget_by="tokens")
    assert not (out / "tiny" / "exam_ledger.jsonl").exists()


def test_the_gate_threshold_cannot_be_overridden_in_code():
    import inspect as _inspect
    from train.exam import gate, run_exams
    assert list(_inspect.signature(gate).parameters) == ["runs", "cfg"]
    assert list(_inspect.signature(run_exams).parameters) == ["scale", "out", "budget_by"]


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


def test_a_half_written_last_line_is_repaired_and_kept_aside(tmp_path):
    from train.run import read_ledger, register
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"run_id": "a", "fingerprint": "1"}) + "\n" + '{"run_id": "b", "finger')
    assert [r["run_id"] for r in read_ledger(path)] == ["a"]
    assert register(path, {"run_id": "c", "fingerprint": "2"})
    assert [r["run_id"] for r in read_ledger(path)] == ["a", "c"]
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


def test_final_exams_open_once_the_gate_passes(tiny_runs):
    from train.exam import run_exams
    out, runs = tiny_runs
    results = run_exams("tiny", out, budget_by="tokens")  # the tiny gate is set to 0
    assert sorted(r["arm"] for r in results) == sorted(runs)
    for r in results:
        assert set(r["final"]) == set(gen.EXAMS) and set(r["start"]) == set(gen.EXAMS)
    again = run_exams("tiny", out, budget_by="tokens")
    lines = (out / "tiny" / "exam_ledger.jsonl").read_text().splitlines()
    assert len(lines) == len(runs)
    assert [r["final"]["unseen"]["score"] for r in again] == [r["final"]["unseen"]["score"] for r in results]


def test_the_gate_needs_enough_seeds():
    from train.exam import gate
    cfg = {"gate_score": 60, "gate_seeds": 10}
    passing = {"arm": "M", "final": {"val": {"score": 70}}}
    failing = {"arm": "M", "final": {"val": {"score": 50}}}
    assert not gate([passing] * 9, cfg)[0]
    assert gate([passing] * 8 + [failing] * 2, cfg)[0]
    assert not gate([passing] * 7 + [failing] * 3, cfg)[0]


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
