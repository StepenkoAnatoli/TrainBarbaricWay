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
            for exam in ["val"] + gen.EXAMS:
                assert 0 <= r[phase][exam]["score"] <= 100
                assert r[phase][exam]["second_checked"] >= 1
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
    for exam in gen.EXAMS:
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
