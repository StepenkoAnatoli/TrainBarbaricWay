"""Tests for the arm M compute sweep (train/sweep.py). CPU only, tiny scale."""
import json
import math

import pytest

import torch

from model.net import Core
from train import common, evaluate, run, sweep


def _tiny(**extra):
    return dict(common.load_config("tiny"), **extra)


def _strip_timing(obj):
    """Scores without the wall-clock field, which differs between any two evaluations."""
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if k != "ms_per_answer"}
    if isinstance(obj, list):
        return [_strip_timing(v) for v in obj]
    return obj


def _setup(seed=0):
    cfg = _tiny()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = common.Data(cfg)
    torch.manual_seed(seed)
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]).eval()
    torch.manual_seed(99)
    arm = common.new_arm("M", seed, data, cfg)
    with torch.no_grad():  # a "trained" arm that differs from the untrained one
        for p in arm.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return cfg, data, core, arm


def test_cached_scoring_gives_what_score_run_gives_on_a_miss_and_on_a_hit(tmp_path):
    cfg, data, core, arm = _setup()
    expected = evaluate.score_run(arm, core, data, cfg, "M", 0)
    scorer = sweep.cached_score_run(tmp_path)
    miss = scorer(arm, core, data, cfg, "M", 0)
    assert len(list(tmp_path.glob("start-*.json"))) == 1
    hit = scorer(arm, core, data, cfg, "M", 0)
    for got in (miss, hit):
        assert _strip_timing(json.loads(json.dumps(got))) == _strip_timing(json.loads(json.dumps(expected)))


def test_the_start_cache_is_not_shared_across_module_size_seed_or_core(tmp_path):
    cfg, data, core, _ = _setup()
    keys = {sweep.start_key(core, data, cfg, "M", 0)}
    keys.add(sweep.start_key(core, data, dict(cfg, module_params=cfg["module_params"] * 2), "M", 0))
    keys.add(sweep.start_key(core, data, cfg, "M", 1))
    other = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    keys.add(sweep.start_key(other, data, cfg, "M", 0))
    keys.add(sweep.start_key(core, data, dict(cfg, max_new=cfg["max_new"] + 1), "M", 0))
    assert len(keys) == 5
    # Budget alone does not change the untrained arm, so it shares the entry.
    assert sweep.start_key(core, data, dict(cfg, arm_tokens=1), "M", 0) == sweep.start_key(core, data, cfg, "M", 0)


def test_points_spend_the_budget_and_change_nothing_else():
    s = sweep.load_sweep()
    pts = sweep.points(s)
    assert len(pts) == len(s["budgets_nd"]) * len(s["module_params"])
    assert len({p[0] for p in pts}) == len(pts)
    base = dict(common.load_config(s["base_scale"]), **s["overrides"])
    for name, nd, n, cfg in pts:
        assert abs(cfg["arm_tokens"] * n - nd) / nd < 1e-6
        changed = {k for k in cfg if cfg[k] != base.get(k)}
        assert changed <= {"module_params", "arm_tokens", "seeds", "note"}, (name, changed)
    # Every point of a seed shares the core's training settings, so the cores are the same.
    core_keys = ("dim", "heads", "core_layers", "core_hidden", "core_tokens", "max_len", "batch", "lr",
                 "warmup", "optimizer", "n_train", "data_seed")
    assert len({json.dumps([p[3][k] for k in core_keys]) for p in pts}) == 1


def test_shared_data_is_built_once_and_equals_a_fresh_build():
    cfg = _tiny()
    sweep._DATA.clear()
    a, b = sweep.shared_data(cfg), sweep.shared_data(dict(cfg, module_params=1))
    assert a is b
    assert a.hashes == common.Data(cfg).hashes
    assert sweep.shared_data(dict(cfg, n_val=cfg["n_val"] + 1)) is not a


def test_configs_puts_the_originals_back():
    before = run.load_config, run.Data, run.score_run
    with sweep.configs({"x": {"a": 1}}, "/nonexistent") as r:
        assert r.load_config("x") == {"a": 1}
        assert r.load_config("tiny") == common.load_config("tiny")
    assert (run.load_config, run.Data, run.score_run) == before


def test_fit_finds_a_known_optimum():
    # loss = (log N - log N*)^2 + const, with N* = C^0.5 / 3: tokens per parameter 9 at every budget
    rows = []
    for c in (1e11, 1e12, 1e13):
        best = math.sqrt(c) / 3
        for n in (best / 4, best / 2, best, best * 2, best * 4):
            rows.append({"C": c, "N": n, "seed": 0, "val_loss": 0.1 * (math.log(n) - math.log(best)) ** 2 + 1})
    f = sweep.fit(rows)
    for e in f["per_budget"]:
        assert abs(e["fitted_tokens_per_param"] - 9) < 0.01 and e["inside_grid"]
    assert abs(f["scaling"]["N_opt_exponent"] - 0.5) < 1e-3 and abs(f["scaling"]["D_opt_exponent"] - 0.5) < 1e-3


def test_fit_reports_no_minimum_when_the_curve_has_none():
    rows = [{"C": 1e12, "N": n, "seed": 0, "val_loss": 1 / n} for n in (1e5, 2e5, 4e5)]
    e = sweep.fit(rows)["per_budget"][0]
    assert e["best_measured_N"] == 4e5 and (e["fitted_N"] is None or not e["inside_grid"])
    assert sweep.fit(rows)["scaling"] is None


def test_plan_shares_every_unfinished_point_out_once(tmp_path):
    every = sorted(p[0] for p in sweep.points(sweep.load_sweep()))
    lanes = sweep.plan(0, 2, out=tmp_path)
    assert len(lanes) == 2 and sorted(n for lane in lanes for n in lane) == every
    # A result file that does not match the current fingerprints is never counted as finished.
    done = tmp_path / every[0] / "seed0" / "M" / "result.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    import pytest
    with pytest.raises(sweep.StaleResults, match=every[0]):
        sweep.plan(0, 2, out=tmp_path)
    assert sorted(n for lane in sweep.plan(1, 2, out=tmp_path) for n in lane) == every
    top = max(sweep.load_sweep()["budgets_nd"])
    only = [n for lane in sweep.plan(1, 1, out=tmp_path, budget=top) for n in lane]
    assert only and sorted(only) == sorted(p[0] for p in sweep.points(sweep.load_sweep()) if p[1] == top)


def test_loss_model_recovers_known_exponents_and_optimal_split():
    e, a, alpha, b, beta = 0.2, 40.0, 0.5, 300.0, 0.4
    rows = []
    for c in (1e11, 1e12, 1e13):
        for n in (3e4, 1e5, 3e5, 1e6):
            d = c / n
            rows.append({"C": c, "N": n, "D": d, "seed": 0, "val_loss": e + a / n ** alpha + b / d ** beta})
    m = sweep.fit_loss_model(rows)
    assert abs(m["alpha"] - alpha) < 0.011 and abs(m["beta"] - beta) < 0.011 and m["rms_error"] < 1e-3
    # The optimum minimises the fitted loss along N x D = C.
    for c in (1e12, 1e14):
        n, d = sweep.optimal_split(m, c)
        loss = lambda n: m["E"] + m["A"] / n ** m["alpha"] + m["B"] / (c / n) ** m["beta"]
        assert loss(n) <= min(loss(n * 1.05), loss(n / 1.05)) and abs(n * d - c) / c < 1e-9


# --- review of PR #5: cache key, stale and unregistered results, concurrent writes ---

def test_the_start_cache_key_follows_the_training_and_model_code(monkeypatch):
    cfg, data, core, _ = _setup()
    before = sweep.start_key(core, data, cfg, "M", 0)
    monkeypatch.setattr(common, "train_source_hash", lambda root=common.ROOT: "other model code")
    assert sweep.start_key(core, data, cfg, "M", 0) != before


def _tiny_sweep(tmp_path, **overrides):
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps({"base_scale": "tiny", "overrides": overrides, "module_params": [120000],
                                "budgets_nd": [120000 * 20000], "seeds": [0]}))
    return path


def test_a_crash_before_the_ledger_line_is_repaired_on_resume_and_never_skipped(tmp_path):
    import subprocess
    import sys
    cfg_path, out = _tiny_sweep(tmp_path), tmp_path / "runs"
    (name, _, _, cfg), = sweep.points(sweep.load_sweep(cfg_path))
    crash = (f"from train import sweep\n"
             f"table = {{p[0]: p[3] for p in sweep.points(sweep.load_sweep({str(cfg_path)!r}))}}\n"
             f"with sweep.configs(table, {str(out / 'start_cache')!r}) as run:\n"
             f"    run.run_arm('M', 0, {name!r}, {str(out)!r}, crash_before_ledger=True)\n")
    proc = subprocess.run([sys.executable, "-c", crash], cwd=common.ROOT, capture_output=True, text=True)
    assert proc.returncode == 9, proc.stderr[-2000:]
    assert sweep.check_result(name, 0, cfg, out) == "unregistered"
    # The point is planned (not skipped) and resuming writes the lost line without retraining.
    assert sweep.plan(0, 1, cfg_path, out) == [[name]]
    saved = sweep.result_path(name, 0, out).read_text()
    sweep.train_points([name], 0, out, cfg_path)
    assert sweep.result_path(name, 0, out).read_text() == saved
    from train.records import read_ledger
    records, _ = read_ledger(out / name / "ledger.jsonl")
    assert len(records) == 1 and sweep.check_result(name, 0, cfg, out) == "current"
    assert sweep.plan(0, 1, cfg_path, out) == []
    assert [r["point"] for r in sweep.results(out, cfg_path)] == [name]

    # Changed settings: the old result is stale. Planning stops, and the report leaves it out.
    stale_path = _tiny_sweep(tmp_path, lr=0.001)
    stale_cfg = sweep.points(sweep.load_sweep(stale_path))[0][3]
    assert sweep.check_result(name, 0, stale_cfg, out).startswith("stale: trained")
    import pytest
    with pytest.raises(sweep.StaleResults):
        sweep.plan(0, 1, stale_path, out)
    excluded = []
    assert sweep.results(out, stale_path, excluded) == [] and excluded[0]["state"].startswith("stale")
    # Changed evaluation settings: stale too, for the other reason.
    eval_cfg = sweep.points(sweep.load_sweep(_tiny_sweep(tmp_path, max_new=cfg["max_new"] + 1)))[0][3]
    assert sweep.check_result(name, 0, eval_cfg, out).startswith("stale: scored")


def _write_many(path, text, n):
    from train.records import atomic_write_text
    for _ in range(n):
        atomic_write_text(path, text)


def test_writers_of_the_same_file_in_several_processes_never_fail_or_mix(tmp_path):
    import multiprocessing as mp
    path = tmp_path / "start-x.json"
    texts = [json.dumps({"writer": i, "pad": "x" * 200000}) for i in range(4)]
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_write_many, args=(path, t, 150)) for t in texts]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert [p.exitcode for p in procs] == [0, 0, 0, 0]
    assert path.read_text() in texts
    assert list(tmp_path.glob("*.tmp")) == []
    assert oct(path.stat().st_mode & 0o777) == oct(0o644)


def test_noisy_losses_still_give_exponents_near_the_truth():
    import random
    rng = random.Random(0)
    e, a, alpha, b, beta = 0.2, 40.0, 0.5, 300.0, 0.4
    rows = []
    for c in (1e11, 1e12, 1e13):
        for n in (3e4, 1e5, 3e5, 1e6):
            loss = e + a / n ** alpha + b / (c / n) ** beta
            rows.append({"C": c, "N": n, "D": c / n, "seed": 0, "val_loss": loss * (1 + rng.gauss(0, 0.01))})
    m = sweep.fit_loss_model(rows)
    assert abs(m["alpha"] - alpha) < 0.15 and abs(m["beta"] - beta) < 0.15


# --- break test 2026-12-25: H11 (point names) and H14 (a seed or budget the sweep lacks) ---

def test_sweep_points_that_would_share_a_run_folder_are_refused():
    cfg = {"base_scale": "tiny", "overrides": {}, "module_params": [80000, 80500], "budgets_nd": [1e9], "seeds": [0]}
    with pytest.raises(ValueError, match="share a name"):
        sweep.points(cfg)
    same_budget = dict(cfg, module_params=[80000], budgets_nd=[1.0001e9, 1.0002e9])
    with pytest.raises(ValueError, match="share a name"):
        sweep.points(same_budget)
    assert len(sweep.points(dict(cfg, module_params=[80000, 81000]))) == 2


def test_a_seed_or_budget_the_sweep_lacks_is_an_error_not_an_empty_success(tmp_path):
    import subprocess
    import sys
    with pytest.raises(sweep.NoPoints, match="seed 5"):
        sweep.plan(5, 1, out=tmp_path)
    with pytest.raises(sweep.NoPoints, match="budget"):
        sweep.plan(0, 1, out=tmp_path, budget=1.23e45)
    for extra in (["--seed", "5"], ["--seed", "0", "--budget", "1.23e45"]):
        proc = subprocess.run([sys.executable, "-m", "train.sweep", *extra, "--out", str(tmp_path / "o")],
                              cwd=common.ROOT, capture_output=True, text=True, timeout=600)
        assert proc.returncode != 0 and "no sweep point" in proc.stderr, (proc.returncode, proc.stderr[-500:])
        assert not (tmp_path / "o").exists() or not list((tmp_path / "o").rglob("result.json"))
