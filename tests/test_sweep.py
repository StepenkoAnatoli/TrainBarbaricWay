"""Tests for the arm M compute sweep (train/sweep.py). CPU only, tiny scale."""
import json
import math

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
    done = tmp_path / every[0] / "seed0" / "M" / "result.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    assert sorted(n for lane in sweep.plan(0, 2, out=tmp_path) for n in lane) == every[1:]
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
