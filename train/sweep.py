"""Compute-optimal sweep of arm M on CPU (experiments/sweep_m).

    python -m train.sweep --list                 # the grid
    python -m train.sweep --seed 0 --jobs 2      # train every point of a seed, two at a time
    python -m train.sweep --report               # table, fit and summary from the finished runs

Each point is arm M with one module size N, trained on D = C / N tokens, for
one budget C = N x D. Everything else is the smoke scale with the sweep's
overrides, so the frozen core is the same at every point of a seed. Each point
is its own scale, with its own run folder and ledger under runs/sweep_m/, and
uses train.run.run_arm unchanged: checkpoints, resume and fingerprints work as
in EXP-001. A stopped sweep resumes where it stopped when run again.

This file is not part of either fingerprint: it only chooses settings, and the
settings are in every run's fingerprint.
"""
import argparse
import collections
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from train import common

ROOT = common.ROOT
SWEEP = ROOT / "experiments" / "sweep_m"
CONFIG = SWEEP / "config.json"
OUT = ROOT / "runs" / "sweep_m"
EXAMS = ("val", "dev_seen", "dev_harder", "dev_combo", "dev_cross", "dev_renamed", "dev_unseen", "dev_transfer")


def load_sweep(path=CONFIG):
    return json.loads(Path(path).read_text())


def point_name(nd, n):
    return f"sweepM-c{nd:.2e}-n{n // 1000}k".replace("+", "")


def points(sweep):
    """[(scale name, budget C, module size N, config)] in a fixed order."""
    base = dict(common.load_config(sweep["base_scale"]), **sweep["overrides"])
    out = []
    for nd in sweep["budgets_nd"]:
        for n in sweep["module_params"]:
            cfg = dict(base, module_params=n, arm_tokens=int(round(nd / n)), seeds=sweep["seeds"],
                       note=f"sweep_m point: C={nd:.3g}, N={n}")
            out.append((point_name(nd, n), nd, n, cfg))
    twice = sorted(name for name, k in collections.Counter(o[0] for o in out).items() if k > 1)
    if twice:  # one name is one run folder and ledger: two points there would overwrite or block each other
        raise ValueError(f"sweep points share a name {twice}: give module sizes in different thousands "
                         f"and budgets that differ in their first three figures")
    return out


_DATA = {}


def shared_data(cfg, pool_frac=1.0):
    """train.common.Data, built once per process for each data setting. Data depends only on
    these keys, and the sweep's points of a seed share them."""
    key = (cfg["data_seed"], cfg["n_train"], cfg["n_val"], cfg["n_exam"], pool_frac)
    if key not in _DATA:
        _DATA[key] = common.Data(cfg, pool_frac)
    return _DATA[key]


def start_key(core, data, cfg, name, seed):
    """Everything an untrained arm's scores depend on: its starting weights (the arm, the seed and
    the module size), the frozen core's weights, the data, the code that builds and runs the model
    (the training fingerprint's files), and the evaluation code and settings."""
    from train.records import state_hash
    return common.sha({"arm": name, "seed": seed, "module_params": cfg["module_params"],
                       "core": state_hash(core.state_dict()), "data": data.hashes,
                       "train_source": common.train_source_hash(),
                       "eval_source": common.eval_source_hash(), "eval_settings": common.eval_settings(cfg),
                       "shape": [cfg[k] for k in ("dim", "heads", "core_layers", "core_hidden", "max_len")]})


def cached_score_run(cache_dir):
    """train.evaluate.score_run, with the untrained arm's scores kept on disk.

    The untrained arm is the same at every budget of a module size, and scoring it is slow
    (it rarely stops writing). The steps are those of score_run; tests check the two agree.
    """
    from train import evaluate as ev

    def score_run(arm, core, data, cfg, name, seed, state_curve=None):
        path = Path(cache_dir) / f"start-{start_key(core, data, cfg, name, seed)}.json"
        if path.exists():
            start = json.loads(path.read_text())
        else:
            untrained = ev.new_arm(name, seed, data, cfg).eval()
            start = {e: ev.evaluate_split(untrained, core, data, e, cfg) for e in ev.PHASES}
            start["val_loss"] = round(ev.val_loss(untrained, core, data, cfg), 5)
            path.parent.mkdir(parents=True, exist_ok=True)
            common_write(path, json.dumps(start))
        arm.eval()
        final = {e: ev.evaluate_split(arm, core, data, e, cfg) for e in ev.PHASES}
        final["val_loss"] = round(ev.val_loss(arm, core, data, cfg), 5)
        gains = {f: round(final["dev_unseen"]["score_by_form"][f] - start["dev_unseen"]["score_by_form"][f], 2)
                 for f in ev.gen.FORMS}
        return start, final, {e: ev.floors.guessing_floor(data.splits[e]) for e in ev.PHASES}, gains

    return score_run


@contextmanager
def configs(table, cache_dir):
    """Let train.run read the sweep's generated configs by scale name, share the data across
    points, and keep the untrained arms' scores."""
    from train import run
    saved = run.load_config, run.Data, run.score_run
    original = saved[0]
    run.load_config = lambda scale: table[scale] if scale in table else original(scale)
    run.Data = shared_data
    run.score_run = cached_score_run(cache_dir)
    try:
        yield run
    finally:
        run.load_config, run.Data, run.score_run = saved


def train_points(names, seed, out=OUT, sweep_path=CONFIG):
    table = {p[0]: p[3] for p in points(load_sweep(sweep_path))}
    missing = [n for n in names if n not in table]
    if missing:
        raise SystemExit(f"no sweep point {missing}")
    results = []
    with configs(table, Path(out) / "start_cache") as run:
        for name in names:
            release_memory()
            r = run.run_arm("M", seed, name, out)
            print(name, "seed", seed, "val_loss", r["final"]["val_loss"], "val", r["final"]["val"]["score"],
                  f"{r['train']['seconds']:.0f}s", flush=True)
            results.append(r)
    return results


def release_memory():
    """Give freed memory back to the system between points, so two processes fit side by side.
    Each point builds and drops about a gigabyte of training examples for its core."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # not glibc
        pass


def result_path(name, seed, out=OUT):
    return Path(out) / name / f"seed{seed}" / "M" / "result.json"


def check_result(name, seed, cfg, out=OUT):
    """State of a point's saved result: "missing", "current" (fingerprints match the current
    settings and code, and the ledger has it), "unregistered" (current, but its ledger line was
    lost, for example to a crash between writing the result and registering it), or "stale: ..."
    (made with other settings or code).

    The expected fingerprints are computed as train.run.run_arm computes them, from the current
    config and code. The data hashes are taken from the result: they follow from the data settings
    and the generator, which the config and the training fingerprint already cover.
    """
    from types import SimpleNamespace
    from train.records import read_ledger
    path = result_path(name, seed, out)
    if not path.exists():
        return "missing"
    r = json.loads(path.read_text())
    data = SimpleNamespace(hashes=r.get("data_hashes"))
    tag = common.run_tag("M", 1.0, "tokens")
    _, fp = common.fingerprints(cfg, data, seed, "M", tag, 1.0, "tokens")
    if r.get("fingerprint") != fp:
        return "stale: trained with other settings, data or training code"
    if r.get("eval_fingerprint") != common.eval_fingerprint(fp, cfg):
        return "stale: scored with other evaluation code or settings"
    records, _ = read_ledger(Path(out) / name / "ledger.jsonl")
    if not any(x.get("run_id") == r.get("run_id") and x.get("fingerprint") == fp
               and x.get("eval_fingerprint") == r.get("eval_fingerprint") for x in records):
        return "unregistered"
    return "current"


def states(seed, sweep_path=CONFIG, out=OUT, budget=None):
    """{point name: state} for the points of one seed (and budget, if given)."""
    return {name: check_result(name, seed, cfg, out) for name, nd, _, cfg in points(load_sweep(sweep_path))
            if seed in cfg["seeds"] and (budget is None or math.isclose(nd, budget, rel_tol=1e-9))}


class StaleResults(RuntimeError):
    """Saved results that no longer match the sweep's settings or code."""


class NoPoints(ValueError):
    """A seed or budget that matches no point of the sweep."""


def estimated_seconds(cfg):
    """Rough CPU time of a point, for sharing the points out between processes: training at a
    speed measured on this machine for each module size, plus a fixed cost for data, core and scoring."""
    speed = 18800 * (80000 / cfg["module_params"]) ** 0.45  # tokens per second, fitted to 80k..640k
    return cfg["arm_tokens"] / speed + 360


def plan(seed, jobs, sweep_path=CONFIG, out=OUT, budget=None):
    """The points of one seed (and budget, if given) that need work, shared out between `jobs`
    processes, longest first onto the least loaded.

    A missing result is trained. An unregistered one is handed to run_arm too, which checks it and
    writes its lost ledger line; it costs almost nothing. A current one needs no work. A stale one
    stops the plan: it must be moved away or retrained in a new --out folder, never counted.
    """
    found = states(seed, sweep_path, out, budget)
    if not found:  # a seed or budget the sweep does not have: nothing to do is not "done"
        sweep = load_sweep(sweep_path)
        raise NoPoints(f"no sweep point for seed {seed}" + ("" if budget is None else f" and budget {budget:g}")
                       + f"; the sweep has seeds {sweep['seeds']} and budgets {sweep['budgets_nd']}")
    stale = {n: st for n, st in found.items() if st.startswith("stale")}
    if stale:
        raise StaleResults("; ".join(f"{n}: {st}" for n, st in sorted(stale.items()))
                           + f". Use a new --out folder or move these results away from {out}.")
    cfgs = {p[0]: p[3] for p in points(load_sweep(sweep_path))}
    cost = {n: estimated_seconds(cfgs[n]) if st == "missing" else 1.0 for n, st in found.items() if st != "current"}
    lanes = [[0.0, []] for _ in range(jobs)]
    for name in sorted(cost, key=lambda n: -cost[n]):
        lane = min(lanes, key=lambda x: x[0])
        lane[0] += cost[name]
        lane[1].append(name)
    return [lane[1] for lane in lanes if lane[1]]


def train_all(seed, jobs, out=OUT, sweep_path=CONFIG, budget=None):
    """Every point of one seed (and budget, if given) in `jobs` processes, each with one thread.
    Each process needs about 3 GB at its peak."""
    procs = []
    for names in plan(seed, jobs, sweep_path, out, budget):
        cmd = [sys.executable, "-m", "train.sweep", "--points", ",".join(names), "--seed", str(seed),
               "--out", str(out), "--config", str(sweep_path)]
        procs.append((names, subprocess.Popen(cmd, cwd=ROOT)))
    return [(names, p.wait()) for names, p in procs if p.wait()]


def results(out=OUT, sweep_path=CONFIG, excluded=None):
    """Finished runs of the sweep, one row per (point, seed). Only results that match the current
    settings and code and are in their ledger count; the others go into `excluded`, if given."""
    rows = []
    for name, nd, n, cfg in points(load_sweep(sweep_path)):
        for seed in cfg["seeds"]:
            state = check_result(name, seed, cfg, out)
            if state == "missing":
                continue
            if state != "current":
                if excluded is not None:
                    excluded.append({"point": name, "seed": seed, "state": state})
                continue
            r = json.loads(result_path(name, seed, out).read_text())
            final, floors = r["final"], r["floors"]
            rows.append({
                "point": name, "seed": seed, "C": nd, "N_target": n, "N": r["params"]["trainable"],
                "D": r["train"]["tokens"], "tokens_per_param": round(r["train"]["tokens"] / r["params"]["trainable"], 2),
                "passes": round(r["train"]["tokens"] / pool_tokens(cfg), 3),
                "seconds": r["train"]["seconds"], "est_operations": r["train"]["est_operations"],
                "val_loss": final["val_loss"], "start_val_loss": r["start"]["val_loss"],
                **{f"{e}": final[e]["score"] for e in EXAMS},
                **{f"{e}_floor": floors[e]["grounded"] for e in EXAMS},
                "fingerprint": r["fingerprint"], "eval_fingerprint": r["eval_fingerprint"],
                "git_commit": r["git_commit"], "git_dirty": r["git_dirty"],
            })
    return rows


_POOL = {}


def pool_tokens(cfg):
    """Tokens in one pass over arm M's training pool, estimated from a fixed sample of it."""
    key = (cfg["data_seed"], cfg["n_train"])
    if key not in _POOL:
        from tasks import gen
        sample = gen.build("train", 4000, cfg["data_seed"])
        lengths = [len(i["prompt"]) + len(gen.target_for(i, "worked")[0]) for i in sample]
        _POOL[key] = sum(lengths) / len(lengths) * cfg["n_train"]
    return _POOL[key]


def fit_parabola(xs, ys):
    """Least-squares y = a x^2 + b x + c. Returns (a, b, c)."""
    import numpy as np
    a, b, c = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)
    return float(a), float(b), float(c)


def fit(rows):
    """Per budget: the size with the lowest validation loss, measured and from a parabola in log N.
    Across budgets: N_opt and D_opt as powers of C (Chinchilla's approach 2)."""
    by_c = {}
    for r in rows:
        by_c.setdefault(r["C"], {}).setdefault(r["N"], []).append(r)
    per_budget = []
    for c, sizes in sorted(by_c.items()):
        ns = sorted(sizes)
        loss = [sum(x["val_loss"] for x in sizes[n]) / len(sizes[n]) for n in ns]
        best = ns[loss.index(min(loss))]
        entry = {"C": c, "sizes": ns, "mean_val_loss": [round(v, 5) for v in loss], "best_measured_N": best,
                 "best_measured_tokens_per_param": round(c / best ** 2, 2), "seeds": sorted({x["seed"] for n in ns for x in sizes[n]})}
        if len(ns) >= 3:
            a, b, _ = fit_parabola([math.log(n) for n in ns], loss)
            if a > 0:
                n_opt = math.exp(-b / (2 * a))
                entry.update(fitted_N=round(n_opt), fitted_D=round(c / n_opt),
                             fitted_tokens_per_param=round(c / n_opt ** 2, 2),
                             inside_grid=ns[0] <= n_opt <= ns[-1])
            else:
                entry["fitted_N"] = None  # no minimum: the curve bends the wrong way
        per_budget.append(entry)
    usable = [e for e in per_budget if e.get("fitted_N") and e.get("inside_grid")]
    scaling = None
    if len(usable) >= 2:
        import numpy as np
        lc = np.log([e["C"] for e in usable])
        a_n = float(np.polyfit(lc, np.log([e["fitted_N"] for e in usable]), 1)[0])
        a_d = float(np.polyfit(lc, np.log([e["fitted_D"] for e in usable]), 1)[0])
        scaling = {"N_opt_exponent": round(a_n, 3), "D_opt_exponent": round(a_d, 3), "budgets_used": len(usable)}
    return {"per_budget": per_budget, "scaling": scaling}


def fit_loss_model(rows, alphas=None, betas=None):
    """Chinchilla's approach 3: L(N, D) = E + A / N^alpha + B / D^beta, least squares on every run.

    For fixed alpha and beta the model is linear in E, A and B, so those are solved exactly on a
    grid of exponents and the best pair is kept. Returns the fit, or None if no fit has E, A, B >= 0.
    """
    import numpy as np
    alphas = np.arange(0.05, 2.0001, 0.01) if alphas is None else alphas
    betas = np.arange(0.05, 2.0001, 0.01) if betas is None else betas
    n = np.array([r["N"] for r in rows], float)
    d = np.array([r["D"] for r in rows], float)
    y = np.array([r["val_loss"] for r in rows], float)
    best = None
    for a in alphas:
        for b in betas:
            x = np.stack([np.ones_like(n), n ** -a, d ** -b], 1)
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            if (coef < 0).any():
                continue
            err = float(((x @ coef - y) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, float(a), float(b), coef)
    if best is None:
        return None
    err, a, b, (e, big_a, big_b) = best
    return {"E": float(e), "A": float(big_a), "alpha": round(a, 3), "B": float(big_b), "beta": round(b, 3),
            "rms_error": round(math.sqrt(err / len(rows)), 5), "runs": len(rows)}


def optimal_split(model, c):
    """N and D that minimise the fitted loss at budget C = N x D."""
    a, b = model["alpha"], model["beta"]
    g = (a * model["A"] / (b * model["B"])) ** (1 / (a + b))
    n = g * c ** (b / (a + b))
    return n, c / n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--points", help="train these points, comma-separated, in one process (used by --jobs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1, help="processes side by side; each needs about 3 GB")
    ap.add_argument("--budget", type=float, default=None, help="train only the points of this budget C")
    ap.add_argument("--report", action="store_true", help="write results.json from the finished runs")
    ap.add_argument("--write", default=str(SWEEP / "results.json"), help="where --report writes")
    args = ap.parse_args()
    sweep = load_sweep(args.config)
    if args.list:
        for name, nd, n, cfg in points(sweep):
            print(f"{name:28} C={nd:.2e}  N={n:>8}  D={cfg['arm_tokens']:>10,}  D/N={cfg['arm_tokens'] / n:7.1f}")
        return
    if args.report:
        excluded = []
        rows = results(args.out, args.config, excluded)
        for e in excluded:
            print(f"left out {e['point']} seed {e['seed']}: {e['state']}")
        summary = {"config": sweep, "config_hash": common.sha(sweep), "runs": rows, "excluded": excluded,
                   "fit": fit(rows)}
        model = fit_loss_model(rows) if len(rows) >= 6 else None
        if model:
            model["compute_optimal"] = []
            for c in sorted({r["C"] for r in rows}) + [1e13, 1e14, 1e15]:
                n, d = optimal_split(model, c)
                model["compute_optimal"].append({"C": c, "N": round(n), "D": round(d), "tokens_per_param": round(d / n, 1),
                                                 "measured": c in {r["C"] for r in rows}})
        summary["loss_model"] = model
        path = Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        common_write(path, json.dumps(summary, indent=1))
        print(json.dumps({"fit": summary["fit"], "loss_model": model}, indent=1))
        print(f"{len(rows)} runs; written to {path}")
        return
    if args.points:
        from train.common import Stopped
        try:
            train_points(args.points.split(","), args.seed, args.out, args.config)
        except Stopped as stop:
            print(f"{args.points}: {stop}; run again to resume")
            raise SystemExit(143)
        return
    try:
        failed = train_all(args.seed, args.jobs, args.out, args.config, args.budget)
    except StaleResults as stale:
        raise SystemExit(f"stale results: {stale}")
    except NoPoints as none:
        raise SystemExit(str(none))
    if failed:
        raise SystemExit(f"failed: {failed}")


def common_write(path, text):
    from train.records import atomic_write_text
    atomic_write_text(path, text)


if __name__ == "__main__":
    main()
