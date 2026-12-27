"""Separate the two things the harder exam changes: three-rule chains (depth) and numbers up to 999 (size).

Superseded by rule_lines.py, which builds its own deep and big sets (300 items) and scores them per task, for sweep M too.
Kept because it was the first, aggregate version. Diagnostic for experiments/sweep_m/REPORT.md. Needs runs/smoke. Builds two extra 100-item sets in memory
(no generator file changes) and excludes every training instance.
Usage: python -I experiments/diagnostics/depth_vs_size.py M C E
"""
import json, sys, torch
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train import common, evaluate as ev
from tasks import gen, check1, floors
sys.path.insert(0, str(ROOT / "experiments" / "diagnostics"))
from length_check import load
torch.set_num_threads(1)

orig = gen.split_specs
def specs():
    s = orig()
    s["deep"] = {"chains": gen.train_triples(), "hi": 99}      # harder's chains, training-size numbers
    s["big"] = {"chains": s["seen"]["chains"], "hi": 999}       # seen chains, harder's numbers
    return s
gen.split_specs = specs

cfg = common.load_config("smoke"); data = common.Data(cfg)
taken = {gen.canonical(i) for i in data.splits["train"]}
sets = {"seen": data.splits["dev_seen"], "harder": data.splits["dev_harder"],
        "deep": gen.build("deep", 100, 7, exclude=taken), "big": gen.build("big", 100, 7, exclude=taken)}
print(json.dumps({k: f"floor {floors.guessing_floor(v)['grounded']}" for k, v in sets.items()}), flush=True)
for name in sys.argv[1:]:
    core, arm = load(str(ROOT) + "/runs/smoke/seed0", cfg, data, name, 0)
    row = {"arm": name}
    for k, items in sets.items():
        w = ev.route_weights(arm, core, data, items, cfg["eval_batch"])
        outs, _ = ev.generate(arm, core, data, items, w, cfg)
        grades = ev.paired(items, [check1.grade(o, i) for o, i in zip(outs, items)])
        row[k] = sum(g[4] for g in grades)
    print(json.dumps(row), flush=True)
