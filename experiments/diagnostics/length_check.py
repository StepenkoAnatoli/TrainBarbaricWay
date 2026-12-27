"""Grounded score on exam items, split by whether the item is longer than every training item.

Diagnostic for experiments/sweep_m/REPORT.md. Needs the trained runs in runs/.
Usage: python -I experiments/diagnostics/length_check.py smoke|sweep
"""
import json, sys, torch
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from train import common, sweep, evaluate as ev
from tasks import gen, check1
from model.net import Core
torch.set_num_threads(1)

def load(run_dir, cfg, data, name, seed):
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    core.load_state_dict(torch.load(f"{run_dir}/core.pt", weights_only=False)["model"]); core.eval()
    arm = common.new_arm(name, seed, data, cfg)
    arm.load_state_dict(torch.load(f"{run_dir}/{name}/ckpt/latest.pt", weights_only=False)["model"]); arm.eval()
    return core, arm

def length(item, style):
    return len(item["prompt"]) + len(gen.target_for(item, style)[0])

def check(label, run_dir, cfg, data, name, seed, exams):
    core, arm = load(run_dir, cfg, data, name, seed)
    style = arm.style if hasattr(arm, "style") else "worked"
    longest = max(length(i, style) for i in data.splits["train"])
    out = {"run": label, "train_longest": longest}
    for e in exams:
        items = data.splits[e]
        w = ev.route_weights(arm, core, data, items, cfg["eval_batch"])
        outs, _ = ev.generate(arm, core, data, items, w, cfg)
        grades = ev.paired(items, [check1.grade(o, i) for o, i in zip(outs, items)])
        buckets = {"within": [0, 0], "beyond": [0, 0]}
        for i, g in zip(items, grades):
            b = buckets["beyond" if length(i, style) > longest else "within"]
            b[0] += g[4]; b[1] += 1
        out[e] = {k: f"{v[0]}/{v[1]}" for k, v in buckets.items()}
    print(json.dumps(out), flush=True)

def main():
    which = sys.argv[1]
    if which == "sweep":
        table = {p[0]: p[3] for p in sweep.points(sweep.load_sweep())}
        cfg = table["sweepM-c2.16e12-n160k"]; data = common.Data(cfg)
        for n in ("160k", "80k"):
            name = f"sweepM-c2.16e12-n{n}"
            check(f"sweep M {n} seed1", str(ROOT) + f"/runs/sweep_m/{name}/seed1", table[name], data, "M", 1,
                  ["dev_harder", "dev_seen", "dev_combo"])
    else:
        cfg = common.load_config("smoke"); data = common.Data(cfg)
        for arm in ("M", "C"):
            check(f"smoke {arm} seed0", str(ROOT) + "/runs/smoke/seed0", cfg, data, arm, 0,
                  ["dev_harder", "dev_seen", "dev_combo"])

if __name__ == "__main__":
    main()
