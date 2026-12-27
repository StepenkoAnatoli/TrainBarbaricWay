"""Does a third rule line in the prompt break reading? A paired diagnostic for the sweep report.

For depth 1 and depth 2, one set of answerable solve and plan problems is built once. Each problem is
scored twice: as generated ("plain") and with all three rules of its profession printed ("three").
Only the printed rule lines differ; the instance, task, chain, facts, answer and rule form are the
same. Two unpaired sets are scored per task too: "deep" (three-rule chains, numbers to 99) and "big"
(seen chains, numbers to 999).

Every set excludes all training, validation and development-exam instances of the run's own data.
No generator file is changed and the sealed final exams are never built.

    python -I experiments/diagnostics/rule_lines.py smoke M C E                  # runs/smoke/seed0
    python -I experiments/diagnostics/rule_lines.py sweep sweepM-c2.16e12-n160k 1  # a sweep checkpoint
"""
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.net import Core  # noqa: E402
from tasks import check1, gen  # noqa: E402
from train import common, evaluate as ev  # noqa: E402

N = 300
TASKS = ("solve", "plan")


def rule_lines(item):
    return item["prompt"][:item["prompt"].index("facts")].count(".")


def all_rules(item, rng):
    """The same problem with every rule of its profession printed, in the item's form, in random order."""
    cut = item["prompt"].index("facts")
    lines = [gen.render_rule(n, f, item["form"]) for n, f in gen.instantiate(item["chain"])]
    for t in gen.by_prof(item["prof"]):
        if t.name not in item["chain"]:
            lines.append(gen.render_rule(t.name, [t.slot if x == "X" else x for x in t.formula], item["form"]))
    rng.shuffle(lines)
    prompt = ["rules", ":"]
    for line in lines:
        prompt += line + ["."]
    return dict(item, prompt=prompt + item["prompt"][cut:])


def fresh(label, chains, hi, taken):
    """N answerable solve/plan items on these chains, none sharing an instance with `taken` or each other."""
    items, attempt = [], 0
    while len(items) < N:
        rng = random.Random(f"rule-lines/{label}/{attempt}")
        attempt += 1
        if attempt > N * 200:
            raise RuntimeError(f"cannot build {N} fresh items for {label}")
        item = gen.make_item(rng.choice(chains), rng.choice(TASKS), rng, hi=hi)
        key = gen.canonical(item)
        if key in taken:
            continue
        taken.add(key)
        item.update(id=f"{label}-{len(items)}", split=label, pair=None)
        items.append(item)
    return items


def build_sets(data):
    taken = {gen.canonical(i) for split in data.splits.values() for i in split}
    seen = gen.split_specs()["seen"]["chains"]
    sets = {}
    for depth in (1, 2):
        base = fresh(f"depth{depth}", [c for c in seen if len(c) == depth], 99, taken)
        sets[f"plain{depth}"] = base
        sets[f"three{depth}"] = [all_rules(i, random.Random(f"rule-lines/widen/{i['id']}")) for i in base]
    sets["deep"] = fresh("deep", gen.train_triples(), 99, taken)
    sets["big"] = fresh("big", seen, 999, taken)
    return sets


def check_pairing(sets):
    """The plain and three sets differ in their printed rules and nothing else."""
    for depth in (1, 2):
        for a, b in zip(sets[f"plain{depth}"], sets[f"three{depth}"]):
            assert {k: v for k, v in a.items() if k != "prompt"} == {k: v for k, v in b.items() if k != "prompt"}
            assert a["prompt"][a["prompt"].index("facts"):] == b["prompt"][b["prompt"].index("facts"):]
            assert gen.canonical(a) == gen.canonical(b) and rule_lines(b) == 3 and rule_lines(a) <= 2


def load(seed_dir, cfg, data, name, seed):
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    core.load_state_dict(torch.load(Path(seed_dir) / "core.pt", weights_only=False)["model"])
    arm = common.new_arm(name, seed, data, cfg)
    arm.load_state_dict(torch.load(Path(seed_dir) / name / "ckpt" / "latest.pt", weights_only=False)["model"])
    return core.eval(), arm.eval()


def grounded(arm, core, data, items, cfg):
    weights = ev.route_weights(arm, core, data, items, cfg["eval_batch"])
    outs, _ = ev.generate(arm, core, data, items, weights, cfg)
    return [check1.grade(o, i)[4] for o, i in zip(outs, items)]


def report(label, arm, core, data, cfg, sets):
    got = {k: grounded(arm, core, data, v, cfg) for k, v in sets.items()}
    row = {"run": label}
    for k, items in sets.items():
        row[k] = {t: f"{sum(g for g, i in zip(got[k], items) if i['task'] == t)}/{sum(i['task'] == t for i in items)}"
                  for t in TASKS}
    for depth in (1, 2):
        for t in TASKS:
            cells = collections.Counter()
            for i, p, w in zip(sets[f"plain{depth}"], got[f"plain{depth}"], got[f"three{depth}"]):
                if i["task"] == t:
                    cells[("plain right" if p else "plain wrong") + ", " + ("three right" if w else "three wrong")] += 1
            row[f"paired{depth} {t}"] = dict(sorted(cells.items()))
    print(json.dumps(row), flush=True)


def main():
    torch.set_num_threads(1)
    kind = sys.argv[1]
    if kind == "smoke":
        cfg = common.load_config("smoke")
        data = common.Data(cfg)
        sets = build_sets(data)
        check_pairing(sets)
        for name in sys.argv[2:]:
            core, arm = load(ROOT / "runs" / "smoke" / "seed0", cfg, data, name, 0)
            report(f"smoke {name} seed0", arm, core, data, cfg, sets)
    elif kind == "sweep":
        from train import sweep
        point, seed = sys.argv[2], int(sys.argv[3])
        cfg = {p[0]: p[3] for p in sweep.points(sweep.load_sweep())}[point]
        data = common.Data(cfg)
        sets = build_sets(data)
        check_pairing(sets)
        core, arm = load(ROOT / "runs" / "sweep_m" / point / f"seed{seed}", cfg, data, "M", seed)
        report(f"sweep M {point} seed{seed}", arm, core, data, cfg, sets)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
