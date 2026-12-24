"""Does a third rule line in the prompt break reading? Solve and plan items at depth 1 and 2, printed
normally or with all three rules of the profession; plus the deep (three rules, numbers to 99) and big
(numbers to 999) sets. Written by the independent second-opinion review. Needs runs/smoke.
Usage: python -I experiments/diagnostics/rule_lines.py C E
"""
import sys, collections, random, json
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments" / "diagnostics"))
import torch; torch.set_num_threads(1)
from train import common, evaluate as ev
from tasks import gen, check1
from length_check import load
orig = gen.split_specs
def specs():
    s = orig(); s["deep"] = {"chains": gen.train_triples(), "hi": 99}; s["big"] = {"chains": s["seen"]["chains"], "hi": 999}; return s
gen.split_specs = specs
cfg = common.load_config("smoke"); data = common.Data(cfg)
train = data.splits["train"]
taken = {gen.canonical(i) for i in train}
PMAX = max(len(i["prompt"]) for i in train)
def nrules(i): return i["prompt"][:i["prompt"].index("facts")].count("is")
def all_rules(item, rng):
    """Same item, but the prompt prints all three rules of its profession (extras in standard form)."""
    p = item["prompt"]; cut = p.index("facts")
    lines = [gen.render_rule(n, f, item["form"]) for n, f in gen.instantiate(item["chain"])]
    for t in gen.by_prof(item["prof"]):
        if t.name not in item["chain"]:
            lines.append(gen.render_rule(t.name, [t.slot if x == "X" else x for x in t.formula], item["form"]))
    rng.shuffle(lines)
    new = ["rules", ":"]
    for l in lines: new += l + ["."]
    out = dict(item); out["prompt"] = new + p[cut:]; return out
def wide(n, depth):
    chains = [c for c in orig()["seen"]["chains"] if len(c) == depth]
    items, seen, a = [], set(taken), 0
    while len(items) < n:
        rng = random.Random(f"w{depth}/{a}"); a += 1
        task = rng.choice(["solve", "plan"])
        it = gen.make_item(rng.choice(chains), task, rng, hi=99)
        key = gen.canonical(it)
        if key in seen: continue
        seen.add(key); items.append(all_rules(it, rng))
    return items
def plain(n, depth):
    chains = [c for c in orig()["seen"]["chains"] if len(c) == depth]
    items, seen, a = [], set(taken), 0
    while len(items) < n:
        rng = random.Random(f"p{depth}/{a}"); a += 1
        it = gen.make_item(rng.choice(chains), rng.choice(["solve", "plan"]), rng, hi=99)
        key = gen.canonical(it)
        if key in seen: continue
        seen.add(key); items.append(it)
    return items
def only(items): return [i for i in items if i["answerable"] and i["task"] in ("solve", "plan")]
sets = {"plain1 (depth1, <=2 rule lines)": plain(100, 1), "plain2 (depth2, 2 lines)": plain(100, 2),
        "wide1 (depth1, 3 lines)": wide(100, 1), "wide2 (depth2, 3 lines)": wide(100, 2),
        "deep (depth3, hi99)": only(gen.build("deep", 200, 7, exclude=taken)),
        "big (seen chains, hi999)": only(gen.build("big", 200, 7, exclude=taken))}
print("train max prompt len", PMAX, "train prompt len pctiles", sorted(len(i["prompt"]) for i in train)[::600])
for k, v in sets.items():
    print(k, "n", len(v), "rule lines", dict(collections.Counter(nrules(i) for i in v)), "prompt>trainmax", sum(len(i["prompt"]) > PMAX for i in v))
for name in sys.argv[1:]:
    core, arm = load(str(ROOT) + "/runs/smoke/seed0", cfg, data, name, 0)
    for k, items in sets.items():
        w = ev.route_weights(arm, core, data, items, cfg["eval_batch"])
        outs, _ = ev.generate(arm, core, data, items, w, cfg)
        by = collections.defaultdict(lambda: [0, 0])
        for i, o in zip(items, outs):
            g = check1.grade(o, i)
            for key in (i["task"], i["task"] + ("/prompt>trainmax" if len(i["prompt"]) > PMAX else "/prompt<=trainmax")):
                by[key][0] += g[4]; by[key][1] += 1
            if i["task"] == "plan" and "deep" in k:
                by["plan: names written=%s" % (o.count("then") + 1)][1] += 1
            if i["task"] == "solve" and "deep" in k:
                n = sum(1 for a, b in zip(o, o[1:]) if b == "=" and a not in (")",) ) 
                by["solve: statements written=%s" % n][1] += 1
        print(json.dumps({"arm": name, "set": k, **{a: f"{b[0]}/{b[1]}" for a, b in sorted(by.items())}}), flush=True)
