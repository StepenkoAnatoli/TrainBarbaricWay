"""Why does arm M fail held-out solve and check items? Classify each failure by its first error.

Reloads a finished run (core.pt + the arm's checkpoint), decodes dev splits exactly as scoring
does (train.evaluate.generate), re-derives the recorded scores as a load check, then walks every
answerable solve/check item's `work : ...` output against the item's own steps:

  correct        grounded (single-item grade; check items are paired in the recorded score)
  declined       wrote `missing NAME` although the item is answerable
  wrong_format   did not start `work :` (wrote a plan, a decline-shaped or empty answer)
  malformed      started `work :` but is not a parseable list of `NAME = calc ( ... ) = V ;` steps
  step_count     parseable, wrong number of steps
  step_name      a step has the wrong name. Sub-kind: a training-profession name (recalled), a
                 name printed in the prompt (wrong binding), or neither (invented)
  shape          right names, but a step's expression has the wrong operator skeleton. Sub-kind:
                 the skeleton of a training rule (recalled) or another
  operand        right skeleton, wrong numbers. Sub-kind of the first wrong number (operand_source):
                 a fact value printed in the prompt, a value of one of the item's own steps, the
                 right value with the other sign, or none of these (invented). A match of values is
                 consistent with a wrong binding; it does not prove where the number came from
  answer         every step right; the final answer is wrong
  other          right answer string but not grounded, or anything not above

Splits `train_fixed` and `train_random` (not recorded): the first --train-n answerable solve items of the training
pool whose names are the professions' own, and of those build() renamed with training-pool names (graded in the
original names, see recover_mapping). They measure fit on items the model was trained on.

Split `val_poolnames` (not a recorded split): validation renamed with training-pool names, see
pool_renamed. It separates "cannot bind new names at all" from "cannot bind the held-out names".

Skeleton: the expression with every number replaced by N, a unary minus counted as part of its number
(so a negative intermediate value does not make a training formula look new). "Same shape as a training
rule" means the expected skeleton equals one of the six training rules' skeletons, i.e. the item
needs only new names (and new values), not a new formula.

    python experiments/arm_m_capacity/diagnose.py --scale cpu_m1_wide --seed 0 \
        --splits dev_seen dev_renamed dev_unseen dev_transfer --out runs
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from model.net import Arm  # noqa: E402
from tasks import check1, gen  # noqa: E402
from tasks.gen import TEMPLATES, TRAIN_PROFS, _number_formula  # noqa: E402
from train.inspect import _load_core  # noqa: E402
from train.run import Data, generate, load_checkpoint, load_config, paired, route_weights, run_tag  # noqa: E402


UNARY_BEFORE = {None, "(", "+", "-", "*", "/", "<", ">", "==", "if", "else"}


def _number_runs(tokens):
    """(start, end, value) of each number: a run of digit tokens, with a minus sign in front of it
    when that minus is unary (first, or after an operator), as gen's digits() writes a negative value."""
    out, i = [], 0
    while i < len(tokens):
        neg = tokens[i] == "-" and (tokens[i - 1] if i else None) in UNARY_BEFORE \
            and i + 1 < len(tokens) and tokens[i + 1].isdigit()
        j = i + 1 if neg else i
        if j < len(tokens) and tokens[j].isdigit():
            k = j
            while k < len(tokens) and tokens[k].isdigit():
                k += 1
            value = int("".join(tokens[j:k]))
            out.append((i, k, -value if neg else value))
            i = k
        else:
            i += 1
    return out


def skeleton(tokens):
    """The expression with every number (sign included, see _number_runs) replaced by N."""
    out, last = [], 0
    for start, end, _ in _number_runs(tokens):
        out += tokens[last:start] + ["N"]
        last = end
    return tuple(out + list(tokens[last:]))


def numbers(tokens):
    """The numbers of an expression as integers, in order, with their signs."""
    return [v for _, _, v in _number_runs(tokens)]


TRAIN_T = [t for t in TEMPLATES if t.prof in TRAIN_PROFS]
TRAIN_NAMES = {n for t in TRAIN_T for n in [t.name, t.slot, *t.others]}
TRAIN_SKELETONS = {skeleton(["1" if (tok == "X" or tok.isalpha() and tok not in ("if", "else")) else tok
                             for tok in t.formula]) for t in TRAIN_T}


def expected_steps(item):
    env, out = dict(item["facts"]), []
    for step in item["steps"]:
        out.append((step["name"], _number_formula(step["formula"], env, ())))
        env[step["name"]] = step["value"]
    return out


def classify(out, item, grounded):
    if grounded:
        return "correct", None
    toks = check1._trim(out)
    head = toks[0] if toks else ""
    if head == "missing":
        return "declined", None
    if head != "work":
        return "wrong_format", head or "empty"
    parsed = check1._work_steps(toks)
    if parsed is None:
        return "malformed", None
    steps, tail = parsed
    want = expected_steps(item)
    if len(steps) != len(want):
        return "step_count", f"{len(steps)} for {len(want)}"
    prompt = set(item["prompt"])
    for (name, expr, _), (wname, wexpr) in zip(steps, want):
        if name != wname:
            sub = ("training_name" if name in TRAIN_NAMES and name not in prompt else
                   "prompt_name" if name in prompt else "invented")
            return "step_name", sub
        if skeleton(expr) != skeleton(wexpr):
            return "shape", "training_shape" if skeleton(expr) in TRAIN_SKELETONS else "other_shape"
        if expr != wexpr:
            bad = [(n, w) for n, w in zip(numbers(expr), numbers(wexpr)) if n != w]
            return "operand", operand_source(bad[0], item) if bad else "invented"
    return ("answer", None) if check1.grade(out, item)[2] != item["answer"] else ("other", None)


def operand_source(pair, item):
    """Where a wrong number (written, wanted) could have come from. A match is a coincidence of values,
    not proof of where the model took it: `fact_value` is the value of some fact printed in the prompt,
    `step_value` the value of one of the item's own steps (and of no fact), `sign` the wanted value with
    the other sign, `invented` none of these."""
    n, w = pair
    if n in set(item["facts"].values()):
        return "fact_value"
    if n in {s["value"] for s in item["steps"]}:
        return "step_value"
    if n == -w:
        return "sign"
    return "invented"


def pool_renamed(items):
    """Validation items with every name replaced by training-pool names (gen.NAME_POOL), the way
    build() renames half of the training items. Twins of a check pair share one mapping. These are
    new instances, training rule shapes, and names the model met in training in random roles.
    Returns the renamed items and, per item, the mapping used (original name -> pool name)."""
    out, maps, used = [], {}, []
    for item in items:
        key = item["pair"] or item["id"]
        if key not in maps:
            names = gen.item_names(item)
            maps[key] = dict(zip(names, random.Random(f"probe/{key}").sample(gen.NAME_POOL, len(names))))
        new = gen.rename_item(item, maps[key])
        new["id"], new["pair"] = item["id"], item["pair"]
        out.append(new)
        used.append(maps[key])
    return out, used


def back_translate(output, mapping):
    """An output on a pool-renamed item, in the original item's names, so that the repo's own grader
    (which looks rules up by name) can grade it against the original item. The mapping is one-to-one
    and pool names share nothing with profession names or grammar, so this is exact. A profession
    name that the renamed prompt did not contain becomes OTHER_NAME, which matches nothing: it cannot
    turn a wrong name into a right one."""
    inverse = {v: k for k, v in mapping.items()}
    return [OTHER_NAME if tok in mapping else inverse.get(tok, tok) for tok in output]


OTHER_NAME = "<name-not-in-prompt>"


def recover_mapping(item):
    """For a training item build() renamed, the mapping original name -> pool name, rebuilt from the item:
    `instance` keeps the original chain, and each step's formula lines up token for token with the original
    rule's (gen.instantiate). Raises if they do not line up, rather than guess."""
    from tasks.gen import instantiate
    mapping = {}
    original = instantiate(list(item["instance"][0]))
    if len(original) != len(item["steps"]):
        raise ValueError(f"{item['id']}: {len(original)} original steps, {len(item['steps'])} renamed")
    for (name, formula), step in zip(original, item["steps"]):
        pairs = [(name, step["name"])] + list(zip(formula, step["formula"]))
        if len(formula) != len(step["formula"]):
            raise ValueError(f"{item['id']}: formulas do not line up")
        for a, b in pairs:
            if a != b:
                if mapping.setdefault(a, b) != b:
                    raise ValueError(f"{item['id']}: {a} maps to two names")
    for a, v in item["instance"][1]:  # the original inputs, by value: each must be in the renamed facts under its mapped name
        if item["facts"].get(mapping.get(a, a)) != v and item.get("dropped") != mapping.get(a, a):
            raise ValueError(f"{item['id']}: input {a} not recovered")
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--splits", nargs="+", default=["dev_seen", "dev_renamed", "dev_unseen", "dev_transfer"])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--train-n", type=int, default=500, help="items for the train_fixed / train_random splits")
    args = ap.parse_args()

    cfg = load_config(args.scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = Data(cfg)
    seed_dir = Path(args.out) / args.scale / f"seed{args.seed}"
    core = _load_core(data, cfg, args.seed, seed_dir)
    arm = Arm("M", len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"],
              core_shape=(cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]),
              bind=cfg.get("bind_head", False))
    arm.load_state_dict(load_checkpoint(seed_dir / run_tag("M", 1.0, "tokens") / "ckpt")["model"])
    arm.eval()
    recorded = json.loads((seed_dir / "M" / "result.json").read_text())["final"]

    report = {"scale": args.scale, "seed": args.seed, "splits": {}}
    for split in args.splits:
        used = None
        if split in ("train_fixed", "train_random"):  # training items of each kind: fit, not generalization
            want = split == "train_random"
            shown = [i for i in data.splits["train"] if bool(i.get("random_names")) == want
                     and i["answerable"] and i["task"] == "solve"][:args.train_n]
            items = shown
            if want:  # grade in the original names, as for val_poolnames
                used = [recover_mapping(i) for i in shown]
                items = [gen.rename_item(i, {b: a for a, b in m.items()}) for i, m in zip(shown, used)]
        else:
            items = data.splits["val" if split == "val_poolnames" else split]
            shown, used = pool_renamed(items) if split == "val_poolnames" else (items, None)
        weights = route_weights(arm, core, data, shown, cfg["eval_batch"])
        with torch.no_grad():
            outputs, _ = generate(arm, core, data, shown, weights, cfg)
        if used is not None:  # graded and classified in the original names, against the original items
            outputs = [back_translate(o, m) for o, m in zip(outputs, used)]
        single = [check1.grade(o, i) for i, o in zip(items, outputs)]
        pairs = paired(items, single)
        score = round(100 * sum(g[4] for g in pairs) / len(items), 2)
        if split in recorded and score != recorded[split]["score"]:
            raise SystemExit(f"{split}: reproduced {score} != recorded {recorded[split]['score']}")
        rows = {}
        for item, out, g in zip(items, outputs, single):
            if not item["answerable"] or item["task"] not in ("solve", "check"):
                continue
            want_shape = tuple(skeleton(w) for _, w in expected_steps(item))
            needs = "known_shapes" if all(s in TRAIN_SKELETONS for s in want_shape) else "new_shape"
            kind, sub = classify(out, item, g[4])
            key = f"{item['task']}|{needs}"
            r = rows.setdefault(key, {"n": 0, "kinds": Counter(), "subs": Counter(), "examples": {}})
            r["n"] += 1
            r["kinds"][kind] += 1
            if sub:
                r["subs"][f"{kind}:{sub}"] += 1
            ex = r["examples"].setdefault(kind, [])
            if kind != "correct" and len(ex) < args.examples:
                ex.append({"prompt": " ".join(item["prompt"]), "wrote": " ".join(out),
                           "want": " ".join(gen.target_for(item, "worked")[0])})
        report["splits"][split] = {"score_reproduced": score, "rows": {
            k: {"n": v["n"], "kinds": dict(v["kinds"].most_common()), "subs": dict(v["subs"].most_common()),
                "examples": v["examples"]} for k, v in sorted(rows.items())}}
        print(split, score, {k: (v["n"], dict(v["kinds"].most_common())) for k, v in sorted(rows.items())}, flush=True)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
