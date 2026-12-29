"""Zero-training probes of a finished arm-M run: does it bind values to names, follow the printed rule,
and how much would correct operands alone recover? Reads checkpoints only; trains nothing.

Items: the answerable solve items of validation, once with the professions' own names (`val`) and once
renamed with training-pool names (`val_poolnames`, as in diagnose.py). Conditions, each decoded greedily
with the calc tool in the loop exactly as scoring does (train.evaluate.generate), except the oracles:

  base          the items as they are
  shuffle       the fact lines in another order (answers unchanged): does retrieval depend on position?
  swap          the values of two of the item's inputs swapped, answers recomputed: does the operand
                written follow the name (new value) or the place / the memorized instance (old value)?
  flip          `words`-form items only: one printed `plus` <-> `minus` in one rule, answers recomputed:
                does the written operator follow the print (new) or the training formula (old)?
  oracle_nums   every number the model starts inside `calc ( ... )` is replaced by the right value for
                that step and place; the model still chooses names, operators, steps and the answer.
                An upper-bound estimate of what binding alone recovers, not the model's accuracy
  oracle_expr   the whole right expression is written after each `calc (`; the model still chooses the
                step names, the number of steps and the answer

Plus teacher forcing: the right answer given as the prefix, the share of next-token predictions that are
right, by role (an operand taken from a fact, one taken from an earlier step, a literal in the rule, an
operator, a step name, the final answer). A number counts as right only if all its tokens are.

A strict checker grades every condition the same way: the right number of steps, every step's name and
expression exactly as the item's own (renamed or recomputed) steps give them, and the right answer.
It agrees with the repository's grounded grade on unmodified items (checked at start, see `agreement`).

    python experiments/arm_m_rn/probes.py --scale cpu_m1_rn --seed 0 --out runs > probes.json
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "arm_m_capacity"))

import torch  # noqa: E402

import diagnose as dg  # noqa: E402
from model.net import Arm  # noqa: E402
from tasks import check1, gen  # noqa: E402
from tasks.expr import ExprError, digits, evaluate  # noqa: E402
from train.evaluate import calc_reply, log_probs, pad  # noqa: E402
from train.inspect import _load_core  # noqa: E402
from train.run import Data, load_checkpoint, load_config, route_weights, run_tag  # noqa: E402

OPS = {"+": "plus", "-": "minus"}


# ---------- grading ----------

def parse(out):
    toks = check1._trim(out)
    if toks is None:
        return None
    parsed = check1._work_steps(toks)
    if parsed is None:
        return None
    steps, tail = parsed
    return [(name, list(expr)) for name, expr, _ in steps], tail


def answer_text(tail):
    return "".join(tail)


def strict_correct(out, item):
    p = parse(out)
    if p is None:
        return False
    steps, tail = p
    want = dg.expected_steps(item)
    return (len(steps) == len(want) and all(n == wn and e == we for (n, e), (wn, we) in zip(steps, want))
            and answer_text(tail) == item["answer"].replace(" ", ""))


# ---------- item edits ----------

def fact_lines(prompt):
    """(start, end) of each fact line `name d d .` in the prompt, and the span of the facts block."""
    a = prompt.index("facts") + 2
    b = prompt.index("ask")
    lines, start = [], a
    for i in range(a, b):
        if prompt[i] == ".":
            lines.append((start, i + 1))
            start = i + 1
    return a, b, lines


def recompute(item):
    """The item's step values and answer from its facts and step formulas, or None on a tool error."""
    env, steps = dict(item["facts"]), []
    for st in item["steps"]:
        try:
            v = evaluate(gen._number_formula(st["formula"], env, ()), {})
        except ExprError:
            return None
        env[st["name"]] = v
        steps.append(dict(st, value=v))
    out = dict(item, steps=steps)
    out["answer"] = str(steps[-1]["value"])
    return out


def shuffled(item, rng):
    p = list(item["prompt"])
    a, b, lines = fact_lines(p)
    chunks = [p[s:e] for s, e in lines]
    order = list(range(len(chunks)))
    while len(chunks) > 1 and order == list(range(len(chunks))):
        rng.shuffle(order)
    new = dict(item, prompt=p[:a] + [t for k in order for t in chunks[k]] + p[b:])
    return new


def swapped(item, rng):
    """Two inputs with different values swap values. Returns (item, (name_a, name_b)) or None."""
    names = sorted(n for n in item["inputs"] if n in item["facts"])
    pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:] if item["facts"][x] != item["facts"][y]]
    if not pairs:
        return None
    x, y = rng.choice(pairs)
    facts = dict(item["facts"])
    facts[x], facts[y] = facts[y], facts[x]
    p = list(item["prompt"])
    a, b, lines = fact_lines(p)
    new_prompt = p[:a]
    for s, e in lines:
        line = p[s:e]
        if line[0] in (x, y):
            line = [line[0]] + digits(facts[line[0]]) + ["."]
        new_prompt += line
    new_prompt += p[b:]
    new = recompute(dict(item, facts=facts, prompt=new_prompt,
                         inputs={k: facts[k] for k in item["inputs"]}))
    return None if new is None else (new, (x, y))


def flipped(item, rng):
    """In a `words`-form item, one binary + or - of one rule flipped, in the print and in the steps.
    Returns (item, step index, old skeleton, new skeleton) or None."""
    if item["form"] != "words":
        return None
    options = [(k, j) for k, st in enumerate(item["steps"]) for j, tok in enumerate(st["formula"]) if tok in OPS]
    if not options:
        return None
    k, j = rng.choice(options)
    st = item["steps"][k]
    old = st["formula"]
    new_f = list(old)
    new_f[j] = "-" if old[j] == "+" else "+"
    line = gen.render_rule(st["name"], old, "words")
    p = list(item["prompt"])
    at = [i for i in range(len(p) - len(line) + 1) if p[i:i + len(line)] == line]
    if len(at) != 1:
        return None
    pos = at[0] + 2 + j
    assert p[pos] == OPS[old[j]]
    p[pos] = OPS[new_f[j]]
    steps = [dict(s) for s in item["steps"]]
    steps[k]["formula"] = new_f
    new = recompute(dict(item, prompt=p, steps=steps))
    if new is None:
        return None
    old_sk = dg.skeleton(gen._number_formula(old, {n: 1 for n in old if n.isalpha()}, ("if", "else")))
    new_sk = dg.skeleton(gen._number_formula(new_f, {n: 1 for n in new_f if n.isalpha()}, ("if", "else")))
    return new, k, old_sk, new_sk


# ---------- decoding with oracles ----------

def oracle_generate(arm, core, data, items, weights, cfg, mode):
    """train.evaluate.generate, with numbers (mode "nums") or whole expressions (mode "expr") inside
    `calc ( ... )` replaced by the item's right ones for that step. Mode "none" forces nothing and gives
    generate's outputs exactly (checked at start of main)."""
    outputs = [None] * len(items)
    eos = data.stoi[gen.EOS]
    digit_ids = torch.tensor([data.stoi[d] for d in "0123456789"])
    for start in range(0, len(items), cfg["eval_batch"]):
        chunk = list(range(start, min(start + cfg["eval_batch"], len(items))))
        seqs = [data.ids(items[i]["prompt"]) for i in chunk]
        plens = [len(s) for s in seqs]
        gold = [[w for _, w in dg.expected_steps(items[i])] for i in chunk]
        gnums = [[dg.numbers(w) for w in g] for g in gold]
        forced = [[] for _ in chunk]
        st = [{"inside": False, "depth": 0, "expr": [], "k": 0, "j": 0, "opened": 0, "nodigit": False}
              for _ in chunk]
        live = [len(s) < cfg["max_len"] for s in seqs]
        for _ in range(cfg["max_new"]):
            if not any(live):
                break
            active = [k for k in range(len(chunk)) if live[k]]
            x = pad([seqs[k] for k in active])
            logits = log_probs(arm, core, x, weights[[chunk[k] for k in active]])
            for row, k in enumerate(active):
                s = st[k]
                if forced[k]:
                    token = forced[k].pop(0)
                else:
                    lg = logits[row, len(seqs[k]) - 1].clone()
                    if s["nodigit"]:
                        lg[digit_ids] = float("-inf")
                    s["nodigit"] = False
                    token = int(lg.argmax())
                    word = data.itos[token]
                    if s["inside"] and mode == "nums" and s["k"] < len(gold[k]):
                        prev = s["expr"][-1] if s["expr"] else "("
                        starts = word.isdigit() or (word == "-" and prev in dg.UNARY_BEFORE)
                        if starts and s["j"] < len(gnums[k][s["k"]]):
                            toks = data.ids(digits(gnums[k][s["k"]][s["j"]]))
                            token, forced[k] = toks[0], toks[1:]
                            s["j"] += 1
                            s["nodigit"] = True  # the next free choice may not extend the number
                seqs[k].append(token)
                word = data.itos[token]
                # Which step's expression is being written: each `calc (` starts the next one, even if
                # an earlier one was never closed (the tool, like calc_reply, pairs from the right).
                if word == "(" and len(seqs[k]) >= 2 and data.itos[seqs[k][-2]] == "calc":
                    s.update(inside=True, depth=1, expr=[], j=0, k=s["opened"], opened=s["opened"] + 1)
                    if mode == "expr" and s["k"] < len(gold[k]) and not forced[k]:
                        forced[k] = data.ids(gold[k][s["k"]] + [")"])
                elif s["inside"]:
                    s["depth"] += {"(": 1, ")": -1}.get(word, 0)
                    if s["depth"] == 0:
                        s["inside"] = False
                    else:
                        s["expr"].append(word)
                # Tool replies exactly as train.evaluate.generate gives them.
                if token == eos or len(seqs[k]) >= cfg["max_len"]:
                    live[k] = False
                elif word == ")" and not forced[k]:
                    made = [data.itos[t] for t in seqs[k][plens[k]:]]
                    reply = calc_reply(made, items[chunk[k]]["facts"])
                    if reply:
                        forced[k] = data.ids(reply)
                        s.update(inside=False, nodigit=False)
                elif word == "end" and not forced[k]:
                    made = [data.itos[t] for t in seqs[k][plens[k]:]]
                    if made[:2] == ["run", ":"] and made[-2:] == ["show", "end"] and made.count("end") == 1:
                        forced[k] = data.ids(gen.interpreter_reply(made[2:], items[chunk[k]]["facts"]))
        for k, index in enumerate(chunk):
            outputs[index] = [data.itos[t] for t in seqs[k][plens[k]:]]
    return outputs


def plain_generate(arm, core, data, items, cfg):
    from train.evaluate import generate
    weights = route_weights(arm, core, data, items, cfg["eval_batch"])
    return generate(arm, core, data, items, weights, cfg)[0]


# ---------- teacher forcing ----------

def roles(item):
    """Per target token of the worked answer, its role, or None (a tool reply or other structure).
    Numbers are grouped: returns a list of (role, [positions])."""
    target, mask = gen.target_for(item, "worked")
    groups, i, k = [], 0, 0
    step_names = {st["name"] for st in item["steps"]}
    while i < len(target):
        tok = target[i]
        if tok == "calc" and target[i + 1] == "(":
            depth, j = 1, i + 2
            while depth:
                depth += {"(": 1, ")": -1}.get(target[j], 0)
                j += 1
            expr = target[i + 2:j - 1]
            sym = item["steps"][k]["formula"]
            sym_ops = [t for t in _symbolic_operands(sym)]
            runs = dg._number_runs(expr)
            assert len(runs) == len(sym_ops), (item["id"], expr, sym)
            covered = set()
            for (a, b, _), src in zip(runs, sym_ops):
                role = ("from_step" if src in step_names else "from_fact" if src.isalpha() else "literal")
                groups.append((role, [i + 2 + p for p in range(a, b)]))
                covered |= set(range(a, b))
            for p, t in enumerate(expr):
                if p not in covered:
                    groups.append(("operator", [i + 2 + p]))
            k += 1
            i = j
            continue
        if tok in step_names and target[i + 1] == "=" and mask[i]:
            groups.append(("step_name", [i]))
        if tok == "answer":
            j = i + 1
            while target[j] != gen.EOS:
                j += 1
            groups.append(("answer", list(range(i + 1, j))))
            i = j
            continue
        i += 1
    return target, groups


def _symbolic_operands(formula):
    """The operands of a symbolic formula in order: names, and runs of digits (literals)."""
    out, run = [], []
    for tok in formula + [""]:
        if tok.isdigit():
            run.append(tok)
            continue
        if run:
            out.append("".join(run))
            run = []
        if tok.isalpha() and tok not in ("if", "else"):
            out.append(tok)
    return out


@torch.no_grad()
def teacher_forced(arm, core, data, items, cfg):
    counts = Counter()
    weights = route_weights(arm, core, data, items, cfg["eval_batch"])
    for start in range(0, len(items), cfg["eval_batch"]):
        chunk = items[start:start + cfg["eval_batch"]]
        rows, metas = [], []
        for item in chunk:
            target, groups = roles(item)
            p = data.ids(item["prompt"])
            rows.append(p + data.ids(target))
            metas.append((len(p), groups))
        x = pad(rows)
        if getattr(arm, "binds", False):
            logits, h = arm.mods[0](core.features(x), x, hidden=True)
            copied = _bind_copies(arm, h, chunk, x.shape[1])
        else:
            logits = log_probs(arm, core, x, weights[start:start + len(chunk)])
        pred = logits.argmax(-1)
        for r, (plen, groups) in enumerate(metas):
            operand = 0
            for role, positions in groups:
                ok = all(int(pred[r, plen + q - 1]) == rows[r][plen + q] for q in positions)
                if role in ("from_fact", "from_step", "literal") and getattr(arm, "binds", False):
                    # A bind arm's operand is right if the head's copy is the right number, or, where the
                    # head chooses none, if the module writes it right.
                    at, value = copied[r][operand]
                    assert at == plen + positions[0] - 1, (chunk[r]["id"], at, positions)
                    if value is not None:
                        ok = value == [data.itos[rows[r][plen + q]] for q in positions]
                    operand += 1
                counts[f"{role}:n"] += 1
                counts[f"{role}:ok"] += ok
    return {role: round(100 * counts[f"{role}:ok"] / counts[f"{role}:n"], 1)
            for role in sorted({k.split(":")[0] for k in counts})} | {"n_" + role: counts[f"{role}:n"]
            for role in sorted({k.split(":")[0] for k in counts})}


def _bind_copies(arm, h, chunk, width):
    """Per item of the chunk, per operand in order: (query position, the value the bind head would copy
    given the right prefix, or None for none)."""
    from train.common import bind_targets, fact_slots, step_slots
    out = []
    for r, item in enumerate(chunk):
        target, _ = gen.target_for(item, "worked")
        tokens, plen = item["prompt"] + target, len(item["prompt"])
        queries, _, slots = bind_targets(item, tokens, plen)
        values = dict(fact_slots(tokens[:plen]) + step_slots(tokens, plen))
        mask = torch.zeros(len(chunk), width, dtype=torch.bool)
        mask[r, slots] = True
        rows_ = torch.full((len(queries),), r, dtype=torch.long)
        picks = arm.mods[0].bind(h, rows_, torch.tensor(queries, dtype=torch.long), mask).argmax(-1).tolist() \
            if queries else []
        out.append([(q, values.get(p) if p < width else None) for q, p in zip(queries, picks)])
    return out


# ---------- measures ----------

def swap_binding(out, item, names):
    """For the first step whose formula uses a swapped input: did the written number follow the name?"""
    p = parse(out)
    want = dg.expected_steps(item)
    for k, st in enumerate(item["steps"]):
        ops = _symbolic_operands(st["formula"])
        hits = [j for j, o in enumerate(ops) if o in names]
        if not hits:
            continue
        if p is None or len(p[0]) <= k or p[0][k][0] != want[k][0]:
            return "not_aligned"
        written = dg.numbers(p[0][k][1])
        if len(written) != len(ops):
            return "not_aligned"
        j = hits[0]
        new = item["facts"][ops[j]]
        old = item["facts"][names[1] if ops[j] == names[0] else names[0]]
        return "by_name" if written[j] == new else "old_value" if written[j] == old else "other"
    return "unused"


def flip_follow(out, k, old_sk, new_sk, item):
    p = parse(out)
    if p is None or len(p[0]) <= k or p[0][k][0] != item["steps"][k]["name"]:
        return "not_aligned"
    sk = dg.skeleton(p[0][k][1])
    return "printed" if sk == new_sk else "training" if sk == old_sk else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--limit", type=int, default=None, help="first N items only (for a quick check)")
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

    base_items = [i for i in data.splits["val"] if i["answerable"] and i["task"] == "solve"][:args.limit]
    sets = {"val": base_items, "val_poolnames": dg.pool_renamed(base_items)[0]}
    report = {"scale": args.scale, "seed": args.seed, "sets": {}}
    for name, items in sets.items():
        res = {}
        out = plain_generate(arm, core, data, items, cfg)
        same = None if arm.binds else oracle_generate(
            arm, core, data, items, route_weights(arm, core, data, items, cfg["eval_batch"]), cfg, "none")
        if same is not None and same != out:
            raise SystemExit(f"{name}: oracle decoder with no forcing differs from train.evaluate.generate")
        res["base"] = {"n": len(items), "correct": sum(strict_correct(o, i) for o, i in zip(out, items))}
        if name == "val":  # the strict checker against the repository's grounded single-item grade
            grounded = [check1.grade(o, i)[4] for o, i in zip(out, items)]
            strict = [strict_correct(o, i) for o, i in zip(out, items)]
            res["agreement"] = {"both": sum(a and b for a, b in zip(grounded, strict)),
                                "grounded_only": sum(a and not b for a, b in zip(grounded, strict)),
                                "strict_only": sum(b and not a for a, b in zip(grounded, strict))}
        rng = random.Random(f"probes/{name}/shuffle")
        sh = [shuffled(i, rng) for i in items]
        out = plain_generate(arm, core, data, sh, cfg)
        res["shuffle"] = {"n": len(sh), "correct": sum(strict_correct(o, i) for o, i in zip(out, sh))}

        rng = random.Random(f"probes/{name}/swap")
        sw = [x for x in (swapped(i, rng) for i in items) if x]
        out = plain_generate(arm, core, data, [x[0] for x in sw], cfg)
        res["swap"] = {"n": len(sw), "correct": sum(strict_correct(o, x[0]) for o, x in zip(out, sw)),
                       "binding": dict(Counter(swap_binding(o, x[0], x[1]) for o, x in zip(out, sw)))}

        rng = random.Random(f"probes/{name}/flip")
        fl = [x for x in (flipped(i, rng) for i in items) if x]
        out = plain_generate(arm, core, data, [x[0] for x in fl], cfg)
        res["flip"] = {"n": len(fl), "correct": sum(strict_correct(o, x[0]) for o, x in zip(out, fl)),
                       "operator": dict(Counter(flip_follow(o, x[1], x[2], x[3], x[0]) for o, x in zip(out, fl)))}

        weights = route_weights(arm, core, data, items, cfg["eval_batch"])
        for mode in ("nums", "expr") if not arm.binds else ():  # the oracle decoder does not copy
            out = oracle_generate(arm, core, data, items, weights, cfg, mode)
            res[f"oracle_{mode}"] = {"n": len(items), "correct": sum(strict_correct(o, i) for o, i in zip(out, items))}
        res["teacher_forced"] = teacher_forced(arm, core, data, items, cfg)
        report["sets"][name] = res
        print(name, json.dumps(res), file=sys.stderr, flush=True)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
