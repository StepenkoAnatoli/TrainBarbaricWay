"""Checker 2: written separately from the generator and checker 1.

It shares no arithmetic with them. Rules are plain Python functions typed in
again here, programs are evaluated through Python's own parser, and the true
answer is recomputed from the facts shown in the prompt. If the two checkers
ever disagree, one of them has a bug and the experiment must stop.
"""
import ast
import operator
import re

RULES = {
    "balance": ("opening", ["income", "expenses"], lambda x, income, expenses: x + income - expenses),
    "vat": ("sales", ["rate"], lambda x, rate: x * rate // 100),
    "profit": ("revenue", ["costs"], lambda x, costs: x - costs),
    "reorder": ("stock", ["goal"], lambda x, goal: goal - x if x < goal else 0),
    "cost": ("units", ["price"], lambda x, price: x * price),
    "trips": ("boxes", ["load"], lambda x, load: (x + load - 1) // load),
    "pay": ("hours", ["wage"], lambda x, wage: x * wage),
    "overtime": ("worked", ["limit", "bonus"], lambda x, limit, bonus: (x - limit) * bonus if x > limit else 0),
    "crew": ("shifts", ["team"], lambda x, team: (x + team - 1) // team),
    "quote": ("base", ["margin"], lambda x, margin: x + x * margin // 100),
    "rebate": ("listed", ["cut"], lambda x, cut: x * cut // 100),
    "order": ("each", ["count"], lambda x, count: x * count),
}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}
_CMP = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.Eq: operator.eq}


def truth(item):
    """Recompute the correct answer from the prompt's facts alone."""
    facts, chain = item["facts"], item["chain"]
    value = None
    for index, name in enumerate(chain):
        slot, others, fn = RULES[name]
        if index == 0:
            if slot not in facts:
                return f"missing {slot}"
            value = facts[slot]
        for other in others:
            if other not in facts:
                return f"missing {other}"
    value = facts[RULES[chain[0]][0]]
    for name in chain:
        _, others, fn = RULES[name]
        value = fn(value, *[facts[o] for o in others])
    if item["task"] == "solve":
        return str(value)
    if item["task"] == "check":
        return "ok" if value == item["proposed"] else "wrong"
    return "plan " + " then ".join(chain)


def _join(tokens):
    """Tokens to Python source: digits joined, "/" as floor division."""
    out = ""
    for tok in tokens:
        if tok.isdigit() and out and out[-1].isdigit():
            out += tok
        else:
            out += (" " if out else "") + ("//" if tok == "/" else tok)
    if re.search(r"(?<!\d)0\d", out):
        raise ValueError("number with a leading zero")
    return out


def _eval(node, scope):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        return scope[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand, scope)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        return _BIN[type(node.op)](_eval(node.left, scope), _eval(node.right, scope))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
        return int(_CMP[type(node.ops[0])](_eval(node.left, scope), _eval(node.comparators[0], scope)))
    if isinstance(node, ast.IfExp):
        # Both branches are evaluated on purpose: an error in the branch not taken still counts.
        test, yes, no = _eval(node.test, scope), _eval(node.body, scope), _eval(node.orelse, scope)
        return yes if test else no
    raise ValueError("not allowed")


def _run(tokens, facts):
    scope = dict(facts)
    body = tokens[: tokens.index("end")]
    text = " ".join(body)
    parts = [p.split() for p in text.split(" ; ")]
    for part in parts[:-1]:
        if len(part) < 3 or part[1] != "=" or not part[0].isalpha():
            raise ValueError("bad statement")
        scope[part[0]] = _eval(ast.parse(_join(part[2:]), mode="eval").body, scope)
    last = parts[-1]
    if last[0] != "out":
        raise ValueError("no out")
    return _eval(ast.parse(_join(last[1:]), mode="eval").body, scope)


def read_answer(output, item):
    toks = list(output)
    if "<eos>" in toks:
        toks = toks[: toks.index("<eos>")]
    text = " ".join(toks)
    if text.startswith("missing"):
        return "missing " + (toks[1] if len(toks) > 1 else "")
    if text.startswith("plan"):
        return "plan " + " then ".join(t for t in toks[2:] if t != "then")
    if text.startswith("run"):
        try:
            value = _run(toks[2:], item["facts"])
        except Exception:
            return "error"
        if item["task"] == "check" and value in (0, 1):
            return "ok" if value == 1 else "wrong"
        return str(value)
    if text.startswith("work") and "answer" in toks:
        tail = text.rsplit("answer", 1)[1].split()
        if tail[:1] in (["ok"], ["wrong"]):
            return tail[0]
        sign = -1 if tail[:1] == ["-"] else 1
        run = []
        for tok in tail[1:] if sign < 0 else tail:
            if not tok.isdigit():
                break
            run.append(tok)
        if not run or (len(run) > 1 and run[0] == "0"):
            return "none"
        return str(sign * int("".join(run)))
    return "none"


def grade(output, item):
    answer = read_answer(output, item)
    return answer == truth(item), answer.startswith("missing"), answer
