"""Checker 2: written separately from the generator and checker 1.

It shares no arithmetic with them. Rules are plain Python functions typed in
again here, programs are evaluated through Python's own parser, and the true
answer is recomputed from the facts shown in the prompt. If the two checkers
ever disagree, one of them has a bug and the experiment must stop.
"""
import ast
import itertools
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
    "lease": ("nights", ["fee"], lambda x, fee: x * fee),
    "deposit": ("charge", ["share"], lambda x, share: x * share // 100),
    "split": ("takings", ["keep", "parts"], lambda x, keep, parts: (x - keep) // parts),
}

# The renaming diagnostic's rules: each training rule under made-up names,
# typed again here rather than taken from the generator.
_RENAMED = {
    "brell": ("balance", "dask", ["quon", "vemp"]), "trosk": ("vat", "plim", ["gorv"]),
    "zent": ("profit", "hulp", ["fask"]), "mirb": ("reorder", "nolt", ["prew"]),
    "skad": ("cost", "tulm", ["vorp"]), "wint": ("trips", "yast", ["blen"]),
}
for _new, (_old, _slot, _others) in _RENAMED.items():
    RULES[_new] = (_slot, _others, RULES[_old][2])

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}
_CMP = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.Eq: operator.eq}


def _proposal(item):
    """The proposed solution as the prompt shows it: [(name, value)]."""
    words = item["prompt"]
    if "proposed" not in words:
        return []
    body = " ".join(words[words.index("proposed") + 2: words.index("ask")])
    pairs = []
    for part in body.split(" . "):
        part = part.strip(" .").split()
        if part:
            pairs.append((part[0], _digits(part[1:])))
    return pairs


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
    computed = []
    for name in chain:
        _, others, fn = RULES[name]
        value = fn(value, *[facts[o] for o in others])
        computed.append((name, value))
    if item["task"] == "solve":
        return str(value)
    if item["task"] == "check":
        return _first_wrong(computed, _proposal(item))
    return "plan " + " then ".join(chain)


def _first_wrong(computed, proposal):
    """ok, or `wrong NAME VALUE` for the first step whose proposed value differs."""
    shown = dict(proposal)
    for name, value in computed:
        if name in shown and shown[name] != value:
            return f"wrong {name} {value}"
    return "ok"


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


LIMIT = 10 ** 12  # same range as the interpreter, checked here independently


def _eval(node, scope):
    value = _eval_raw(node, scope)
    if not -LIMIT <= value <= LIMIT:
        raise ValueError("out of range")
    return value


def _eval_raw(node, scope):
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
    text = " ".join(tokens)
    if not text.endswith(" end") or text.count(" end") != 1:
        raise ValueError("program must finish with a single end")
    parts = [p.split() for p in text[: -len(" end")].split(" ; ")]
    for part in parts[:-1]:
        if len(part) < 3 or part[1] != "=" or not re.fullmatch(r"[a-z]+", part[0]) or part[0] in NOT_NAMES:
            raise ValueError("bad statement")
        scope[part[0]] = _eval(ast.parse(_join(part[2:]), mode="eval").body, scope)
    last = parts[-1]
    if not last or last[0] != "out" or len(last) < 2:
        raise ValueError("no out")
    if last == ["out", "ok"]:
        return "ok"
    if last[1] == "wrong":
        if len(last) != 3 or last[2] not in scope or not re.fullmatch(r"[a-z]+", last[2]) or last[2] in NOT_NAMES:
            raise ValueError("bad verdict")
        return ("wrong", last[2], scope[last[2]])
    return _eval(ast.parse(_join(last[1:]), mode="eval").body, scope)


NOT_NAMES = {"if", "else", "out", "end", "run", "calc", "missing", "plan", "then", "work",
             "answer", "is", "ok", "wrong"}
NUMBER = re.compile(r"-?(0|[1-9][0-9]*)")


STEP = re.compile(r"([a-z]+) = calc \( (.+) \) = ((?:- )?[0-9](?: [0-9])*)")


def _digits(words):
    """Integer written one digit per word, or None."""
    text = "".join(words)
    if not words or not NUMBER.fullmatch(text) or any(len(w) != 1 and w != "-" for w in words):
        return None
    if words.count("-") > (1 if words[0] == "-" else 0):
        return None
    return int(text)


def _calc_ok(step, facts):
    """`NAME = calc ( EXPR ) = VALUE`, with VALUE recomputed from EXPR."""
    m = re.fullmatch(r"([a-z]+) = calc \( (.+) \) = ((?:- )?[0-9](?: [0-9])*)", step)
    if not m or m.group(1) in NOT_NAMES:
        return None
    try:
        expected = _eval(ast.parse(_join(m.group(2).split()), mode="eval").body, dict(facts))
    except Exception:
        return None
    written = _digits(m.group(3).split())
    if written is None or written != expected:
        return None
    return m.group(1), expected


def _work_parts(words):
    """(steps as text, answer tail) for `work : ... ; answer ...`, or None."""
    m = re.fullmatch(r"work : (.+) ; answer (.+)", " ".join(words))
    if not m:
        return None
    return m.group(1).split(" ; "), m.group(2).split()


def _read_work(words, item):
    parts = _work_parts(words)
    if parts is None:
        return "none", False
    raw, tail = parts
    for part in raw:  # every step must have the step's shape, or the whole output is malformed
        m = STEP.fullmatch(part)
        if not m or m.group(1) in NOT_NAMES or _digits(m.group(3).split()) is None:
            return "none", False
    if tail == ["ok"]:
        answer = "ok"
    elif tail[:1] == ["wrong"]:
        value = _digits(tail[2:]) if len(tail) >= 3 else None
        ok_name = len(tail) >= 3 and re.fullmatch(r"[a-z]+", tail[1]) and tail[1] not in NOT_NAMES
        answer = f"wrong {tail[1]} {value}" if ok_name and value is not None else "none"
    else:
        value = _digits(tail)
        answer = "none" if value is None else str(value)
    steps = [_calc_ok(part, item["facts"]) for part in raw]
    if not steps or None in steps:
        return answer, False
    if item["task"] == "check":
        return answer, answer == _first_wrong(steps, _proposal(item))
    return answer, answer == str(steps[-1][1])


def _read(output, item):
    words = list(output)
    if "<eos>" not in words:
        return "none", False  # an output that never ends is not an answer
    words = words[: words.index("<eos>")]
    if not words:
        return "none", False
    if words[0] == "missing":
        if len(words) == 2 and re.fullmatch(r"[a-z]+", words[1]) and words[1] not in NOT_NAMES:
            return "missing " + words[1], True
        return "none", False
    if words[0] == "plan":
        m = re.fullmatch(r"plan : ([a-z]+(?: then [a-z]+)*)", " ".join(words))
        if not m or any(w in NOT_NAMES for w in m.group(1).split(" then ")):
            return "none", False
        return "plan " + m.group(1), True
    if words[0] == "run":
        if words[1:2] != [":"]:
            return "error", False
        try:
            value = _run(words[2:], item["facts"])
        except Exception:
            return "error", False
        if value == "ok":
            return "ok", True
        if isinstance(value, tuple):
            return f"wrong {value[1]} {value[2]}", True
        return str(value), True
    if words[0] == "work":
        return _read_work(words, item)
    return "none", False


def _prompt_rules(item):
    """Rule formulas as the prompt states them: {name: [formula words]}."""
    words = item["prompt"]
    text = " ".join(words[words.index(":") + 1: words.index("facts")])
    rules = {}
    for line in text.split(" . "):
        line = line.strip(" .")
        if " = " in line:
            name, formula = line.split(" = ", 1)
            rules[name] = formula.split()
    return rules


def _spell(value):
    """An integer one digit per word, as text: -63 is "- 6 3"."""
    number = str(value)
    return ("- " if number.startswith("-") else "") + " ".join(number.lstrip("-"))


def _spellings(formula, values):
    """Every allowed way to write a formula: each input as its name or as its digits."""
    options = []
    for word in formula:
        if word in values:
            options.append([[word], _spell(values[word]).split()])
        else:
            options.append([[word]])
    return {" ".join(w for piece in combo for w in piece) for combo in itertools.product(*options)}


def _grounded(output, item):
    """Independent grounding check: the steps follow the rules printed in the prompt."""
    if not item["answerable"] or item["task"] == "plan":
        return True
    words = list(output)
    words = words[: words.index("<eos>")]
    rules = _prompt_rules(item)
    chain = item["chain"]
    values = dict(item["facts"])
    value = values[RULES[chain[0]][0]]
    for name in chain:
        _, others, fn = RULES[name]
        value = fn(value, *[values[o] for o in others])
        values[name] = value
    target = chain[-1]
    if words[0] == "work":
        raw, _ = _work_parts(words)
        if len(raw) != len(chain):
            return False
        for name, part in zip(chain, raw):
            m = re.fullmatch(r"([a-z]+) = calc \( (.+) \) = .+", part)
            if not m or m.group(1) != name or m.group(2) not in _spellings(rules[name], values):
                return False
        return True
    if words[0] == "run":
        parts = " ".join(words[2:])[: -len(" end")].split(" ; ")
        if len(parts) != len(chain) + 1:
            return False
        for name, part in zip(chain, parts):
            left, _, right = part.partition(" = ")
            if left != name or right not in _spellings(rules[name], values):
                return False
        if item["task"] == "check":
            return parts[-1] == "out ok" or parts[-1] in {"out wrong " + n for n in chain}
        return parts[-1] in {"out " + s for s in _spellings([target], values)}
    return False


def read_answer(output, item):
    return _read(output, item)[0]


def grade(output, item):
    """Return (answer correct, declined, answer string, consistent, grounded) for one output."""
    answer, consistent = _read(output, item)
    correct = answer == truth(item)
    consistent = correct and consistent
    grounded = consistent and _grounded(output, item)
    return correct, answer.startswith("missing"), answer, consistent, grounded
