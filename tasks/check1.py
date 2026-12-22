"""Checker 1: reads a model's output and compares it with the generator's answer.

No model grades anything. The same reading rule is applied to every arm, so
grading does not depend on which arm produced the output.

Three judgements come out of grading, each including the one before:
- answer correct: the final answer matches.
- consistent: the arithmetic shown checks out. For worked answers every calc
  result equals its expression and the answer is the last result; for a
  check item the last step is a comparison whose result is 0 or 1. For
  programs, the program runs.
- grounded: the reasoning follows the problem's own rules. There is one step
  per rule to apply, in order, named after the rule, and each step's
  expression is that rule's formula with every input written either as its
  name or as its value. For a check item the comparison is the last result
  against the proposed value. A decline or a plan has no reasoning to check,
  so for those grounded means correct.

Output grammar. Anything else reads as "none" (or "error" for a program).
Every output must end with <eos>; an output that never ends is not an answer.
    missing NAME <eos>
    plan : NAME ( then NAME )* <eos>
    run : PROGRAM end <eos>
    work : STEP ( ; STEP )* ; answer VALUE <eos>
"""
from .expr import ExprError, digits, evaluate, is_name, run_program
from .gen import EOS, instantiate


def _number(toks):
    """Read an integer written one digit per token. Returns None if malformed."""
    negative = toks[:1] == ["-"]
    body = toks[1:] if negative else toks
    if not body or not all(len(t) == 1 and t.isdigit() for t in body):
        return None
    if len(body) > 1 and body[0] == "0":
        return None
    value = int("".join(body))
    return -value if negative else value


def _trim(output):
    toks = list(output)
    if EOS not in toks:
        return None
    return toks[: toks.index(EOS)]


def _read_plan(toks):
    if toks[:2] != ["plan", ":"] or len(toks) < 3:
        return "none"
    names, joins = toks[2::2], toks[3::2]
    if len(toks) % 2 == 0 or not all(is_name(n) for n in names) or any(j != "then" for j in joins):
        return "none"
    return "plan " + " then ".join(names)


def _program_parts(toks):
    """Split `run : S ; S ; out E end` into (name, expression) statements and the out expression."""
    if toks[:2] != ["run", ":"] or toks[-1:] != ["end"] or toks.count("end") != 1:
        return None
    parts, current = [], []
    for tok in toks[2:-1]:
        if tok == ";":
            parts.append(current)
            current = []
        else:
            current.append(tok)
    parts.append(current)
    if not parts[-1] or parts[-1][0] != "out":
        return None
    statements = []
    for part in parts[:-1]:
        if len(part) < 3 or part[1] != "=" or not is_name(part[0]):
            return None
        statements.append((part[0], part[2:]))
    return statements, parts[-1][1:]


def _read_run(toks, item):
    if toks[:2] != ["run", ":"] or toks[-1:] != ["end"] or toks.count("end") != 1:
        return "error"
    try:
        value = run_program(toks[2:], item["facts"])
    except ExprError:
        return "error"
    if item["task"] == "check":
        return {1: "ok", 0: "wrong"}.get(value, str(value))
    return str(value)


def _work_steps(toks):
    """Split `work : ...` into (name, expression, written value) steps and the answer tail."""
    if toks[:2] != ["work", ":"] or "answer" not in toks:
        return None
    cut = len(toks) - 1 - toks[::-1].index("answer")
    body, tail = toks[2:cut], toks[cut + 1:]
    if not body or body[-1] != ";":
        return None
    raw, current = [], []
    for tok in body[:-1]:
        if tok == ";":
            raw.append(current)
            current = []
        else:
            current.append(tok)
    raw.append(current)
    steps = []
    for step in raw:
        if len(step) < 8 or not is_name(step[0]) or step[1:4] != ["=", "calc", "("]:
            return None
        try:
            close = len(step) - 1 - step[::-1].index(")")
        except ValueError:
            return None
        if step[close + 1:close + 2] != ["="]:
            return None
        written = _number(step[close + 2:])
        if written is None:
            return None
        steps.append((step[0], step[4:close], written))
    return steps, tail


def _work_answer(tail):
    if tail in (["ok"], ["wrong"]):
        return tail[0]
    value = _number(tail)
    return "none" if value is None else str(value)


def _work_consistent(steps, answer, item):
    for _, expr, written in steps:
        try:
            if evaluate(expr, item["facts"]) != written:
                return False
        except ExprError:
            return False
    last_name, _, last = steps[-1]
    if item["task"] == "check":
        return len(steps) >= 2 and last_name == "same" and last in (0, 1) \
            and answer == ("ok" if last == 1 else "wrong")
    return answer == str(last)


def _read(output, item):
    """(answer string, consistent, parsed structure for the grounding check)."""
    toks = _trim(output)
    if not toks:
        return "none", False, None
    head = toks[0]
    if head == "missing":
        if len(toks) == 2 and is_name(toks[1]):
            return "missing " + toks[1], True, None
        return "none", False, None
    if head == "plan":
        answer = _read_plan(toks)
        return answer, answer != "none", None
    if head == "run":
        answer = _read_run(toks, item)
        return answer, answer != "error", ("run", _program_parts(toks))
    if head == "work":
        parsed = _work_steps(toks)
        if parsed is None:
            return "none", False, None
        steps, tail = parsed
        answer = _work_answer(tail)
        return answer, _work_consistent(steps, answer, item), ("work", steps)
    return "none", False, None


def _matches(written, formula, values):
    """Does `written` equal `formula`, with each name in `values` given as its name or its digits?"""
    i = 0
    for tok in formula:
        if tok in values:
            if written[i:i + 1] == [tok]:
                i += 1
                continue
            value = digits(values[tok])
            if written[i:i + len(value)] == value:
                i += len(value)
                continue
            return False
        if written[i:i + 1] != [tok]:
            return False
        i += 1
    return i == len(written)


def _grounded(structure, item):
    if not item["answerable"] or item["task"] == "plan":
        return True
    if structure is None or structure[1] is None:
        return False
    kind, body = structure
    expected = instantiate(item["chain"])
    values = dict(item["facts"])
    for step in item["steps"]:
        values[step["name"]] = step["value"]
    target = item["target"]
    check = item["task"] == "check"
    proposed = digits(item["proposed"]) if check else []
    if kind == "work":
        if len(body) != len(expected) + int(check):
            return False
        for (name, expr, _), (want, formula) in zip(body, expected):
            if name != want or not _matches(expr, formula, values):
                return False
        if check:
            name, expr, _ = body[-1]
            return name == "same" and _matches(expr, [target, "=="] + proposed, values)
        return True
    statements, out = body
    if len(statements) != len(expected):
        return False
    for (name, expr), (want, formula) in zip(statements, expected):
        if name != want or not _matches(expr, formula, values):
            return False
    return _matches(out, [target] + (["=="] + proposed if check else []), values)


def read_answer(output, item):
    """Turn generated tokens into a canonical answer string."""
    return _read(output, item)[0]


def grade(output, item):
    """Return (answer correct, declined, answer string, consistent, grounded) for one output.

    consistent and grounded are only ever true when the answer is correct.
    """
    answer, consistent, structure = _read(output, item)
    correct = answer == item["answer"]
    consistent = correct and consistent
    grounded = consistent and _grounded(structure, item)
    return correct, answer.startswith("missing"), answer, consistent, grounded
