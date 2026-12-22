"""Checker 1: reads a model's output and compares it with the generator's answer.

No model grades anything. The same reading rule is applied to every arm, so
grading does not depend on which arm produced the output.

Two scores come out of grading:
- answer correct: the final answer matches.
- verified: the answer matches AND the reasoning that produced it checks out.
  For worked answers every calc result must equal its expression and the final
  answer must be the last result. For programs, running the program is the
  reasoning. Declines and plans have no reasoning to check.

Output grammar. Anything else reads as "none" (or "error" for a program):
    missing NAME <eos>
    plan : NAME ( then NAME )* <eos>
    run : PROGRAM end <eos>
    work : STEP ( ; STEP )* ; answer VALUE <eos>
"""
from .expr import RESERVED, ExprError, evaluate, run_program
from .gen import EOS

KEYWORDS = RESERVED | {"missing", "plan", "then", "work", "answer", "is", "ok", "wrong", ":", ";"}


def _is_name(tok):
    return tok.isalpha() and tok not in KEYWORDS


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
    return toks[: toks.index(EOS)] if EOS in toks else toks


def _read_plan(toks):
    if toks[:2] != ["plan", ":"] or len(toks) < 3:
        return "none"
    names = toks[2::2]
    joins = toks[3::2]
    if len(toks) % 2 == 0 or not all(_is_name(n) for n in names) or any(j != "then" for j in joins):
        return "none"
    return "plan " + " then ".join(names)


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
    """Split `work : ...` into its calc steps and its final answer, or None if malformed."""
    if toks[:2] != ["work", ":"] or "answer" not in toks:
        return None
    cut = len(toks) - 1 - toks[::-1].index("answer")
    body, tail = toks[2:cut], toks[cut + 1:]
    if not body or body[-1] != ";":
        return None
    steps, current = [], []
    for tok in body[:-1]:
        if tok == ";":
            steps.append(current)
            current = []
        else:
            current.append(tok)
    steps.append(current)
    return steps, tail


def _read_work(toks, item):
    parsed = _work_steps(toks)
    if parsed is None:
        return "none", False
    steps, tail = parsed
    if tail in (["ok"], ["wrong"]):
        answer = tail[0]
    else:
        value = _number(tail)
        answer = "none" if value is None else str(value)
    return answer, _verify_work(steps, answer, item)


def _verify_work(steps, answer, item):
    """Every step is `NAME = calc ( EXPR ) = VALUE` with VALUE equal to EXPR."""
    results = []
    for step in steps:
        if len(step) < 8 or not _is_name(step[0]) or step[1:4] != ["=", "calc", "("]:
            return False
        try:
            close = len(step) - 1 - step[::-1].index(")")
        except ValueError:
            return False
        if step[close + 1:close + 2] != ["="]:
            return False
        written = _number(step[close + 2:])
        try:
            computed = evaluate(step[4:close], item["facts"])
        except ExprError:
            return False
        if written is None or written != computed:
            return False
        results.append((step[0], computed))
    if not results:
        return False
    if item["task"] == "check":
        name, value = results[-1]
        return name == "same" and answer == ("ok" if value == 1 else "wrong") and len(results) >= 2
    return answer == str(results[-1][1])


def read_answer(output, item):
    """Turn generated tokens into a canonical answer string."""
    return _read(output, item)[0]


def _read(output, item):
    toks = _trim(output)
    if not toks:
        return "none", False
    head = toks[0]
    if head == "missing":
        if len(toks) == 2 and _is_name(toks[1]):
            return "missing " + toks[1], True
        return "none", False
    if head == "plan":
        answer = _read_plan(toks)
        return answer, answer != "none"
    if head == "run":
        answer = _read_run(toks, item)
        return answer, answer != "error"
    if head == "work":
        return _read_work(toks, item)
    return "none", False


def grade(output, item):
    """Return (answer correct, declined, answer string, verified) for one output."""
    answer, reasoning_ok = _read(output, item)
    correct = answer == item["answer"]
    return correct, answer.startswith("missing"), answer, correct and reasoning_ok
