"""Checker 1: reads a model's output and compares it with the generator's answer.

No model grades anything. The same reading rule is applied to every arm, so
grading does not depend on which arm produced the output.
"""
from .expr import ExprError, run_program
from .gen import EOS


def read_answer(output, item):
    """Turn generated tokens into a canonical answer string."""
    toks = list(output)
    if EOS in toks:
        toks = toks[: toks.index(EOS)]
    if not toks:
        return "none"
    head = toks[0]
    if head == "missing":
        return "missing " + (toks[1] if len(toks) > 1 else "")
    if head == "plan":
        names = [t for t in toks[2:] if t != "then"]
        return "plan " + " then ".join(names)
    if head == "run":
        try:
            value = run_program(toks[2:], item["facts"])
        except ExprError:
            return "error"
        if item["task"] == "check":
            return {1: "ok", 0: "wrong"}.get(value, str(value))
        return str(value)
    if head == "work":
        if "answer" not in toks:
            return "none"
        tail = toks[len(toks) - 1 - toks[::-1].index("answer") + 1:]
        if tail[:1] in (["ok"], ["wrong"]):
            return tail[0]
        negative = tail[:1] == ["-"]
        run = []
        for tok in tail[1:] if negative else tail:
            if not (len(tok) == 1 and tok.isdigit()):
                break
            run.append(tok)
        if not run or (len(run) > 1 and run[0] == "0"):
            return "none"
        return str(-int("".join(run)) if negative else int("".join(run)))
    return "none"


def grade(output, item):
    """Return (correct, declined, answer string) for one generated output."""
    answer = read_answer(output, item)
    return answer == item["answer"], answer.startswith("missing"), answer
