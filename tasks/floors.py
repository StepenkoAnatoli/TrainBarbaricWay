"""Guessing floors: what fixed, answer-blind strategies score on a set of items.

A score only means something beside what guessing gets. These strategies
never compute anything:
- plan items: name the asked-for rule alone (`plan : TARGET`), which is right
  whenever the chain has one rule;
- check items: always answer `ok`. Check items are scored in pairs, so this
  never scores: it fails the twin whose proposal holds an error;
- unanswerable items: decline, naming the first input of the asked-for rule;
- solve items: nothing (there is no blind way to write a number).

The floors are measured with checker 1, not assumed, and reported per exam:
`grounded` (the score every decision uses) and `answer` (answer-only).
"""
from . import check1
from .gen import BY_NAME, EOS


def blind_output(item):
    target = item["target"]
    if not item["answerable"]:
        first = next(t for t in BY_NAME[target].formula if t not in ("X", "(", ")") and t.isalpha())
        return ["missing", BY_NAME[target].slot if first in ("if", "else") else first, EOS]
    if item["task"] == "plan":
        return ["plan", ":", target, EOS]
    if item["task"] == "check":
        return ["run", ":", "show", "end", "=", "answer", "ok", EOS]
    return [EOS]


def guessing_floor(items):
    """{"grounded": percent, "answer": percent} for the blind strategies on `items`."""
    from train.evaluate import paired
    grades = paired(items, [check1.grade(blind_output(item), item) for item in items])
    grounded = sum(g[4] for g in grades)
    answer = sum(g[0] for g in grades)
    n = len(items)
    return {"grounded": round(100 * grounded / n, 2), "answer": round(100 * answer / n, 2)}
