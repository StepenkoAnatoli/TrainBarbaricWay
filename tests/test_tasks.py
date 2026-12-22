"""Tests for the generator, the exams and the two checkers. CPU only, no model."""
import random

import pytest

from tasks import check1, check2, gen
from tasks.expr import ExprError, digits, evaluate, run_program
from train.run import calc_reply


@pytest.fixture(scope="module")
def data():
    return gen.build_all(seed=7, n_train=6400, n_val=600, n_exam=600)


def _all(data):
    return [item for split in data.values() for item in split]


def _pairs(chain):
    return set(zip(chain, chain[1:]))


def test_ten_thousand_items_and_both_checkers_agree_on_the_truth(data):
    items = _all(data)
    assert len(items) == 10000
    for item in items:
        assert check2.truth(item) == item["answer"], item["id"]


def test_both_checkers_verify_every_correct_target(data):
    for item in _all(data):
        for style in gen.STYLES:
            target = gen.target_for(item, style)[0]
            a, b = check1.grade(target, item), check2.grade(target, item)
            assert a == b and a[0] and a[3], (item["id"], style, a, b)


def test_both_checkers_agree_on_damaged_outputs(data):
    rng = random.Random(3)
    wrong = 0
    for item in _all(data)[::3]:
        for style in gen.STYLES:
            target = list(gen.target_for(item, style)[0])
            kind = rng.randrange(4)
            if kind == 0:
                target = target[: rng.randrange(len(target))]
            elif kind == 1:
                spots = [i for i, t in enumerate(target) if t.isdigit()]
                if spots:
                    spot = rng.choice(spots)
                    target[spot] = str((int(target[spot]) + rng.randint(1, 9)) % 10)
            elif kind == 2:
                target[rng.randrange(len(target))] = rng.choice(["+", "end", ";", "missing", "stock"])
            else:
                rng.shuffle(target)
            a, b = check1.grade(target, item), check2.grade(target, item)
            assert a == b, (item["id"], style, target, a, b)
            wrong += not a[0]
    assert wrong > 1000  # the damage really did produce wrong answers


def test_no_problem_is_shared_between_training_validation_and_exams(data):
    """Checked on the canonical problem, so reordered or padded copies also count."""
    seen = {}
    for split, items in data.items():
        for item in items:
            key = gen.canonical(item)
            assert key not in seen, (split, seen.get(key))
            seen[key] = split


def test_reordered_facts_and_extra_facts_are_the_same_problem():
    rng = random.Random(5)
    item = gen.make_item(("balance",), "solve", rng, distract=False)
    other = dict(item, facts=dict(reversed(list(item["facts"].items())), desks=7))
    assert gen.canonical(item) == gen.canonical(other)


def _rule_lines(item):
    text = " ".join(item["prompt"][: item["prompt"].index("facts")])
    return [line.split() for line in text.split(" . ") if " = " in line]


def test_reserved_rule_pairs_are_never_composed_in_training(data):
    for split in ("train", "val", "seen", "harder"):
        for item in data[split]:
            assert not (_pairs(item["chain"]) & gen.RESERVED_PAIRS), item["id"]
            for a, b in gen.RESERVED_PAIRS:
                for line in _rule_lines(item):
                    assert not (line[0] == b and a in line[2:]), (item["id"], line)
    for item in data["combo"]:
        assert tuple(item["chain"]) in gen.RESERVED_PAIRS


def test_distractor_rules_never_bring_a_reserved_pair_together(data):
    for split in ("train", "val", "seen", "harder"):
        for item in data[split]:
            shown = {line[0] for line in _rule_lines(item)}
            if not gen.reserved_clash(item["chain"]):
                assert not gen.reserved_clash(shown), (item["id"], shown)


def test_unseen_items_are_tagged_renamed_or_novel(data):
    for item in data["unseen"]:
        expected = "renamed" if all(n in gen.TWINS for n in item["chain"]) else "novel"
        assert item["structure"] == expected
    tags = {i["structure"] for i in data["unseen"]}
    assert tags == {"renamed", "novel"}
    for split in ("train", "val", "seen", "harder", "combo", "cross"):
        assert {i["structure"] for i in data[split]} == {None}


def test_twin_rules_really_compute_the_same_thing():
    rng = random.Random(9)
    for unseen, trained in gen.TWINS.items():
        a, b = gen.BY_NAME[unseen], gen.BY_NAME[trained]
        for _ in range(200):
            x = rng.randint(1, 99)
            others = [rng.randint(2, 50) for _ in a.others]
            env_a = {a.slot: x, **dict(zip(a.others, others))}
            env_b = {b.slot: x, **dict(zip(b.others, others))}
            fa = [a.slot if t == "X" else t for t in a.formula]
            fb = [b.slot if t == "X" else t for t in b.formula]
            assert evaluate(fa, env_a) == evaluate(fb, env_b), (unseen, trained)


def test_training_uses_only_training_professions_one_at_a_time(data):
    for split in ("train", "val"):
        for item in data[split]:
            assert item["prof"] in gen.TRAIN_PROFS
    assert {i["prof"] for i in data["cross"]} == {"cross"}
    assert {i["prof"] for i in data["unseen"]} == set(gen.UNSEEN_PROFS)


def test_unseen_profession_rules_never_appear_in_training_text(data):
    unseen_outputs = {t.name for t in gen.TEMPLATES if t.prof in gen.UNSEEN_PROFS}
    for split in ("train", "val"):
        for item in data[split]:
            rules = item["prompt"][: item["prompt"].index("facts")]
            heads = {rules[i - 1] for i, tok in enumerate(rules) if tok == "=" and i}
            assert not (heads & unseen_outputs), item["id"]
            assert item["target"] not in unseen_outputs


def test_unseen_exam_words_are_known_from_training(data):
    vocab = set(gen.vocabulary(data["train"]))
    tokens = [tok for item in data["unseen"] for tok in item["prompt"]]
    known = sum(tok in vocab for tok in tokens) / len(tokens)
    assert known >= 0.95, known


def test_every_name_is_used_for_one_thing_only():
    names = []
    for t in gen.TEMPLATES:
        names += [t.name, t.slot] + t.others
    assert len(names) == len(set(names))


def test_about_one_in_five_items_is_unanswerable(data):
    for split, items in data.items():
        share = sum(not i["answerable"] for i in items) / len(items)
        assert 0.15 < share < 0.25, (split, share)
        for item in items:
            if not item["answerable"]:
                assert item["answer"].startswith("missing ")
                assert item["answer"].split()[1] not in item["facts"]


def test_tool_replies_are_masked_out_of_training(data):
    """The calc tool's replies are not trained on.

    Later tokens that repeat a tool result (the next step's input, or the final
    answer) are trained on: the model learns to copy tool results. The ledger
    records supervised tokens per arm so the amount of supervision is visible.
    """
    for item in data["train"][:1500] + data["harder"][:200]:
        tokens, mask = gen.target_for(item, "worked")
        i = 0
        while i < len(tokens):
            if tokens[i] == ")" :
                reply = calc_reply(tokens[: i + 1], item["facts"])
                if reply:
                    assert tokens[i + 1: i + 1 + len(reply)] == reply
                    assert mask[i + 1: i + 1 + len(reply)] == [0] * len(reply)
                    i += len(reply)
            i += 1
        expected = sum(len(calc_reply(tokens[: j + 1], item["facts"]) or []) for j, t in enumerate(tokens) if t == ")")
        assert mask.count(0) == expected
        for style in ("numeric", "rules"):
            assert 0 not in gen.target_for(item, style)[1]


def test_fabricated_reasoning_gets_no_verified_credit(data):
    item = next(i for i in data["train"] if i["task"] == "solve" and i["answerable"])
    answer = " ".join(digits(int(item["answer"])))
    for fake in (f"work : x = calc ( 1 + 1 ) = 9 9 9 ; answer {answer}",
                 f"work : x = calc ( 1 + 1 ) = 2 ; answer {answer}",
                 f"work : answer {answer}"):
        out = (fake + " <eos>").split()
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b, (fake, a, b)
        assert not a[3], fake


def test_both_checkers_share_one_arithmetic_range():
    limit = "1 0 0 0 0 0 0 0 0 0 0 0 0"
    item = {"task": "solve", "facts": {}, "answer": "1", "chain": ["balance"], "proposed": None}
    cases = {
        f"run : out {limit} end": "1000000000000",
        f"run : out {limit} + 1 end": "error",
        f"run : out - {limit} - 1 end": "error",
        "run : a = 1 0 0 0 0 0 0 * 1 0 0 0 0 0 0 0 ; out a / 1 0 0 0 0 0 0 0 0 0 0 0 0 0 end": "error",
        f"run : a = {limit} ; out a / {limit} end": "1",
    }
    for program, expected in cases.items():
        out = (program + " <eos>").split()
        assert check1.read_answer(out, item) == expected, program
        assert check2.read_answer(out, item) == expected, program


MALFORMED = [
    "plan garbage balance", "plan : balance then", "plan : then", "plan :", "plan : balance balance",
    "missing", "missing x y", "missing :", "run garbage out 1 end", "run : out 1 end end", "run : out 1",
    "run :", "work : answer 3", "work garbage ; answer 3", "work : x = calc ( 1 ) = 1 answer 1",
    "answer 3", "ok", "",
]


@pytest.mark.parametrize("text", MALFORMED)
def test_malformed_outputs_are_rejected_by_both_checkers(text):
    rng = random.Random(2)
    for task in ("solve", "plan", "check"):
        item = gen.make_item(("balance",), task, rng, distract=False)
        out = (text + " <eos>").split() if text else ["<eos>"]
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b, (text, task, a, b)
        assert not a[3], (text, task, a)


def test_expression_evaluator():
    assert evaluate("( 9 8 + 1 5 - 1 ) / 1 5".split()) == 7
    assert evaluate("5 0 - 2 0 if 2 0 < 5 0 else 0".split()) == 30
    assert evaluate("a * - 2".split(), {"a": 4}) == -8
    assert run_program("a = 4 0 + 1 0 - 5 ; b = a * 2 0 / 1 0 0 ; out b == 9 end".split()) == 1
    for bad in ("1 /  0", "( 1 + 2", "x + 1", "1 2 +", "", "1 if 2"):
        with pytest.raises(ExprError):
            evaluate(bad.split())
    for bad in ("out 1", "a = 1 ; end", "out 1 ; a = 2 end", "if = 1 ; out 1 end"):
        with pytest.raises(ExprError):
            run_program(bad.split())
