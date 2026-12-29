"""Tests for the generator, the exams and the two checkers. CPU only, no model."""
import copy
import random

import pytest

from tasks import check1, check2, gen
from conftest import TEST_SECRET
from tasks.expr import ExprError, digits, evaluate, run_program, show_program
from train.run import calc_reply


@pytest.fixture(scope="module")
def data():
    built = gen.build_all(seed=7, n_train=3400, n_val=600, n_exam=300)
    built.update(gen.build_final(7, 300, built, TEST_SECRET))
    return built


def _all(data):
    """Every item with its real names. Training items with random names (spec 20.1) are
    never graded; test_random_names_* cover them."""
    return [item for split in data.values() for item in split if not item["random_names"]]


def _train(data):
    return [i for i in data["train"] if not i["random_names"]]


def _pairs(chain):
    return set(zip(chain, chain[1:]))


def test_ten_thousand_items_and_both_checkers_agree_on_the_truth(data):
    assert sum(len(split) for split in data.values()) == 3400 + 600 + 300 * len(gen.DEV_EXAMS) + 300 * len(gen.EXAMS)
    items = _all(data)
    assert len(items) > 5000
    for item in items:
        assert check2.truth(item) == item["answer"], item["id"]


def test_both_checkers_verify_every_correct_target(data):
    for item in _all(data):
        for style in gen.STYLES:
            target = gen.target_for(item, style)[0]
            a, b = check1.grade(target, item), check2.grade(target, item)
            assert a == b and a[0] and a[3] and a[4], (item["id"], style, a, b)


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
            owner = (split, item["pair"] or item["id"])  # the two twins of a check pair are one problem
            assert seen.get(key, owner) == owner, (split, seen.get(key))
            seen[key] = owner


def test_reordered_facts_and_extra_facts_are_the_same_problem():
    rng = random.Random(5)
    item = gen.make_item(("balance",), "solve", rng, distract=False)
    other = dict(item, facts=dict(reversed(list(item["facts"].items())), desks=7))
    assert gen.canonical(item) == gen.canonical(other)


def test_the_same_rules_and_values_are_one_instance_whatever_the_task():
    def same_values(task, answerable=True):
        rng = random.Random(11)
        return gen.make_item(("balance", "vat"), task, rng, answerable=answerable)
    keys = {gen.canonical(same_values(t)) for t in gen.TASKS} | {gen.canonical(same_values("solve", False))}
    assert len(keys) == 1


def test_no_exam_reuses_a_training_instance_under_another_task(data):
    train = {gen.canonical(i) for i in data["train"]}  # a renamed item counts as the problem it was made from
    for split, items in data.items():
        if split != "train":
            for item in items:
                assert gen.canonical(item) not in train, item["id"]


def test_development_and_final_exams_are_separate_draws(data):
    for exam in gen.EXAMS:
        final = {gen.canonical(i) for i in data[exam]}
        dev = {gen.canonical(i) for i in data["dev_" + exam]}
        assert final and dev and not final & dev


TRAINING_LIKE = ("train", "val", "seen", "dev_seen", "harder", "dev_harder")


def _rule_lines(item):
    text = " ".join(item["prompt"][: item["prompt"].index("facts")])
    return [line.split() for line in text.split(" . ") if " = " in line]


def test_reserved_rule_pairs_are_never_composed_in_training(data):
    for split in TRAINING_LIKE:
        for item in data[split]:
            assert not (_pairs(item["chain"]) & gen.RESERVED_PAIRS), item["id"]
            for a, b in gen.RESERVED_PAIRS:
                for line in _rule_lines(item):
                    assert not (line[0] == b and a in line[2:]), (item["id"], line)
    for item in data["combo"] + data["dev_combo"]:
        assert tuple(item["chain"]) in gen.RESERVED_PAIRS


def test_distractor_rules_never_bring_a_reserved_pair_together(data):
    for split in TRAINING_LIKE:
        for item in data[split]:
            shown = {line[0] for line in _rule_lines(item)}
            if not gen.reserved_clash(item["chain"]):
                assert not gen.reserved_clash(shown), (item["id"], shown)


def test_unseen_items_are_tagged_renamed_or_novel(data):
    tagged = ("unseen", "dev_unseen", "dev_transfer")
    for split in tagged:
        for item in data[split]:
            expected = "renamed" if all(n in gen.TWINS for n in item["chain"]) else "novel"
            assert item["structure"] == expected
        assert {i["structure"] for i in data[split]} == {"renamed", "novel"}, split
    for split in data:
        if split not in tagged:
            assert {i["structure"] for i in data[split]} == {None}, split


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
    tokens = [tok for item in data["unseen"] + data["dev_unseen"] for tok in item["prompt"]]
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
    for item in _train(data)[:1500] + data["dev_harder"][:200]:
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
            tokens, mask = gen.target_for(item, style)
            if item["task"] == "check" and item["answerable"]:
                # only the interpreter's reply after `show end` is unlearned (spec 20.2)
                start = tokens.index("end") + 1
                reply = gen.interpreter_reply(tokens[2:start], item["facts"])
                assert tokens[start:start + len(reply)] == reply
                assert mask == [1] * start + [0] * len(reply) + [1] * (len(tokens) - start - len(reply))
            else:
                assert 0 not in mask


def test_fabricated_reasoning_gets_no_verified_credit(data):
    item = next(i for i in _train(data) if i["task"] == "solve" and i["answerable"])
    answer = " ".join(digits(int(item["answer"])))
    for fake in (f"work : x = calc ( 1 + 1 ) = 9 9 9 ; answer {answer}",
                 f"work : x = calc ( 1 + 1 ) = 2 ; answer {answer}",
                 f"work : answer {answer}"):
        out = (fake + " <eos>").split()
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b, (fake, a, b)
        assert not a[4], fake


def _solve_item(data):
    return next(i for i in _train(data) if i["task"] == "solve" and i["answerable"] and len(i["chain"]) == 2)


def test_shortcuts_to_the_right_answer_are_not_grounded(data):
    item = _solve_item(data)
    v = " ".join(digits(int(item["answer"])))
    shortcuts = [
        f"work : fake = calc ( {v} ) = {v} ; answer {v}",
        f"run : out {v} end",
        f"run : x = {v} ; out x end",
    ]
    first = item["steps"][0]
    shortcuts.append(f"work : {first['name']} = calc ( {' '.join(digits(first['value']))} ) = "
                     f"{' '.join(digits(first['value']))} ; {item['target']} = calc ( {v} ) = {v} ; answer {v}")
    shortcuts.append(f"run : {first['name']} = {' '.join(digits(first['value']))} ; "
                     f"{item['target']} = {v} ; out {item['target']} end")
    for text in shortcuts:
        out = (text + " <eos>").split()
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b, (text, a, b)
        assert a[0] and not a[4], (text, a)


def _check_items(data, wrong=True, steps=2):
    return [i for i in _train(data) if i["task"] == "check" and i["answerable"]
            and (i["wrong_step"] is not None) == wrong and len(i["chain"]) == steps]


def test_check_items_come_in_pairs_that_differ_only_in_the_proposal(data):
    for split, items in data.items():
        pairs = {}
        for item in items:
            if item["task"] == "check" and item["answerable"]:
                assert item["pair"], item["id"]
                pairs.setdefault(item["pair"], []).append(item)
            else:
                assert item["pair"] is None, item["id"]  # unanswerable check items are single
        for pair in pairs.values():
            assert len(pair) == 2, (split, pair[0]["pair"])
            right, wrong = sorted(pair, key=lambda i: i["wrong_step"] is not None)
            assert right["wrong_step"] is None and wrong["wrong_step"] is not None
            a, b = right["prompt"], wrong["prompt"]
            assert a[: a.index("proposed")] == b[: b.index("proposed")] and a[a.index("ask"):] == b[b.index("ask"):]
            assert gen.canonical(right) == gen.canonical(wrong)


def test_check_items_are_still_about_three_in_ten(data):
    share = sum(i["task"] == "check" for i in data["train"]) / len(data["train"])
    assert 0.26 < share < 0.36, share


def _program_up_to_verdict(item):
    """A check item's rules-style answer up to and including `answer`: steps, show, the interpreter's reply."""
    tokens = gen.target_for(item, "rules")[0]
    return " ".join(tokens[: tokens.index("answer") + 1])


def test_fixed_check_answers_score_nothing_once_paired(data):
    from train.run import paired
    items = [i for i in data["dev_seen"] if i["task"] == "check" and i["answerable"]]
    assert items
    strategies = {
        "always ok, program": lambda i: "run : show end = answer ok",
        "always ok, worked": lambda i: "work : x = calc ( 1 ) = 1 ; answer ok",
        # the shortcut arm C found under the old format, kept as a fixed strategy: write the rules,
        # then blame a step whatever the proposal says, with the value the interpreter printed
        "copy rules, blame last step": lambda i: _program_up_to_verdict(i) + f" wrong {i['target']} "
                                                 + " ".join(digits(i["steps"][-1]["value"])),
        "copy rules, blame first step": lambda i: _program_up_to_verdict(i) + f" wrong {i['chain'][0]} "
                                                  + " ".join(digits(i["steps"][0]["value"])),
    }
    for label, make in strategies.items():
        outs = [(make(i) + " <eos>").split() for i in items]
        raw = [check1.grade(o, i) for o, i in zip(outs, items)]
        assert raw == [check2.grade(o, i) for o, i in zip(outs, items)]
        scored = paired(items, raw)
        assert sum(g[0] for g in scored) == 0, label
        if label.startswith("copy"):
            assert sum(g[4] for g in raw) > 0, label  # unpaired, the shortcut would have scored


def test_a_check_item_without_its_twin_gets_no_credit(data):
    from train.run import paired
    item = next(i for i in data["dev_seen"] if i["task"] == "check" and i["answerable"])
    target = gen.target_for(item, "worked")[0]
    alone = paired([item], [check1.grade(target, item)])
    assert alone[0][0] is False and alone[0][4] is False


def test_a_proposal_has_one_first_error_that_carries_forward(data):
    for item in [i for split in data.values() for i in split if i["task"] == "check"]:
        truth = [step["value"] for step in item["steps"]]
        shown = [value for _, value in item["proposed"]]
        assert [name for name, _ in item["proposed"]] == item["chain"]
        k = item["wrong_step"]
        if k is None:
            assert shown == truth
            continue
        assert shown[:k] == truth[:k] and shown[k] != truth[k]
        # later steps are worked out from the wrong value, by the stated rules
        env = dict(item["inputs"])
        for j, step in enumerate(item["steps"]):  # the item's own formulas, so renamed items count too
            env[step["name"]] = shown[j] if j <= k else evaluate(step["formula"], env)
            assert env[step["name"]] == shown[j]


def test_check_answers_that_should_not_score(data):
    item = _check_items(data)[0]
    k = item["wrong_step"]
    name, value = item["chain"][k], item["steps"][k]["value"]
    other = item["chain"][1 - k]
    v = " ".join(digits(value))
    program = _program_up_to_verdict(item)
    worked = gen.target_for(item, "worked")[0]
    cases = {
        # right verdict, fabricated working: correct but not grounded
        "fabricated": (f"work : fake = calc ( {v} ) = {v} ; answer wrong {name} {v}", True, False),
        "bare program": (f"run : {name} = {v} ; show end = {name} {v} ; answer wrong {name} {v}", True, False),
        "forged interpreter reply": (program.replace(f"{name} {v} ;", f"{name} {v} 1 ;", 1) + f" wrong {name} {v}",
                                     True, False),
        # wrong verdicts
        "says ok": (" ".join(worked[: worked.index("answer") + 1]) + " ok", False, False),
        "names the other step": (" ".join(worked[: worked.index("answer") + 1]) + f" wrong {other} "
                                 + " ".join(digits(item["steps"][1 - k]["value"])), False, False),
        "right step, proposed value": (" ".join(worked[: worked.index("answer") + 1]) + f" wrong {name} "
                                       + " ".join(digits(dict(item["proposed"])[name])), False, False),
        "program names a fact": (program + " wrong " + gen.BY_NAME[item["chain"][0]].others[0] + f" {v}",
                                 False, False),
        "program names the other step": (program + f" wrong {other} " + " ".join(digits(item["steps"][1 - k]["value"])),
                                         False, False),
        "program says ok": (program + " ok", False, False),
        "old program verdict": (program.split(" show end")[0] + f" out wrong {name} end", False, False),
    }
    for label, (text, correct, grounded) in cases.items():
        out = text.split() + ["<eos>"]
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b, (label, text, a, b)
        assert a[0] == correct and a[4] == grounded, (label, text, a)


def test_a_correct_proposal_is_answered_ok(data):
    item = _check_items(data, wrong=False)[0]
    for style in gen.STYLES:
        out = gen.target_for(item, style)[0]
        assert out[-3:-1] == ["answer", "ok"], " ".join(out)
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b and a[4]


def test_the_interpreter_shows_every_step_and_solve_programs_still_end_with_out():
    assert show_program("a = 1 ; b = a + 2 ; show end".split()) == [("a", 1), ("b", 3)]
    assert show_program("show end".split()) == []
    assert gen.interpreter_reply("a = 1 ; b = a + 2 ; show end".split(), {}) == "= a 1 ; b 3 ;".split()
    assert gen.interpreter_reply("a = zz ; show end".split(), {}) == ["=", "err"]
    for bad in ("a = 1 ; out ok end", "a = 1 ; out wrong a end", "a = 1 ; show ; b = 2 end",
                "a = 1 show end", "a = 1 ; show end end", ";  show end", "a = 1 ; show"):
        with pytest.raises(ExprError):
            show_program(bad.split())
    assert run_program("a = 4 ; out a + 1 end".split()) == 5
    for bad in ("a = 1 ; show end", "a = 1 ; out ok end", "a = 1 ; out wrong a end"):
        with pytest.raises(ExprError):
            run_program(bad.split())


def test_renamed_rules_compute_exactly_what_their_originals_compute():
    rng = random.Random(8)
    names = {v: k for k, v in gen.HELD_OUT_NAMES.items()}
    renamed = [t for t in gen.TEMPLATES if t.prof == gen.RENAMED_PROF]
    assert len(renamed) == 6
    for t in renamed:
        old = gen.BY_NAME[names[t.name]]
        assert [names.get(tok, tok) for tok in t.formula] == old.formula
        for _ in range(100):
            env = {t.slot: rng.randint(1, 99), **{o: rng.randint(2, 50) for o in t.others}}
            old_env = {names[k]: v for k, v in env.items()}
            fa = [t.slot if tok == "X" else tok for tok in t.formula]
            fb = [old.slot if tok == "X" else tok for tok in old.formula]
            assert evaluate(fa, env) == evaluate(fb, old_env)


def test_held_out_and_transfer_rules_never_appear_as_rules_or_answers_in_training(data):
    hidden = {t.name for t in gen.TEMPLATES if t.prof in gen.UNSEEN_PROFS + gen.TRANSFER_PROFS + [gen.RENAMED_PROF]}
    hidden_words = {w for t in gen.TEMPLATES if t.prof in gen.TRANSFER_PROFS + [gen.RENAMED_PROF]
                    for w in [t.name, t.slot] + t.others}
    for item in data["train"] + data["val"]:
        rules = item["prompt"][: item["prompt"].index("facts")]
        heads = {rules[i - 1] for i, tok in enumerate(rules) if tok == "is" and i}
        assert not (heads & hidden), item["id"]
        for style in gen.STYLES:
            assert not (set(gen.target_for(item, style)[0]) & hidden_words), (item["id"], style)


def test_diagnostic_exam_words_are_known_from_training(data):
    vocab = set(gen.vocabulary(data["train"]))
    for split in ("dev_renamed", "dev_transfer"):
        tokens = [tok for item in data[split] for tok in item["prompt"]]
        assert sum(tok in vocab for tok in tokens) / len(tokens) >= 0.95, split


def test_guessing_floors_are_measured_and_match_their_definition(data):
    from tasks import floors
    for split in ("val", "dev_seen", "dev_unseen", "dev_transfer"):
        f = floors.guessing_floor(data[split])
        assert 0 < f["grounded"] <= f["answer"] < 50, (split, f)
    checks = [i for i in data["dev_seen"] if i["task"] == "check" and i["answerable"]]
    assert floors.guessing_floor(checks) == {"grounded": 0.0, "answer": 0.0}  # pairs defeat always-ok


def test_mixed_name_and_value_spellings_of_the_rules_are_grounded(data):
    item = _solve_item(data)
    rules = gen.target_for(item, "rules")[0]
    numeric = gen.target_for(item, "numeric")[0]
    # The rules program with its first fact written as a number instead of a name.
    first_fact = gen.BY_NAME[item["chain"][0]].others[0]
    mixed = list(rules)
    spot = mixed.index(first_fact)
    mixed[spot:spot + 1] = digits(item["facts"][first_fact])
    for out in (rules, numeric, mixed):
        a, b = check1.grade(out, item), check2.grade(out, item)
        assert a == b and a[4], (" ".join(out), a, b)


def _two_rule_item(chain=("balance", "vat")):
    rng = random.Random(21)
    while True:
        item = gen.make_item(chain, "solve", rng, distract=False)
        if item["steps"][0]["value"] > 1:
            return item


def _both(out_text, item):
    out = (out_text + " <eos>").split()
    a, b = check1.grade(out, item), check2.grade(out, item)
    assert a == b, (out_text, a, b)
    return a


def test_an_unrelated_fact_with_the_same_value_is_not_the_required_input():
    item = _two_rule_item()
    first, second = item["steps"]
    # A fact that has nothing to do with the problem, given the first result's value.
    item["facts"]["desks"] = first["value"]
    rate = " ".join(digits(item["facts"]["rate"]))
    v = " ".join(digits(second["value"]))
    honest = f"run : balance = opening + income - expenses ; vat = balance * {rate} / 1 0 0 ; out vat end"
    swapped = f"run : balance = opening + income - expenses ; vat = desks * {rate} / 1 0 0 ; out vat end"
    assert _both(honest, item)[4]
    graded = _both(swapped, item)
    assert graded[3] and not graded[4], graded  # it runs and gives the right number, but uses the wrong input


def test_an_unrelated_fact_in_place_of_a_given_input_is_rejected():
    item = _two_rule_item()
    item["facts"]["vans"] = item["facts"]["income"]
    out = "run : balance = opening + vans - expenses ; vat = balance * rate / 1 0 0 ; out vat end"
    graded = _both(out, item)
    assert graded[3] and not graded[4], graded


def test_an_intermediate_result_can_be_written_as_its_value():
    item = _two_rule_item()
    first = " ".join(digits(item["steps"][0]["value"]))
    out = f"run : balance = opening + income - expenses ; vat = {first} * rate / 1 0 0 ; out vat end"
    assert _both(out, item)[4]


def test_a_repeated_input_may_be_spelled_differently_each_time_but_not_swapped():
    rng = random.Random(4)
    item = gen.make_item(("quote",), "solve", rng, distract=False)  # quote = base + base * margin / 100
    base = " ".join(digits(item["facts"]["base"]))
    assert _both(f"run : quote = base + {base} * margin / 1 0 0 ; out quote end", item)[4]
    assert _both(f"run : quote = {base} + base * margin / 1 0 0 ; out quote end", item)[4]
    item["facts"]["keys"] = item["facts"]["base"]
    graded = _both("run : quote = base + keys * margin / 1 0 0 ; out quote end", item)
    assert graded[3] and not graded[4], graded


def test_the_same_holds_for_worked_answers():
    item = _two_rule_item()
    first, second = item["steps"]
    f, v = " ".join(digits(first["value"])), " ".join(digits(second["value"]))
    o, i, e = (" ".join(digits(item["facts"][k])) for k in ("opening", "income", "expenses"))
    r = " ".join(digits(item["facts"]["rate"]))
    honest = f"work : balance = calc ( {o} + {i} - {e} ) = {f} ; vat = calc ( {f} * {r} / 1 0 0 ) = {v} ; answer {v}"
    reordered = f"work : balance = calc ( {i} + {o} - {e} ) = {f} ; vat = calc ( {f} * {r} / 1 0 0 ) = {v} ; answer {v}"
    assert _both(honest, item)[4]
    graded = _both(reordered, item)
    if item["facts"]["opening"] != item["facts"]["income"]:
        assert graded[3] and not graded[4], graded  # right arithmetic, not the rule as written


def test_every_pair_of_splits_shares_no_instance(data):
    keys = {split: {gen.canonical(i) for i in items} for split, items in data.items()}
    names = sorted(keys)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            shared = keys[names[x]] & keys[names[y]]
            assert not shared, (names[x], names[y], len(shared))
    for split, items in data.items():
        groups = {item["pair"] or item["id"] for item in items}
        assert len(keys[split]) == len(groups), split  # no repeats inside a split, apart from twins


def test_the_normal_data_builder_never_makes_a_final_exam():
    built = gen.build_all(seed=1, n_train=200, n_val=20, n_exam=20)
    assert not set(gen.EXAMS) & set(built)
    assert set(gen.DEV_EXAMS) <= set(built)


def test_final_exams_cannot_be_drawn_without_a_secret():
    built = gen.build_all(seed=1, n_train=200, n_val=20, n_exam=20)
    for bad in (None, "", "short"):
        with pytest.raises(ValueError):
            gen.build_final(1, 20, built, bad)


def test_a_different_secret_gives_unrelated_final_exams():
    """Guessing or omitting the owner's secret reveals nothing about the real final exams."""
    built = gen.build_all(seed=1, n_train=200, n_val=20, n_exam=40)
    real = gen.build_final(1, 40, built, TEST_SECRET)
    other = gen.build_final(1, 40, built, "x" * 40)
    for exam in gen.EXAMS:
        a = {gen.canonical(i) for i in real[exam]}
        b = {gen.canonical(i) for i in other[exam]}
        assert len(a & b) <= 2, (exam, len(a & b))  # only chance collisions in a small problem space
    again = gen.build_final(1, 40, built, TEST_SECRET)
    assert [i["prompt"] for i in again["unseen"]] == [i["prompt"] for i in real["unseen"]]


def test_only_the_exam_command_builds_final_exams():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    callers = [p.relative_to(root).as_posix() for d in ("tasks", "model", "train")
               for p in (root / d).rglob("*.py") if "build_final(" in p.read_text()]
    assert sorted(callers) == ["tasks/gen.py", "train/exam.py"], callers


OPS = ["+", "-", "*", "/"]


def _statements(program):
    """Split the tokens between `run :` and `out` into statements."""
    body = program[2: program.index("out")]
    parts, current = [], []
    for tok in body:
        if tok == ";":
            parts.append(current)
            current = []
        else:
            current.append(tok)
    return parts


def _rebuild(parts, tail):
    out = ["run", ":"]
    for part in parts:
        out += part + [";"]
    return out + tail


def _mutants(item, style, rng):
    """Changed programs whose groundedness is known from how they were made, not from a checker.

    Returns (tokens, should_be_grounded, kind). Only re-spelling an input as its
    value (or its name) keeps a program grounded; every other change breaks it.
    """
    program = gen.target_for(item, style)[0]
    parts, tail = _statements(program), program[program.index("out"):]
    facts = item["facts"]
    found = []
    k = rng.randrange(len(parts))
    expr = parts[k][2:]
    spots = [i for i, t in enumerate(expr) if t in OPS]
    if spots:
        i = rng.choice(spots)
        new = list(parts)
        swapped = list(expr)
        swapped[i] = rng.choice([o for o in OPS if o != expr[i]])
        new[k] = parts[k][:2] + swapped
        found.append((_rebuild(new, tail), False, "wrong operator"))
    new = list(parts)
    new[k] = parts[k] + ["+", "0"]
    found.append((_rebuild(new, tail), False, "extra operand"))
    names = [i for i, t in enumerate(expr) if t in facts or t in item["chain"]]
    if names:
        i = rng.choice(names)
        cut = list(expr)
        if i + 1 < len(cut) and cut[i + 1] in OPS:
            del cut[i:i + 2]
        elif i > 0 and cut[i - 1] in OPS:
            del cut[i - 1:i + 1]
        else:
            cut = None
        if cut:
            new = list(parts)
            new[k] = parts[k][:2] + cut
            found.append((_rebuild(new, tail), False, "missing operand"))
        # a same-valued fact that the rule does not name, used in its place
        value = facts.get(expr[i]) if expr[i] in facts else next(s["value"] for s in item["steps"] if s["name"] == expr[i])
        stranger = next(n for n in gen.EXTRA_NOUNS if n not in facts)
        facts2 = dict(facts, **{stranger: value})
        swapped = list(expr)
        swapped[i] = stranger
        new = list(parts)
        new[k] = parts[k][:2] + swapped
        found.append((_rebuild(new, tail), False, "unrelated same-valued name", facts2))
        if expr[i] in facts:
            spelled = list(expr)
            spelled[i:i + 1] = digits(facts[expr[i]])
            new = list(parts)
            new[k] = parts[k][:2] + spelled
            found.append((_rebuild(new, tail), True, "input written as its value"))
    if len(parts) > 1:
        later = parts[1][2:]
        refs = [i for i, t in enumerate(later) if t == item["chain"][0]]
        if refs:
            wrong = next(n for n in facts if n not in later)
            swapped = list(later)
            swapped[refs[0]] = wrong
            new = list(parts)
            new[1] = parts[1][:2] + swapped
            found.append((_rebuild(new, tail), False, "wrong intermediate variable"))
            spelled = list(later)
            spelled[refs[0]:refs[0] + 1] = digits(item["steps"][0]["value"])
            new = list(parts)
            new[1] = parts[1][:2] + spelled
            found.append((_rebuild(new, tail), True, "earlier result written as its value"))
    return [(f[0], f[1], f[2], f[3] if len(f) > 3 else facts) for f in found]


@pytest.mark.parametrize("style", ["rules", "numeric"])
def test_mutated_programs_are_judged_as_their_construction_says(data, style):
    """An oracle that does not use either checker: groundedness is known from how each mutant was made."""
    rng = random.Random(13)
    kinds = {}
    pick = lambda split: [i for i in data[split] if i["answerable"] and i["task"] == "solve"
                          and not i["random_names"]][:300]
    for item in pick("train") + pick("dev_harder"):  # one- and two-rule chains, and three-rule chains
        for tokens, expected, kind, facts in _mutants(item, style, rng):
            probe = dict(item, facts=facts)
            out = tokens + ["<eos>"]
            a, b = check1.grade(out, probe), check2.grade(out, probe)
            assert a == b, (kind, " ".join(out), a, b)
            assert a[4] == expected, (kind, " ".join(out), a)
            kinds[kind] = kinds.get(kind, 0) + 1
    expected_kinds = {"wrong operator", "extra operand", "missing operand", "unrelated same-valued name",
                      "wrong intermediate variable", "earlier result written as its value"}
    if style == "rules":  # numeric programs already write every fact as its value
        expected_kinds.add("input written as its value")
    assert set(kinds) == expected_kinds and min(kinds.values()) >= 50, kinds


def test_both_checkers_use_one_reserved_word_list():
    from tasks.expr import RESERVED
    assert RESERVED == check2.NOT_NAMES
    item = {"task": "solve", "facts": {}, "answer": "1", "chain": ["balance"], "proposed": None}
    for word in sorted(RESERVED):
        out = f"run : {word} = 1 ; out {word} end <eos>".split()
        assert check1.read_answer(out, item) == "error" == check2.read_answer(out, item), word
    out = "run : same = 1 ; out same end <eos>".split()
    assert check1.read_answer(out, item) == "1" == check2.read_answer(out, item)


def test_an_output_without_eos_is_not_an_answer(data):
    for item in _train(data)[:300]:
        for style in gen.STYLES:
            target = gen.target_for(item, style)[0]
            cut = target[: target.index("<eos>")]
            a, b = check1.grade(cut, item), check2.grade(cut, item)
            assert a == b and not a[0], (" ".join(cut), a)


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
        assert not a[3] and not a[4], (text, task, a)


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


# Pair validation fails closed (eighth review): every malformed structure gets no credit.

def _valid_pair(data):
    from train.run import pair_problems
    items = data["dev_seen"]
    assert pair_problems(items) == {}
    first = next(i for i in items if i["task"] == "check" and i["answerable"])
    right, wrong = sorted((i for i in items if i["pair"] == first["pair"]), key=lambda i: i["wrong_step"] is not None)
    return right, wrong


def _credit(items):
    """Pair-scored grounded credit when every item is answered with its own correct answer."""
    from train.run import paired
    grades = [check1.grade(gen.target_for(i, "worked")[0], i) for i in items]
    assert all(g[4] for g in grades)  # each answer is right on its own
    return [g[4] for g in paired(items, grades)]


def test_every_generated_split_has_valid_pairs(data):
    from train.run import pair_problems
    for split, items in data.items():
        assert pair_problems([i for i in items if not i["random_names"]]) == {}, split


def test_a_valid_pair_answered_correctly_keeps_its_credit(data):
    right, wrong = _valid_pair(data)
    assert _credit([right, wrong]) == [True, True]


def test_unanswerable_check_items_are_single_and_cannot_score_as_a_pair(data):
    from train.run import paired
    items = [i for split in data.values() for i in split if i["task"] == "check" and not i["answerable"]]
    assert items and all(i["pair"] is None for i in items)
    # The review's reproduction: one missing-input answer used for both copies of the problem.
    twin = dict(items[0], pair="x", wrong_step=0)
    single = dict(items[0], pair="x")
    outs = [(i["answer"] + " <eos>").split() for i in (single, twin)]
    assert [g[4] for g in paired([single, twin], [check1.grade(o, i) for o, i in zip(outs, (single, twin))])] == [False, False]


MALFORMED = {
    "pair id removed": lambda r, w: [dict(r, pair=None)],
    "twin missing": lambda r, w: [r],
    "right twin duplicated": lambda r, w: [r, copy.deepcopy(r)],
    "wrong twin duplicated": lambda r, w: [w, copy.deepcopy(w)],
    "three items share the id": lambda r, w: [r, w, copy.deepcopy(w)],
    "pair spans two splits": lambda r, w: [r, dict(w, split="val")],
    "a fact differs": lambda r, w: [r, dict(w, prompt=_change_fact(w["prompt"]))],
    "different problems": lambda r, w: [r, dict(w, inputs={k: v + 1 for k, v in w["inputs"].items()})],
    "wrong step mislabelled": lambda r, w: [r, dict(w, wrong_step=(w["wrong_step"] or 0) + 1)],
    "pair id on a solve item": lambda r, w: [r, w, dict(r, task="solve", id="extra")],
}


def _change_fact(prompt):
    prompt = list(prompt)
    k = prompt.index("facts") + 3  # first digit of the first fact
    prompt[k] = "9" if prompt[k] != "9" else "8"
    return prompt


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_malformed_pairs_get_no_credit(data, case):
    from train.run import pair_problems
    right, wrong = _valid_pair(data)
    items = MALFORMED[case](right, wrong)
    assert pair_problems(items), case
    from train.run import paired
    grades = [(True, False, i["answer"], True, True) for i in items]
    scored = paired(items, grades)
    checks = [g for i, g in zip(items, scored) if i["task"] == "check" or i.get("pair")]
    assert not any(g[0] or g[3] or g[4] for g in checks), case


# Ninth review: validation recomputes answers and binds stored fields to the prompt.

def _set_proposed(item, step, value):
    """A copy of a check item whose proposal shows `value` at `step`, in both the stored list and the prompt."""
    item = copy.deepcopy(item)
    item["proposed"][step][1] = value
    prompt = item["prompt"]
    head, tail = prompt[: prompt.index("proposed") + 2], prompt[prompt.index("ask"):]
    body = []
    for name, v in item["proposed"]:
        body += [name] + digits(v) + ["."]
    item["prompt"] = head + body + tail
    return item


def test_a_fabricated_right_proposal_is_rejected(data):
    # The review's reproduction: the "right" proposal gets a different wrong value at the
    # wrong step, in its stored list and its prompt, and the wrong twin's answer is changed
    # to name that fabricated value. Neither proposal is then correct.
    from train.run import pair_problems
    right, wrong = _valid_pair(data)
    k = wrong["wrong_step"]
    true_value = right["proposed"][k][1]
    fake = next(v for v in range(true_value + 1, true_value + 30) if v != wrong["proposed"][k][1])
    bad_right = _set_proposed(right, k, fake)
    bad_wrong = dict(wrong, answer=f"wrong {right['proposed'][k][0]} {fake}")
    problems = pair_problems([bad_right, bad_wrong])
    assert set(problems) == {0, 1}, problems
    assert _credit_given([bad_right, bad_wrong]) == [False, False]


def _credit_given(items):
    from train.run import paired
    return [g[4] for g in paired(items, [(True, False, i["answer"], True, True) for i in items])]


MISMATCHED = {
    "stored proposal changed, prompt not": lambda r, w: [dict(r, proposed=[[n, v + 1] for n, v in r["proposed"]]), w],
    "prompt proposal changed, stored not": lambda r, w: [dict(r, prompt=_set_proposed(r, 0, r["proposed"][0][1] + 1)["prompt"]), w],
    "stored facts changed, prompt not": lambda r, w: [dict(r, facts={k: v + 1 for k, v in r["facts"].items()}), w],
    "answer not the recomputed one": lambda r, w: [r, dict(w, answer="wrong " + w["chain"][0] + " 123456")],
}


@pytest.mark.parametrize("case", sorted(MISMATCHED))
def test_stored_fields_must_match_the_prompt(data, case):
    from train.run import pair_problems
    right, wrong = _valid_pair(data)
    items = MISMATCHED[case](right, wrong)
    assert pair_problems(items), case
    assert not any(_credit_given(items)), case


@pytest.mark.parametrize("bad_id", ["", 0, 7, False, ["p"]])
def test_pair_ids_must_be_none_or_a_nonempty_string(data, bad_id):
    from train.run import pair_problems
    single = next(i for i in data["dev_seen"] if i["task"] == "check" and not i["answerable"])
    assert pair_problems([single]) == {}
    item = dict(single, pair=bad_id)
    assert pair_problems([item]), bad_id
    assert _credit_given([item]) == [False]


def test_evaluation_stops_on_an_invalid_pair_before_any_model_work(data):
    from train.run import evaluate_items
    right, wrong = _valid_pair(data)
    with pytest.raises(RuntimeError, match="invalid check pairs"):
        evaluate_items(None, None, None, [right, copy.deepcopy(right)], cfg={"eval_batch": 8})


# Tenth review: the printed rules must be the item's own rules, for every item.

# Operation words of both rule forms (spec 20.3), each with a word that changes the rule.
_SWAP = {"minus": "plus", "plus": "minus", "times": "plus", "over": "times",
         "difference": "sum", "sum": "difference", "product": "sum", "quotient": "product"}


def _swap_operator(prompt, in_rule=None):
    """The prompt with the first operator of a rule line swapped (of rule `in_rule` if given)."""
    prompt = list(prompt)
    start = prompt.index(in_rule) if in_rule else 0
    k = next(j for j in range(start, prompt.index("facts")) if prompt[j] in _SWAP)
    prompt[k] = _SWAP[prompt[k]]
    return prompt


def _rules_end(prompt):
    return prompt.index("facts")


def _first_rule_name(p):
    return p[2]


def _operator_line_name(p):
    """Name of the rule line holding the first operator in the rules."""
    k = next(j for j in range(p.index("facts")) if p[j] in _SWAP)
    start = max(j for j in range(k) if p[j] == "." or j == 1) + 1
    return p[start]


# Each mutation returns (new prompt, the exact reason it must be rejected with).
# They are applied to items that print only their chain's rules, so the first
# rule line is always a chain rule.
RULE_MUTATIONS = {
    "operator changed": lambda p, item: (
        _swap_operator(p), f"printed rule for {_operator_line_name(p)} differs from the chain's rule"),
    "chain rule removed": lambda p, item: (
        p[:2] + p[p.index(".") + 1:], "printed rules do not include every rule of the chain"),
    "chain rule repeated": lambda p, item: (
        p[:_rules_end(p)] + p[2: p.index(".") + 1] + p[_rules_end(p):], "printed rules are malformed or repeated"),
    "rule line without is": lambda p, item: (
        p[:_rules_end(p)] + [item["chain"][0], "1", "plus", "1", "."] + p[_rules_end(p):],
        "printed rules are malformed or repeated"),
    "rule line without a final full stop": lambda p, item: (
        p[:_rules_end(p)] + ["zork", "is", "1"] + p[_rules_end(p):], "printed rules are malformed or repeated"),
    "unknown rule added": lambda p, item: (
        p[:_rules_end(p)] + ["zork", "is", "1", "plus", "1", "."] + p[_rules_end(p):],
        "printed rule zork is not a known rule in its standard form"),
    "rule in the other form": lambda p, item: (
        _in_other_form(p, item), f"printed rule for {item['chain'][0]} differs from the chain's rule"),
    "known rule added in a changed form": lambda p, item: (
        p[:_rules_end(p)] + _changed_spare(item) + p[_rules_end(p):],
        f"printed rule {_changed_spare(item)[0]} is not a known rule in its standard form"),
}


def _changed_spare(item):
    t = next(t for t in gen.TEMPLATES if t.name not in item["chain"] and t.name not in item["prompt"])
    formula = [t.slot if tok == "X" else tok for tok in t.formula]
    return gen.render_rule(t.name, formula, item["form"]) + ["plus", "1", "."]


def _in_other_form(p, item):
    """The prompt with the first chain rule written in the item's other rule form."""
    other = next(f for f in gen.FORMS if f != item["form"])
    name, formula = gen.instantiate(item["chain"])[0]
    starts = [2] + [j + 1 for j in range(2, p.index("facts")) if p[j] == "."]
    start = next(j for j in starts if p[j] == name and p[j + 1] == "is")
    end = p.index(".", start)
    return p[:start] + gen.render_rule(name, formula, other) + p[end:]


def test_a_rule_changed_identically_in_both_twins_is_rejected(data):
    # The review's reproduction: both prompts get the same changed rule; facts,
    # proposals, chain and answers are left as they were.
    from train.run import pair_problems
    right, wrong = _valid_pair(data)
    items = [dict(i, prompt=_swap_operator(i["prompt"])) for i in (right, wrong)]
    assert _around_proposal_equal(items)
    assert set(pair_problems(items)) == {0, 1}
    assert all(r.startswith("printed rule for ") for r in pair_problems(items).values())
    assert _credit_given(items) == [False, False]


def _around_proposal_equal(items):
    from train.run import _around_proposal
    return _around_proposal(items[0]) == _around_proposal(items[1])


@pytest.mark.parametrize("case", sorted(RULE_MUTATIONS))
@pytest.mark.parametrize("task", ["solve", "plan", "unanswerable"])
def test_every_item_must_print_its_own_rules(data, case, task):
    from train.run import pair_problems
    pick = (lambda i: not i["answerable"]) if task == "unanswerable" else (lambda i: i["task"] == task and i["answerable"])
    item = next(i for i in data["dev_seen"]
                if pick(i) and i["pair"] is None and sorted(_names_printed(i)) == sorted(i["chain"]))
    assert pair_problems([item]) == {}
    prompt, reason = RULE_MUTATIONS[case](item["prompt"], item)
    bad = dict(item, prompt=prompt)
    assert set(pair_problems([bad]).values()) == {reason}, (case, task)
    assert _credit_given([bad]) == [False], (case, task)


def _reason(items):
    from train.run import pair_problems
    return set(pair_problems(items).values())


def _unpaired_with_distractor(data):
    """An unpaired, valid item that prints one rule outside its chain, with an operator in it."""
    for split in data.values():
        for item in split:
            spare = [n for n in _names_printed(item) if n not in item["chain"]]
            if item["pair"] is None and spare and _has_operator(item, spare[0]):
                assert _reason([item]) == set()
                return item, spare[0]
    raise AssertionError("no unpaired item with a distractor that has an operator")


def test_a_changed_distractor_rule_is_rejected(data):
    item, spare = _unpaired_with_distractor(data)
    bad = dict(item, prompt=_swap_operator(item["prompt"], in_rule=spare))
    assert bad["prompt"][: bad["prompt"].index(spare)] == item["prompt"][: item["prompt"].index(spare)]
    assert _reason([bad]) == {f"printed rule {spare} is not a known rule in its standard form"}


def test_two_standard_extra_rules_are_rejected(data):
    item, spare = _unpaired_with_distractor(data)
    printed = set(_names_printed(item))
    t = next(t for t in gen.TEMPLATES if t.name not in printed and t.name not in item["chain"])
    line = gen.render_rule(t.name, [t.slot if tok == "X" else tok for tok in t.formula], item["form"]) + ["."]
    p = item["prompt"]
    bad = dict(item, prompt=p[: p.index("facts")] + line + p[p.index("facts"):])
    assert _reason([bad]) == {"more than one rule outside the chain is printed"}


def _names_printed(item):
    p = item["prompt"]
    body = p[2: p.index("facts")]
    return [body[k - 1] for k, tok in enumerate(body) if tok == "is"]


def _has_operator(item, name):
    p = item["prompt"]
    k = p.index(name)
    return any(tok in _SWAP for tok in p[k: p.index(".", k)])


# Redesign (spec 20): rule forms, random training names, the vocabulary.

def _rule_formula(t):
    return [t.slot if tok == "X" else tok for tok in t.formula]


@pytest.mark.parametrize("form", gen.FORMS)
def test_every_rule_reads_back_exactly_in_both_forms_by_both_readers(form):
    for t in gen.TEMPLATES:
        formula = _rule_formula(t)
        line = gen.render_rule(t.name, formula, form)
        assert line[:2] == [t.name, "is"] and not ({"=", "+", "-", "*", "/", "(", ")"} & set(line))
        assert gen.infix(gen.formula_tree(formula)) == formula  # the generator's own round trip
        item = {"prompt": ["rules", ":"] + line + [".", "facts", ":", "ask", ":", t.name, "?", "=>"]}
        assert check2._prompt_rules(item) == {t.name: formula}, (t.name, form)  # checker 2's own parser


def test_the_reordered_form_puts_every_operation_before_its_inputs():
    t = gen.BY_NAME["vat"]
    assert gen.render_rule("vat", _rule_formula(t), "reordered") == \
        "vat is quotient of product of sales and rate and 1 0 0".split()
    t = gen.BY_NAME["reorder"]
    assert gen.render_rule("reorder", _rule_formula(t), "reordered") == \
        "reorder is if stock below goal then difference of goal and stock otherwise 0".split()
    assert gen.render_rule("reorder", _rule_formula(t), "words") == \
        "reorder is goal minus stock if stock below goal else 0".split()


def test_both_forms_appear_in_every_split_and_twins_share_theirs(data):
    for split, items in data.items():
        forms = {i["form"] for i in items}
        assert forms == set(gen.FORMS), split
        share = sum(i["form"] == "reordered" for i in items) / len(items)
        assert 0.35 < share < 0.65, (split, share)
        pairs = {}
        for item in items:
            if item["pair"]:
                pairs.setdefault(item["pair"], set()).add(item["form"])
        assert all(len(f) == 1 for f in pairs.values()), split


def test_a_misread_reordered_rule_gives_no_formula_to_match():
    item = {"prompt": "rules : vat is quotient of product of sales and rate 1 0 0 . facts : ask : vat ? =>".split()}
    assert check2._prompt_rules(item) == {}


def test_random_names_are_only_in_training_and_cover_about_half_of_it(data):
    share = sum(i["random_names"] for i in data["train"]) / len(data["train"])
    assert abs(share - gen.RANDOM_NAME_SHARE) < 0.05, share
    for split, items in data.items():
        if split != "train":
            assert not any(i["random_names"] for i in items), split


def test_the_name_pool_shares_nothing_with_professions_held_out_names_or_the_grammar():
    pool = set(gen.NAME_POOL)
    assert len(pool) == gen.NAME_POOL_SIZE
    profession = {w for t in gen.TEMPLATES for w in [t.name, t.slot, *t.others]}
    assert not pool & (profession | set(gen.HELD_OUT_NAMES.values()) | set(gen.EXTRA_NOUNS) | gen.GRAMMAR_WORDS)
    from tasks.expr import is_name
    assert all(is_name(w) for w in pool)


def test_a_renamed_item_is_its_original_under_other_names(data):
    rng = random.Random(21)
    originals = [i for i in data["val"]][:200]
    for item in originals:
        names = gen.item_names(item)
        mapping = dict(zip(names, rng.sample(gen.NAME_POOL, len(names))))
        renamed = gen.rename_item(item, mapping)
        m = lambda toks: [mapping.get(t, t) for t in toks]
        assert renamed["prompt"] == m(item["prompt"])
        assert not set(names) & set(renamed["prompt"])  # every name was replaced
        for style in gen.STYLES:
            tokens, mask = gen.target_for(item, style)
            assert gen.target_for(renamed, style) == (m(tokens), mask), (item["id"], style)
        assert gen.canonical(renamed) == gen.canonical(item)


def test_renamed_training_items_keep_their_own_arithmetic(data):
    for item in [i for i in data["train"] if i["random_names"]][:600]:
        env = dict(item["inputs"])
        for step in item["steps"]:
            env[step["name"]] = evaluate(step["formula"], env)
            assert env[step["name"]] == step["value"]
        assert set(gen.item_names(item)) == set()  # no real name is left
        if item["task"] == "check" and item["answerable"]:
            assert [n for n, _ in item["proposed"]] == item["chain"]


def test_the_vocabulary_holds_every_name_whether_or_not_training_shows_it(data):
    vocab = set(gen.vocabulary(data["train"][:5]))
    names = {w for t in gen.TEMPLATES for w in [t.name, t.slot, *t.others]}
    assert names | set(gen.NAME_POOL) | set(gen.FORM_WORDS) | {"show"} <= vocab
    full = set(gen.vocabulary(data["train"]))
    for split, items in data.items():
        for item in items:
            assert set(item["prompt"]) <= full, (split, item["id"])
            for style in gen.STYLES:
                assert set(gen.target_for(item, style)[0]) <= full, (split, item["id"], style)


# --- EXP-002a: decoy rule lines in training prompts ---

def _decoy_data():
    return gen.build_all(0, 400, 20, 20), gen.build_all(0, 400, 20, 20, decoy_lines=2)


def test_decoys_change_only_training_prompts():
    plain, wide = _decoy_data()
    assert all(plain[k] == wide[k] for k in plain if k != "train")
    for a, b in zip(plain["train"], wide["train"]):
        assert gen.canonical(a) == gen.canonical(b)
        assert {k: v for k, v in a.items() if k != "prompt"} == {k: v for k, v in b.items() if k not in ("prompt", "decoys")}
        for style in gen.STYLES:
            assert gen.target_for(a, style) == gen.target_for(b, style)
        # The original prompt survives, in order, with only whole rule lines inserted.
        cut_a, cut_b = a["prompt"].index("facts"), b["prompt"].index("facts")
        assert a["prompt"][cut_a:] == b["prompt"][cut_b:]
        lines = lambda p: [tuple(l.split()) for l in " ".join(p[2:p.index("facts")]).split(" .") if l.strip()]
        old, new = lines(a["prompt"]), lines(b["prompt"])
        assert len(new) - len(old) == b.get("decoys", 0) and all(line in new for line in old)
        it = iter(new)
        assert all(line in it for line in old)  # same relative order


def _decoy_rule_lines(prompt):
    """The prompt's rule lines, in order, as tuples of tokens (without the closing ".")."""
    lines, current = [], []
    for tok in prompt[2:prompt.index("facts")]:
        if tok == ".":
            lines.append(tuple(current))
            current = []
        else:
            current.append(tok)
    assert not current
    return lines


def _inserted(old, new):
    """The lines of `new` that are not the original lines, matching the originals in order."""
    rest, i = [], 0
    for line in new:
        if i < len(old) and line == old[i]:
            i += 1
        else:
            rest.append(line)
    assert i == len(old), "an original rule line was lost or reordered"
    return rest


# Tokens a rendered rule may hold that are not names: grammar, operations, symbols and constants.
NON_NAMES = set(gen.FORM_WORDS) | set(gen.SYMBOL_WORDS) | set(gen.OPERATION_WORDS) | {"0", "1", "is"}


def test_decoys_never_print_a_real_rule_name_or_reuse_a_name_in_the_prompt():
    plain, wide = _decoy_data()
    real = set(gen.all_nouns())
    pool = set(gen.NAME_POOL)
    counts = {0: 0, 1: 0, 2: 0}
    for a, b in zip(plain["train"], wide["train"]):
        decoys = _inserted(_decoy_rule_lines(a["prompt"]), _decoy_rule_lines(b["prompt"]))
        counts[len(decoys)] += 1
        assert len(decoys) == b.get("decoys", 0)
        names = [tok for line in decoys for tok in line if tok not in NON_NAMES]
        assert all(line[1] == "is" for line in decoys)  # every decoy is a whole rule: NAME is ...
        assert set(names) <= pool, set(names) - pool
        assert not set(names) & real
        assert not set(names) & set(a["prompt"])
        assert not set(names) & set(gen.item_names(a))
        # Within one decoy a name may appear more than once (the defined name never does);
        # across decoys of one prompt no name is shared.
        per_line = [set(tok for tok in line if tok not in NON_NAMES) for line in decoys]
        assert sum(len(x) for x in per_line) == len(set().union(*per_line)) if per_line else True
    assert all(v > 50 for v in counts.values()), counts


def test_check_twins_get_the_same_decoys_and_off_means_unchanged():
    _, wide = _decoy_data()
    pairs = {}
    for item in wide["train"]:
        if item["pair"]:
            pairs.setdefault(item["pair"], []).append(item)
    assert pairs
    for a, b in pairs.values():
        strip = lambda p: p[:p.index("facts")]
        assert strip(a["prompt"]) == strip(b["prompt"])
    assert gen.build_all(0, 400, 20, 20, decoy_lines=0) == gen.build_all(0, 400, 20, 20)


def test_decoy_vocabulary_is_unchanged():
    plain, wide = _decoy_data()
    assert gen.vocabulary(plain["train"]) == gen.vocabulary(wide["train"])


def _share_data():
    return gen.build_all(0, 400, 20, 20), gen.build_all(0, 400, 20, 20, random_name_share=1.0)


def test_the_default_random_name_share_leaves_the_data_unchanged():
    assert gen.build_all(0, 400, 20, 20, random_name_share=gen.RANDOM_NAME_SHARE) == gen.build_all(0, 400, 20, 20)


def test_random_name_share_one_renames_every_training_item_and_only_the_names():
    base, every = _share_data()
    assert all(i["random_names"] for i in every["train"])
    assert len(every["train"]) == len(base["train"])
    for a, b in zip(base["train"], every["train"]):
        # The same problems in the same order: the instance a renamed item records is the original's.
        assert b["instance"] == gen.canonical(a)
        assert (b["id"], b["pair"], b["task"], b["form"], b["answerable"]) == \
            (a["id"], a["pair"], a["task"], a["form"], a["answerable"])
        assert len(b["prompt"]) == len(a["prompt"])
        assert [s["value"] for s in b["steps"]] == [s["value"] for s in a["steps"]]
    for split in base:
        if split != "train":
            assert every[split] == base[split], split


def test_random_name_share_one_keeps_the_vocabulary():
    base, every = _share_data()
    assert gen.vocabulary(base["train"]) == gen.vocabulary(every["train"])


def test_the_data_reads_the_random_name_share_from_the_config():
    from train.common import Data
    cfg = {"data_seed": 0, "n_train": 400, "n_val": 20, "n_exam": 20}
    assert Data(cfg).splits == gen.build_all(0, 400, 20, 20)
    assert Data(dict(cfg, random_name_share=1.0)).splits == _share_data()[1]
