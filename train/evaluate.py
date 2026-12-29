"""Generation and scoring. Part of the evaluation fingerprint (spec 20.7): a
change here changes scores, not trained weights, so finished runs are scored
again with `python -m train.run --rescore` instead of being retrained.
"""
import time

import torch
import torch.nn.functional as F

from tasks import check1, check2, floors, gen
from tasks.expr import ExprError, digits, evaluate
from train import common
from train.common import encode_example, new_arm, pad
from train.records import git_commit, git_dirty


def log_probs(arm, core, tokens, weights):
    """Test-time log-probabilities of an arm, for a batch.

    A routed arm (A, B) mixes its modules' probabilities by the router's weights
    for each item: log sum_k w_k p_k, computed stably. The weights have one row
    per item and one column per module, and come from the prompt alone.
    """
    if getattr(arm, "router", None) is None:
        return arm.logits(core, tokens, 0)
    feats = core.features(tokens)
    stacked = torch.stack([m(feats, tokens) for m in arm.mods], dim=1)  # items, modules, time, vocab
    logw = torch.log(weights.clamp_min(1e-30))[:, :, None, None]
    return torch.logsumexp(logw + stacked, dim=1)


def calc_reply(generated, facts):
    """If the last token closes a calc call, return the tokens the tool writes back."""
    depth = 0
    for i in range(len(generated) - 1, -1, -1):
        if generated[i] == ")":
            depth += 1
        elif generated[i] == "(":
            depth -= 1
            if depth == 0:
                if i > 0 and generated[i - 1] == "calc":
                    try:
                        return ["="] + digits(evaluate(generated[i + 1:-1], facts))
                    except ExprError:
                        return ["=", "err"]
                return None
    return None


@torch.no_grad()
def route_weights(arm, core, data, items, batch):
    """Router mixture weights per item, from the prompt alone.

    The same policy is used on every exam: the exam's name, the profession and
    the task type are never looked at. Single-module arms get weight 1.
    """
    if arm.router is None:
        return torch.ones(len(items), 1)
    out = []
    for start in range(0, len(items), batch):
        rows = [data.ids(i["prompt"]) for i in items[start:start + batch]]
        feats = core.features(pad(rows))
        logits = arm.route_logits(feats, torch.tensor([len(r) for r in rows]))
        out.append(torch.softmax(logits, -1))
    return torch.cat(out)


def router_accuracy(arm, weights, items):
    """Share of items whose top route is the gold one, where a gold route exists."""
    if arm.router is None:
        return None
    pairs = [(int(w.argmax()), arm.routes.index(i[arm.route_field]))
             for w, i in zip(weights, items) if i[arm.route_field] in arm.routes]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


@torch.no_grad()
def generate(arm, core, data, items, weights, cfg):
    """Greedy decoding with the tools in the loop. Returns token lists and tool-call counts.

    The calc tool answers `calc ( EXPR )`. The interpreter answers a check
    program's `show end` with every step's value (spec 20.2). Both replies are
    written into the output by the tool, not by the model, and count as calls.
    """
    outputs, calls = [None] * len(items), [0] * len(items)
    eos = data.stoi[gen.EOS]
    binds = getattr(arm, "binds", False)
    digit_ids = torch.tensor([data.stoi[d] for d in "0123456789"])
    for start in range(0, len(items), cfg["eval_batch"]):
        chunk = list(range(start, min(start + cfg["eval_batch"], len(items))))
        seqs = [data.ids(items[i]["prompt"]) for i in chunk]
        plens = [len(s) for s in seqs]
        forced = [[] for _ in chunk]
        live = [len(s) < cfg["max_len"] for s in seqs]
        nodigit = [False] * len(chunk)
        for _ in range(cfg["max_new"]):
            if not any(live):
                break
            active = [k for k in range(len(chunk)) if live[k]]
            x = pad([seqs[k] for k in active])
            if binds:
                logits, h = arm.mods[0](core.features(x), x, hidden=True)
            else:
                logits = log_probs(arm, core, x, weights[[chunk[k] for k in active]])
            for row, k in enumerate(active):
                if forced[k]:
                    token = forced[k].pop(0)
                elif binds:
                    scores = logits[row, len(seqs[k]) - 1].clone()
                    if nodigit[k]:
                        scores[digit_ids] = float("-inf")
                    nodigit[k] = False
                    token = int(scores.argmax())
                    words = [data.itos[t] for t in seqs[k]]
                    if _starts_operand(words, data.itos[token]):
                        value = _bind_choice(arm, h[row], words, plens[k])
                        if value is not None:
                            token, *forced[k] = data.ids(value)
                            nodigit[k] = True  # the next free choice may not extend the copied number
                else:
                    token = int(logits[row, len(seqs[k]) - 1].argmax())
                seqs[k].append(token)
                word = data.itos[token]
                if token == eos or len(seqs[k]) >= cfg["max_len"]:
                    live[k] = False
                elif word == ")" and not forced[k]:
                    made = [data.itos[t] for t in seqs[k][plens[k]:]]
                    reply = calc_reply(made, items[chunk[k]]["facts"])
                    if reply:
                        forced[k] = data.ids(reply)
                        calls[chunk[k]] += 1
                elif word == "end" and not forced[k]:
                    made = [data.itos[t] for t in seqs[k][plens[k]:]]
                    if made[:2] == ["run", ":"] and made[-2:] == ["show", "end"] and made.count("end") == 1:
                        forced[k] = data.ids(gen.interpreter_reply(made[2:], items[chunk[k]]["facts"]))
                        calls[chunk[k]] += 1
        for k, index in enumerate(chunk):
            outputs[index] = [data.itos[t] for t in seqs[k][plens[k]:]]
    return outputs, calls


def _inside_calc(words):
    """Whether the last token is inside an open `calc ( ... )`."""
    depth = 0
    for i in range(len(words) - 1, -1, -1):
        w = words[i]
        if w == ")":
            depth += 1
        elif w == "(":
            if depth:
                depth -= 1
            elif i > 0 and words[i - 1] == "calc":
                return True
        elif w in ("=", ";", ":"):
            return False
    return False


def _starts_operand(words, nxt):
    """Whether the next token `nxt` would start a number inside `calc ( ... )`."""
    if not _inside_calc(words):
        return False
    prev = words[-1]
    unary_prev = prev == "-" and len(words) > 1 and words[-2] in common.UNARY_BEFORE
    if nxt.isdigit():
        return not prev.isdigit() and not unary_prev
    return nxt == "-" and prev in common.UNARY_BEFORE


def _bind_choice(arm, h, words, plen):
    """The bind head's choice for the next operand: the value tokens to copy, or None (the module
    writes it). Candidates: the facts' names in the prompt and the steps worked so far."""
    slots = dict(common.fact_slots(words[:plen]) + common.step_slots(words, plen))
    col = len(words) - 1
    mask = torch.zeros(1, h.shape[0], dtype=torch.bool)
    mask[0, [p for p in slots if p < col]] = True
    pick = int(arm.mods[0].bind(h[None], torch.tensor([0]), torch.tensor([col]), mask)[0].argmax())
    return slots.get(pick)


def _pct(part, whole):
    return round(100 * part / whole, 2) if whole else None


def _around_proposal(item):
    """The prompt without its proposed solution."""
    prompt = item["prompt"]
    return prompt[: prompt.index("proposed")], prompt[prompt.index("ask"):]


def _shown_facts(item):
    """The facts as the prompt shows them: {name: value}."""
    prompt = item["prompt"]
    body = prompt[prompt.index("facts") + 2: prompt.index("proposed" if "proposed" in prompt else "ask")]
    facts, name, number = {}, None, ""
    for token in body:
        if token == ".":
            facts[name] = int(number)
            name, number = None, ""
        elif name is None:
            name = token
        else:
            number += token
    return facts


def _printed_rules(item):
    """The rule lines as the prompt prints them: [(name, [formula tokens])]."""
    prompt = item["prompt"]
    body, lines, line = prompt[prompt.index(":") + 1: prompt.index("facts")], [], []
    for token in body:
        if token == ".":
            lines.append((line[0], line[2:]) if len(line) > 2 and line[1] == "is" else (None, line))
            line = []
        else:
            line.append(token)
    if line:
        lines.append((None, line))
    return lines


def _rule_problem(item):
    """Why an item's printed rules are not its chain's rules, or None if they are.

    The prompt must print each rule of the chain once, exactly as the
    generator renders it in the item's rule form, and at most one other rule:
    a known template in its own standard form, rendered the same way.
    """
    if item.get("form") not in gen.FORMS:
        return "item has no known rule form"
    expected = {name: gen.render_rule(name, formula, item["form"])[2:]
                for name, formula in gen.instantiate(item["chain"])}
    printed = _printed_rules(item)
    names = [name for name, _ in printed]
    if None in names or len(set(names)) != len(names):
        return "printed rules are malformed or repeated"
    extra = [(n, f) for n, f in printed if n not in expected]
    if sorted(n for n, _ in printed if n in expected) != sorted(expected):
        return "printed rules do not include every rule of the chain"
    for name, formula in printed:
        if name in expected and formula != expected[name]:
            return f"printed rule for {name} differs from the chain's rule"
    if len(extra) > 1:
        return "more than one rule outside the chain is printed"
    for name, formula in extra:
        t = gen.BY_NAME.get(name)
        if t is None or formula != gen.render_rule(name, [t.slot if tok == "X" else tok for tok in t.formula],
                                                   item["form"])[2:]:
            return f"printed rule {name} is not a known rule in its standard form"
    return None


def _pair_problem(a, b):
    """Why items a and b are not a valid check pair, or None if they are.

    A valid pair is the same problem twice, in the same split, once with an
    entirely right proposal answered `ok` and once with the first wrong step
    named, with its value taken from the right proposal. Each member's answer
    is recomputed from its own prompt by checker 2, and its stored proposal
    and facts must be the ones its prompt shows, so a fabricated proposal or
    answer is caught even when both members are changed together.
    """
    for item in (a, b):
        if item["task"] != "check" or not item["answerable"]:
            return "pair member is not an answerable check item"
    for item in (a, b):
        if [tuple(x) for x in item["proposed"]] != check2._proposal(item):
            return "stored proposal differs from the one the prompt shows"
        if item["facts"] != _shown_facts(item):
            return "stored facts differ from the ones the prompt shows"
        if check2.truth(item) != item["answer"]:
            return "answer is not the one recomputed from the prompt"
    if a["split"] != b["split"]:
        return "pair spans two splits"
    if gen.canonical(a) != gen.canonical(b) or a["chain"] != b["chain"] or a["dropped"] != b["dropped"]:
        return "pair members are different problems"
    if _around_proposal(a) != _around_proposal(b):
        return "pair members differ outside the proposal"
    rights = [i for i in (a, b) if i["wrong_step"] is None]
    if len(rights) != 1:
        return "pair needs exactly one entirely right proposal"
    right = rights[0]
    wrong = b if right is a else a
    if right["answer"] != "ok":
        return "right proposal is not answered ok"
    names = [n for n, _ in right["proposed"]]
    if names != [n for n, _ in wrong["proposed"]] or names != right["chain"]:
        return "proposals do not follow the chain"
    differ = [k for k, (x, y) in enumerate(zip(right["proposed"], wrong["proposed"])) if x != y]
    if not differ or differ[0] != wrong["wrong_step"]:
        return "wrong proposal's first error is not its recorded wrong step"
    name, value = right["proposed"][differ[0]]
    if wrong["answer"] != f"wrong {name} {value}":
        return "wrong proposal's answer does not name its first error"
    return None


def pair_problems(items):
    """Map the index of every item whose pair structure is invalid to the reason.

    Every item's printed rules must be its chain's rules (_rule_problem).
    Every answerable check item must belong to exactly one valid pair within
    `items`; no other item may carry a pair id.
    """
    by_pair = {}
    for index, item in enumerate(items):
        if isinstance(item.get("pair"), str) and item["pair"]:
            by_pair.setdefault(item["pair"], []).append(index)
    problems = {}
    for index, item in enumerate(items):
        reason = _rule_problem(item)
        if reason:
            problems[index] = reason
            continue
        is_check = item["task"] == "check" and item["answerable"]
        pair = item.get("pair")
        if pair is not None and (not isinstance(pair, str) or not pair):
            problems[index] = f"pair id must be None or a non-empty string, not {pair!r}"
            continue
        if pair is None:
            if is_check:
                problems[index] = "answerable check item without a pair id"
            continue
        members = by_pair[pair]
        if len(members) != 2:
            problems[index] = f"pair id shared by {len(members)} items, not 2"
            continue
        other = items[members[0] if members[1] == index else members[1]]
        reason = _pair_problem(item, other)
        if reason:
            problems[index] = reason
    return problems


def check_pairs(items):
    """Stop if any item's pair structure is invalid (pair_problems)."""
    problems = pair_problems(items)
    if problems:
        index, reason = next(iter(problems.items()))
        raise RuntimeError(f"invalid check pairs, e.g. {items[index]['id']}: {reason} ({len(problems)} items)")


def paired(items, grades):
    """Apply pair scoring to check items (spec 19.1).

    An answerable check item keeps its credit only if its twin, the same
    problem with the other proposal, is also answered correctly at the same
    level. It fails closed: any item whose pair structure is invalid
    (pair_problems) gets no credit. Other items are unchanged.
    Each grade is (correct, declined, answer, consistent, grounded).
    """
    problems = pair_problems(items)
    index_of = {}
    for index, item in enumerate(items):
        if index not in problems and item.get("pair") is not None:
            index_of.setdefault(item["pair"], []).append(index)
    out = list(grades)
    for index, item in enumerate(items):
        if item.get("pair") is None and index not in problems:
            continue
        correct, declined, answer, consistent, grounded = grades[index]
        if index in problems:
            correct = consistent = grounded = False
        else:
            other = grades[next(j for j in index_of[item["pair"]] if j != index)]
            correct, consistent, grounded = correct and other[0], consistent and other[3], grounded and other[4]
        out[index] = (correct, declined, answer, consistent, grounded)
    return out


def evaluate_items(arm, core, data, items, cfg):
    """Score items with checker 1 and re-verify every twentieth with checker 2.

    score is the grounded score: correct answer from reasoning that follows the
    problem's rules. consistent_score and answer_score are reported beside it.
    A confident error is a wrong answer given without declining.
    """
    check_pairs(items)  # before any model work
    began = time.perf_counter()
    weights = route_weights(arm, core, data, items, cfg["eval_batch"])
    outputs, calls = generate(arm, core, data, items, weights, cfg)
    seconds = time.perf_counter() - began
    stats = {"n": len(items), "grounded": 0, "consistent": 0, "answer_correct": 0, "unanswerable": 0,
             "declined_right": 0, "wrongly_declined": 0, "confident_errors": 0, "second_checked": 0}
    groups = {}
    grades = []
    for index, (item, out) in enumerate(zip(items, outputs)):
        graded = check1.grade(out, item)
        if index % 20 == 0:
            again = check2.grade(out, item)
            stats["second_checked"] += 1
            if graded != again:
                raise RuntimeError(f"checkers disagree on {item['id']}: {graded} vs {again}")
        grades.append(graded)
    grades = paired(items, grades)
    for item, out, graded in zip(items, outputs, grades):
        ok, declined, answer, consistent, grounded = graded
        stats["grounded"] += grounded
        stats["consistent"] += consistent
        stats["answer_correct"] += ok
        if not item["answerable"]:
            stats["unanswerable"] += 1
            stats["declined_right"] += ok
        elif declined:
            stats["wrongly_declined"] += 1
        if not ok and not declined:
            stats["confident_errors"] += 1
        for key in ("task:" + ("unanswerable" if not item["answerable"] else item["task"]),
                    "structure:" + str(item.get("structure")), "form:" + str(item.get("form"))):
            hit = groups.setdefault(key, [0, 0])
            hit[0] += grounded
            hit[1] += 1
    n = stats["n"]
    accuracy = router_accuracy(arm, weights, items)
    stats.update({
        "score": _pct(stats["grounded"], n),
        "consistent_score": _pct(stats["consistent"], n),
        "answer_score": _pct(stats["answer_correct"], n),
        "confident_error_rate": _pct(stats["confident_errors"], n),
        "groups": {k: {"grounded": v[0], "n": v[1], "score": _pct(*v)} for k, v in sorted(groups.items())},
        # The primary metric uses the reordered rule form only (spec 20.3).
        "score_by_form": {f: _pct(*groups.get("form:" + f, [0, 0])) for f in gen.FORMS},
        "tokens_per_answer": round(sum(len(o) for o in outputs) / n, 2),
        "tool_calls_per_answer": round(sum(calls) / n, 3),
        "ms_per_answer": round(1000 * seconds / n, 2),
        "router_accuracy": None if accuracy is None else round(100 * accuracy, 2),
        "sample_output": " ".join(outputs[0]),
    })
    return stats


def evaluate_split(arm, core, data, exam, cfg):
    return evaluate_items(arm, core, data, data.splits[exam], cfg)


@torch.no_grad()
def val_loss(arm, core, data, cfg):
    """Mean training loss on the validation split, using gold routes."""
    total, n = 0.0, 0
    for item in data.splits["val"]:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is None:
            continue
        x = torch.tensor([ex["ids"]])
        logits = arm.logits(core, x, arm.route_of(item))
        total += float(F.cross_entropy(logits[0], torch.tensor(ex["labels"]), ignore_index=-100))
        n += 1
    return total / n


def gate_passed(result, cfg):
    return result["final"]["val"]["score"] >= cfg["gate_score"]


PHASES = ["val"] + gen.DEV_EXAMS  # the final exams are sealed; see train/exam.py


def score_run(arm, core, data, cfg, name, seed, state_curve=None):
    """Every score of a trained arm, under the current evaluation code.

    Returns (start, final, floors, gains). start is the untrained arm's, rebuilt
    from the seed, so a run can be scored again without its training history.
    """
    untrained = new_arm(name, seed, data, cfg).eval()
    start = {e: evaluate_split(untrained, core, data, e, cfg) for e in PHASES}
    start["val_loss"] = round(val_loss(untrained, core, data, cfg), 5)
    arm.eval()
    final = {e: evaluate_split(arm, core, data, e, cfg) for e in PHASES}
    final["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
    gains = {f: round(final["dev_unseen"]["score_by_form"][f] - start["dev_unseen"]["score_by_form"][f], 2)
             for f in gen.FORMS}
    return start, final, {e: floors.guessing_floor(data.splits[e]) for e in PHASES}, gains


def _scores_into(result, start, final, floor, gains, cfg, run_fp):
    """Write the score section of a result. The primary gain uses the reordered form (spec 20.3)."""
    hours = result["train"]["seconds"] / 3600
    result.update({
        "start": start, "final": final, "floors": floor,
        "dev_unseen_gain_points": gains["reordered"],
        "dev_unseen_gain_points_words": gains["words"],
        "dev_unseen_gain_per_cpu_hour": round(gains["reordered"] / hours, 2) if hours else None,
        "eval_hash": common.eval_source_hash(), "eval_fingerprint": common.eval_fingerprint(run_fp, cfg),
        "source_hash": common.source_hash(), "git_commit": git_commit(), "git_dirty": git_dirty(),
    })
    if result["arm"] == "M":
        result["validity_gate_val_score"] = final["val"]["score"]
        result["validity_gate_passed"] = gate_passed(result, cfg)
    return result
