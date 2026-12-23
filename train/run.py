"""Train and evaluate one arm of EXP-001. CPU by default.

    python -m train.run --scale smoke --arm M --seed 0

A run that is stopped (for example by SIGTERM) resumes from its last
checkpoint when the same command is run again. A saved file is only used if
it was made with the same settings, data, vocabulary, arm and source code.
The source code is identified by the contents of its files, so an
uncommitted edit counts as a change.

Training evaluates the validation split and the development exams only. The
final exams are sealed; train/exam.py opens them after the validity gate.
"""
import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model.net import ARMS, Arm, Core, count
from tasks import check1, check2, floors, gen
from tasks.expr import ExprError, digits, evaluate

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "experiments" / "exp001" / "config.json"
SOURCE_DIRS = ("tasks", "model", "train")
FLOPS_FORMULA = ("per step, on the padded batch of b sequences of length T: "
                 "frozen core forward 2*core_block_params*b*T + 4*layers*dim*b*T^2; "
                 "module forward and backward 3*(2*active_module_params*b*T + 4*dim*b*T^2); "
                 "router forward and backward 3*2*router_params*b. "
                 "Ignores embedding lookups, optimiser updates and evaluation.")
BUDGETS = ("tokens", "ops")


def load_config(scale):
    return json.loads(CONFIG.read_text())[scale]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def source_hash(root=ROOT):
    """Hash of every source file that can change training or grading, plus the config."""
    digest = hashlib.sha256()
    files = sorted(f for d in SOURCE_DIRS for f in Path(root, d).rglob("*.py"))
    files.append(Path(root, "experiments", "exp001", "config.json"))
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def state_hash(state_dict):
    """SHA-256 of a model's weights, independent of how the file was written."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def git_dirty():
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *SOURCE_DIRS, "experiments/exp001/config.json"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class Data:
    """Generated splits and the vocabulary.

    pool_frac shrinks only the module-training pool. The vocabulary and the
    core are always built from the full training pool, so the low-data
    condition measures module-level data efficiency, not whole-model.
    """

    def __init__(self, cfg, pool_frac=1.0):
        self.splits = gen.build_all(cfg["data_seed"], cfg["n_train"], cfg["n_val"], cfg["n_exam"])
        self.itos = gen.vocabulary(self.splits["train"])
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.hashes = {k: sha([[i["prompt"], i["answer"]] for i in v]) for k, v in self.splits.items()}
        self.hashes["vocabulary"] = sha(self.itos)
        keep = max(1, int(len(self.splits["train"]) * pool_frac))
        self.train = self.splits["train"][:keep]

    def ids(self, tokens):
        return [self.stoi.get(t, 1) for t in tokens]


def pad(rows, value=0):
    width = max(len(r) for r in rows)
    return torch.tensor([r + [value] * (width - len(r)) for r in rows])


def encode_example(data, item, style, max_len):
    """Token ids and next-token labels. Labels are -100 where nothing is learned."""
    prompt = data.ids(item["prompt"])
    target, mask = gen.target_for(item, style)
    ids = prompt + data.ids(target)
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for j, flag in enumerate(mask):
        if flag:
            labels[len(prompt) + j - 1] = ids[len(prompt) + j]
    return {"ids": ids, "labels": labels, "plen": len(prompt), "supervised": sum(mask)}


class Stopped(Exception):
    pass


class Mismatch(RuntimeError):
    """A saved file was made with different settings, data or code."""


def atomic_save(obj, path):
    """torch.save to a temporary file, then rename, so a kill never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_checkpoint(folder, payload):
    """Write the new checkpoint safely, keeping the previous one."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp, latest, prev = folder / "tmp.pt", folder / "latest.pt", folder / "prev.pt"
    torch.save(payload, tmp)
    if latest.exists():
        os.replace(latest, prev)
    os.replace(tmp, latest)


def load_checkpoint(folder):
    """Newest readable checkpoint, falling back to the previous one if the newest is damaged."""
    errors = []
    for name in ("latest.pt", "prev.pt"):
        path = folder / name
        if not path.exists():
            continue
        try:
            return torch.load(path, weights_only=False)
        except Exception as exc:  # a truncated or corrupted file
            errors.append(f"{name}: {type(exc).__name__}")
    if errors:
        raise RuntimeError(f"no readable checkpoint in {folder} ({'; '.join(errors)})")
    return None


def check_fingerprint(saved, fingerprint, what):
    if saved.get("fingerprint") != fingerprint:
        raise Mismatch(f"{what} was made with different settings, data, vocabulary or code "
                       f"({saved.get('fingerprint')} != {fingerprint}). Use a new --out folder.")


def train_loop(model, step_fn, budget, cfg, folder, fingerprint, budget_by="tokens",
               on_quarter=None, sigterm_at=None):
    """Train until the budget is used, counted in `budget_by` units.

    step_fn returns (loss, counts) where counts has tokens, padded, supervised
    and ops. Resumes from `folder` only if the checkpoint's fingerprint matches.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    state = {"step": 0, "tokens": 0, "padded": 0, "supervised": 0, "ops": 0, "seconds": 0.0,
             "resumes": 0, "curve": [], "last_loss": None}
    saved = load_checkpoint(folder)
    if saved:
        check_fingerprint(saved, fingerprint, f"checkpoint in {folder}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["torch_rng"])
        state = saved["state"]
        state["resumes"] += 1

    stop = {"flag": False}
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))

    def checkpoint():
        save_checkpoint(folder, {"model": model.state_dict(), "opt": opt.state_dict(),
                                 "torch_rng": torch.get_rng_state(), "state": state,
                                 "fingerprint": fingerprint})

    try:
        while state[budget_by] < budget:
            for group in opt.param_groups:
                group["lr"] = cfg["lr"] * min(1.0, (state["step"] + 1) / cfg["warmup"])
            began = time.perf_counter()
            loss, counts = step_fn(state["step"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            before = state[budget_by]
            state["step"] += 1
            for key in ("tokens", "padded", "supervised", "ops"):
                state[key] += counts[key]
            state["seconds"] += time.perf_counter() - began
            state["last_loss"] = float(loss.detach())
            if on_quarter:
                for q in (0.25, 0.5, 0.75):
                    if before < q * budget <= state[budget_by]:
                        state["curve"].append({"budget": q, "tokens": state["tokens"], **on_quarter()})
            if sigterm_at is not None and state["step"] == sigterm_at:
                os.kill(os.getpid(), signal.SIGTERM)
            if stop["flag"]:
                checkpoint()
                raise Stopped(f"stopped at step {state['step']}")
            if state["step"] % cfg["ckpt_every"] == 0:
                checkpoint()
        checkpoint()
    finally:
        signal.signal(signal.SIGTERM, previous)
    return state


def core_forward_ops(core, b, t):
    dim = core.tok.embedding_dim
    return 2 * count(core.blocks) * b * t + 4 * len(core.blocks) * dim * b * t * t


def module_train_ops(arm, b, t):
    dim = arm.mods[0].block.ln1.normalized_shape[0]
    active = count(arm.mods[0])
    ops = 3 * (2 * active * b * t + 4 * dim * b * t * t)
    if arm.router is not None:
        ops += 3 * 2 * count(arm.router) * b
    return ops


def step_ops(core, arm, b, t):
    """Estimated operations of one module-training step on a padded b x t batch."""
    return core_forward_ops(core, b, t) + module_train_ops(arm, b, t)


def get_core(data, cfg, seed, folder, fingerprint):
    """Train the core for this seed once, then reuse it. It is frozen afterwards."""
    torch.manual_seed(seed)
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"])
    done = folder / "core.pt"
    saved = None
    if done.exists():
        try:
            saved = torch.load(done, weights_only=False)
        except Exception:
            saved = None  # damaged by a kill during an older, non-atomic write: retrain, which is deterministic
    if saved is not None:
        check_fingerprint(saved, fingerprint, f"core in {folder}")
        core.load_state_dict(saved["model"])
        info = saved["info"]
    else:
        prompts = [data.ids(i["prompt"]) for i in data.splits["train"]]
        dim, layers, params = cfg["dim"], cfg["core_layers"], count(core)

        def step_fn(step):
            rng = random.Random(f"{seed}/core/{step}")
            rows = rng.sample(prompts, min(cfg["batch"], len(prompts)))
            x = pad(rows)
            logits = core(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), ignore_index=0)
            used = sum(len(r) for r in rows)
            b, t = x.shape
            ops = 3 * (2 * params * b * t + 4 * layers * dim * b * t * t)
            return loss, {"tokens": used, "padded": x.numel(), "supervised": used - len(rows), "ops": ops}

        state = train_loop(core, step_fn, cfg["core_tokens"], cfg, folder / "core_ckpt", fingerprint)
        info = {"tokens": state["tokens"], "padded": state["padded"], "seconds": round(state["seconds"], 2),
                "steps": state["step"], "final_loss": state["last_loss"], "resumes": state["resumes"],
                "params": count(core), "est_operations": state["ops"]}
        atomic_save({"model": core.state_dict(), "info": info, "fingerprint": fingerprint}, done)
    for p in core.parameters():
        p.requires_grad_(False)
    core.eval()
    return core, info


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
    """Greedy decoding with the calc tool in the loop. Returns token lists and tool-call counts."""
    outputs, calls = [None] * len(items), [0] * len(items)
    eos = data.stoi[gen.EOS]
    for start in range(0, len(items), cfg["eval_batch"]):
        chunk = list(range(start, min(start + cfg["eval_batch"], len(items))))
        seqs = [data.ids(items[i]["prompt"]) for i in chunk]
        plens = [len(s) for s in seqs]
        forced = [[] for _ in chunk]
        live = [len(s) < cfg["max_len"] for s in seqs]
        for _ in range(cfg["max_new"]):
            if not any(live):
                break
            active = [k for k in range(len(chunk)) if live[k]]
            x = pad([seqs[k] for k in active])
            logits = arm.mixed_logits(core.features(x), weights[[chunk[k] for k in active]])
            for row, k in enumerate(active):
                if forced[k]:
                    token = forced[k].pop(0)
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
        for k, index in enumerate(chunk):
            outputs[index] = [data.itos[t] for t in seqs[k][plens[k]:]]
    return outputs, calls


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
            lines.append((line[0], line[2:]) if len(line) > 2 and line[1] == "=" else (None, line))
            line = []
        else:
            line.append(token)
    if line:
        lines.append((None, line))
    return lines


def _rule_problem(item):
    """Why an item's printed rules are not its chain's rules, or None if they are.

    The prompt must print each rule of the chain once, exactly as the
    generator instantiates it, and at most one other rule: a known template
    written in its own standard form, not one of the chain's.
    """
    expected = dict(gen.instantiate(item["chain"]))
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
        if t is None or formula != [t.slot if tok == "X" else tok for tok in t.formula]:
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
                    "structure:" + str(item.get("structure"))):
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
        logits = arm.logits(core.features(x), arm.route_of(item))
        total += float(F.cross_entropy(logits[0], torch.tensor(ex["labels"]), ignore_index=-100))
        n += 1
    return total / n


def run_tag(name, pool_frac, budget_by):
    tag = name
    if pool_frac != 1.0:
        tag += f"-pool{pool_frac}"
    if budget_by != "tokens":
        tag += f"-{budget_by}"
    return tag


def fingerprints(cfg, data, seed, name, tag, pool_frac, budget_by, source=None):
    """(core fingerprint, run fingerprint). Both include the source code's contents."""
    source = source or source_hash()
    core_fp = sha({"cfg": cfg, "data": data.hashes, "seed": seed, "source": source, "part": "core"})
    run_fp = sha({"cfg": cfg, "data": data.hashes, "seed": seed, "source": source, "arm": name,
                  "tag": tag, "pool_frac": pool_frac, "budget_by": budget_by})
    return core_fp, run_fp


def new_arm(name, seed, data, cfg):
    """The arm with its starting weights. Deterministic, so exam.py can rebuild it."""
    torch.manual_seed(seed * 1000 + sorted(ARMS).index(name))
    return Arm(name, len(data.itos), cfg["dim"], cfg["heads"], cfg["module_params"])


class LedgerDamaged(RuntimeError):
    """A ledger line other than the last cannot be read. Needs a person to look at it."""


# Ledger locking uses fcntl.flock, so it works on Linux and macOS, between
# processes on one machine, on a local filesystem. It is not a guarantee for
# a ledger shared by several machines over a network filesystem, and it does
# not run on Windows. Keep each experiment's ledger on the machine running it.


def _lock(ledger_path, exclusive):
    import fcntl

    handle = open(ledger_path.with_suffix(".jsonl.lock"), "a")
    fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    return handle


def _unlock(handle):
    import fcntl

    fcntl.flock(handle, fcntl.LOCK_UN)
    handle.close()


def _parse(data, ledger_path):
    """(records, unfinished last line or None). A newline marks a record as committed."""
    lines = data.split("\n")
    rows = []
    for number, line in enumerate(lines[:-1], 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise LedgerDamaged(f"{ledger_path} line {number} cannot be read: {exc}") from None
    return rows, (lines[-1] if lines[-1].strip() else None)


def _repair_tail(ledger_path):
    """Make the ledger end in a committed record. Call with the exclusive lock held.

    If the last line lacks its newline but is a complete record, the newline
    is added and the record kept. Otherwise the half-written bytes are copied
    to a .partial file, made durable, and only then cut from the ledger; the
    record is rebuilt by rerunning the command, from its result.json.
    Returns "clean", "completed" or "set aside".
    """
    data = ledger_path.read_bytes() if ledger_path.exists() else b""
    if not data or data.endswith(b"\n"):
        return "clean"
    cut = data.rfind(b"\n") + 1
    tail = data[cut:]
    try:
        record = json.loads(tail)
    except (json.JSONDecodeError, UnicodeDecodeError):
        record = None
    if isinstance(record, dict) and "run_id" in record and "fingerprint" in record:
        with open(ledger_path, "ab") as ledger:
            ledger.write(b"\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        return "completed"
    with open(ledger_path.with_suffix(".jsonl.partial"), "ab") as keep:
        keep.write(tail + b"\n")
        keep.flush()
        os.fsync(keep.fileno())
    with open(ledger_path, "r+b") as ledger:
        ledger.truncate(cut)
        ledger.flush()
        os.fsync(ledger.fileno())
    return "set aside"


def read_ledger(ledger_path):
    """(records, unfinished last line or None), read under a shared lock.

    An unfinished last line is reported, never hidden. Damage anywhere else
    raises LedgerDamaged.
    """
    if not ledger_path.exists():
        return [], None
    handle = _lock(ledger_path, exclusive=False)
    try:
        return _parse(ledger_path.read_text(), ledger_path)
    finally:
        _unlock(handle)


def repaired_ledger(ledger_path):
    """Records after repairing an unfinished last line, under the exclusive lock."""
    if not ledger_path.exists():
        return []
    handle = _lock(ledger_path, exclusive=True)
    try:
        _repair_tail(ledger_path)
        return _parse(ledger_path.read_text(), ledger_path)[0]
    finally:
        _unlock(handle)


def register(ledger_path, result):
    """Add a result to a ledger exactly once, under the exclusive lock.

    Safe to call again after a crash, and from several processes on one
    machine at once (see the locking note above): no record is lost or
    doubled, and an unfinished last line is repaired first.
    """
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    key = (result["run_id"], result["fingerprint"])
    handle = _lock(ledger_path, exclusive=True)
    try:
        _repair_tail(ledger_path)
        rows, _ = _parse(ledger_path.read_text() if ledger_path.exists() else "", ledger_path)
        if any((r.get("run_id"), r.get("fingerprint")) == key for r in rows):
            return False
        with open(ledger_path, "a") as ledger:
            ledger.write(json.dumps(result) + "\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        return True
    finally:
        _unlock(handle)


def gate_passed(result, cfg):
    return result["final"]["val"]["score"] >= cfg["gate_score"]


def run_arm(name, seed, scale, out, pool_frac=1.0, sigterm_at=None, budget_by="tokens", crash_before_ledger=False):
    if budget_by not in BUDGETS:
        raise ValueError(f"budget must be one of {BUDGETS}")
    cfg = load_config(scale)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # one thread, so the same seed gives the same numbers on any CPU
    data = Data(cfg, pool_frac)
    seed_dir = Path(out) / scale / f"seed{seed}"
    tag = run_tag(name, pool_frac, budget_by)
    folder = seed_dir / tag
    ledger_path = Path(out) / scale / "ledger.jsonl"
    source = source_hash()
    core_fp, fingerprint = fingerprints(cfg, data, seed, name, tag, pool_frac, budget_by, source)

    done = folder / "result.json"
    if done.exists():
        result = json.loads(done.read_text())
        check_fingerprint(result, fingerprint, f"result in {folder}")
        register(ledger_path, result)  # repairs a ledger line lost to a crash
        return result

    core, core_info = get_core(data, cfg, seed, seed_dir, core_fp)
    arm = new_arm(name, seed, data, cfg)

    pools, skipped = [[] for _ in arm.routes], 0
    for item in data.train:
        ex = encode_example(data, item, arm.style, cfg["max_len"])
        if ex is None:
            skipped += 1
        else:
            pools[arm.route_of(item)].append(ex)
    sizes = [len(p) for p in pools]
    module_params = count(arm)
    active = module_params / len(arm.routes)
    budget = cfg["arm_tokens"] if budget_by == "tokens" else cfg["arm_ops"]

    def step_fn(step):
        rng = random.Random(f"{seed}/{tag}/{step}")
        route = rng.choices(range(len(pools)), weights=sizes)[0]
        rows = rng.sample(pools[route], min(cfg["batch"], sizes[route]))
        x = pad([r["ids"] for r in rows])
        feats = core.features(x)
        logits = arm.logits(feats, route)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), pad([r["labels"] for r in rows], -100).reshape(-1),
                               ignore_index=-100)
        if arm.router is not None:
            lengths = torch.tensor([r["plen"] for r in rows])
            loss = loss + F.cross_entropy(arm.route_logits(feats, lengths), torch.full((len(rows),), route))
        used = sum(len(r["ids"]) for r in rows)
        b, t = x.shape
        return loss, {"tokens": used, "padded": x.numel(), "supervised": sum(r["supervised"] for r in rows),
                      "ops": step_ops(core, arm, b, t)}

    phases = ["val"] + gen.DEV_EXAMS  # the final exams are sealed; see train/exam.py
    start_file = folder / "start.json"
    start = json.loads(start_file.read_text()) if start_file.exists() else None
    if start is not None:
        check_fingerprint(start, fingerprint, f"starting scores in {folder}")
    else:
        arm.eval()
        start = {e: evaluate_split(arm, core, data, e, cfg) for e in phases}
        start["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
        start["fingerprint"] = fingerprint
        atomic_write_text(start_file, json.dumps(start))

    def on_quarter():
        return {"dev_unseen_score": evaluate_split(arm, core, data, "dev_unseen", cfg)["score"]}

    state = train_loop(arm, step_fn, budget, cfg, folder / "ckpt", fingerprint, budget_by, on_quarter, sigterm_at)

    arm.eval()
    final = {e: evaluate_split(arm, core, data, e, cfg) for e in phases}
    final["val_loss"] = round(val_loss(arm, core, data, cfg), 5)
    hours = state["seconds"] / 3600
    gain = final["dev_unseen"]["score"] - start["dev_unseen"]["score"]
    result = {
        "run_id": f"{scale}-seed{seed}-{tag}", "arm": name, "seed": seed, "scale": scale,
        "pool_frac": pool_frac, "budget_by": budget_by, "git_commit": git_commit(), "git_dirty": git_dirty(),
        "source_hash": source, "config_hash": sha(cfg), "fingerprint": fingerprint, "data_hashes": data.hashes,
        "device": "cpu", "threads": torch.get_num_threads(), "provider": "local", "provider_terms": None,
        "billed_usd": {"free_credit": 0.0, "cash": 0.0},
        "params": {"core": core_info["params"], "trainable": module_params, "active_per_example": int(active)},
        "core": core_info,
        "train": {"tokens": state["tokens"], "padded_tokens": state["padded"],
                  "supervised_tokens": state["supervised"], "steps": state["step"],
                  "seconds": round(state["seconds"], 2), "resumes": state["resumes"],
                  "last_loss": state["last_loss"], "skipped_too_long": skipped,
                  "est_operations": state["ops"], "est_operations_formula": FLOPS_FORMULA,
                  "budget": budget},
        "start": start, "final": final, "curve": state["curve"],
        "dev_unseen_gain_points": round(gain, 2),
        "dev_unseen_gain_per_cpu_hour": round(gain / hours, 2) if hours else None,
        "checkpoint": str(folder / "ckpt" / "latest.pt"),
        "checkpoint_sha": state_hash(arm.state_dict()),
        "floors": {e: floors.guessing_floor(data.splits[e]) for e in phases},
    }
    if name == "M":
        result["validity_gate_val_score"] = final["val"]["score"]
        result["validity_gate_passed"] = gate_passed(result, cfg)
    atomic_write_text(done, json.dumps(result, indent=1))
    if crash_before_ledger:  # testing only: die between the result file and the ledger line
        os._exit(9)
    register(ledger_path, result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", default="smoke")
    ap.add_argument("--arm", default="all", help="M, T, C, A, B or all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--pool-frac", type=float, default=1.0)
    ap.add_argument("--budget", choices=BUDGETS, default="tokens",
                    help="tokens: equal training tokens; ops: equal estimated operations")
    ap.add_argument("--sigterm-at-step", type=int, default=None, help="testing: send SIGTERM to self at this step")
    args = ap.parse_args()
    if args.scale == "full":
        raise SystemExit("The full scale needs a GPU and the owner's approval. It is not run from this command yet.")
    for name in (sorted(ARMS) if args.arm == "all" else [args.arm]):
        try:
            r = run_arm(name, args.seed, args.scale, args.out, args.pool_frac, args.sigterm_at_step,
                        budget_by=args.budget)
        except Stopped as stop:
            print(f"{name}: {stop}; run the same command again to resume")
            raise SystemExit(143)
        print(name, "val", r["final"]["val"]["score"], {e: r["final"][e]["score"] for e in gen.DEV_EXAMS},
              "start_dev_unseen", r["start"]["dev_unseen"]["score"], f"{r['train']['seconds']:.0f}s")


if __name__ == "__main__":
    main()
