# EXP-002: Does a built-in copy mechanism help a from-scratch model name what it never trained to say?

Status: specification. The code is built and a CPU pilot has been run; the
numbers are in `experiments/exp002/SMOKE.md`. This document authorises no GPU run
and no full-scale run.
Written: 22 December 2026. Builds directly on EXP-001 (`experiments/exp001/`), on
the revised prototype that adds grounded scoring, per-task and per-structure
breakdowns, and sealed final exams behind a validity gate. Owner decisions are
unchanged from EXP-001 section 16: Aidal's own parameters trained from scratch,
no pretrained base, no Kaggle, commercially clean data, CPU for development, GPU
only with the owner's approval, draft PRs only and the owner merges.

## 1. Why this experiment exists

EXP-001's SMOKE run surfaced two separate problems (`experiments/exp001/SMOKE.md`
sections 5.2 and 5.3). They have different fates in this experiment:

- **The measurement problem is already fixed in the prototype, not here.** The
  `check` task used to be gradable by a coin-flip "ok"/"wrong". The revised
  EXP-001 prototype grades every item on a **grounded** score: the answer is
  correct *and* the reasoning follows the problem's own rules — one named step
  per rule, in order, each step's expression being that rule's formula, and, for
  a check item, a final `same` comparison of the target against the proposed
  value (`tasks/check1.py`). A blind "ok" scores answer-correct but **not**
  grounded, and the primary `score` is the grounded one. The prototype also
  reports a per-task and per-structure breakdown of every exam
  (`train/run.py`, `evaluate_items`). So EXP-002 does **not** re-fix measurement;
  it inherits it.

- **The naming problem is what this experiment is about.** Unseen professions and
  their rules are introduced only by a briefing in the prompt. Their words (rule
  names, the names of missing facts) appear in training *prompts* as distractors,
  but never in a training *answer*. A model whose only way to produce a word is
  its vocabulary head can therefore never emit one of those words, so on an
  unseen profession it cannot write a correct `plan`, cannot decline by naming
  the missing value, and cannot write the named steps that grounding requires.
  `docs/METHODS.md` lead 3 names a built-in copy mechanism as "a direct, cheap
  candidate for EXP-002", with the cheapest test being "add a pointer or copy
  head to the module and rerun the smoke comparison". That is this experiment.

## 2. The question

At a small, fixed training budget on CPU, spending part of the **same** fixed
parameter budget on a built-in copy mechanism:

1. **Mechanism.** Does the copy head actually let a from-scratch model emit words
   that appear only in the prompt — words it never produced in training?
2. **Capability.** Does it raise verified (grounded) capability on unseen
   professions, measured on the `dev_unseen` exam and concentrated where naming a
   prompt word is required: the `plan` and decline (`missing`) task groups, and
   the `renamed`/`novel` structure groups?

"The copy mechanism does not help" is a valid result. So is "the setup is still
too small on CPU to decide", which the validity gate (section 7) guards against
reading past.

## 3. What is compared

The same five arms as EXP-001 (M, T, C, A, B; `experiments/exp001/SPEC.md`
section 2), each run in **two conditions**, at the `exp002` scale
(`experiments/exp001/config.json`):

| Condition | Copy head | Notes |
|---|---|---|
| off | none | The module is the plain EXP-001 module: `forward` returns logits, trained with `cross_entropy`. This is byte-for-byte the EXP-001 code path; the full EXP-001 test suite passes unchanged. |
| on | pointer-generator head on every module | Section 4. The module returns log-probabilities; trained with `nll_loss`. |

Held equal, on top of everything EXP-001 holds equal:

- **One frozen core per seed, shared by both conditions and all arms.** The copy
  flag is an arm (module) property, so it is deliberately kept out of the core
  fingerprint (`train/run.py`, `fingerprints`): copy-on and copy-off train on the
  *same* frozen core. The only thing that changes between off and on is the copy
  head on the trainable modules.
- **The same number of trainable parameters.** Each copy head's parameters are
  subtracted from the module's inner-layer budget, so turning copy on makes the
  module correspondingly narrower and the arm's total trainable count stays at
  `module_params` (within rounding). Copy-on buys no extra capacity; it spends the
  same capacity differently — the parameter-matched baseline `docs/METHODS.md`
  lead 3 asks for. A test checks every arm, in both conditions, stays within 2%
  of the budget (`tests/test_copy.py`).

## 4. The copy mechanism

A pointer-generator mix (after See et al., 2017, *Get To The Point*), implemented
from scratch in `model/net.py`. No outside code and no outside weights are used.
At each output position the module forms two distributions over the vocabulary
and mixes them:

- **Generation** `P_gen`: `softmax` of the module's ordinary vocabulary logits —
  what the copy-off module produces.
- **Copy** `P_copy`: an attention over the **prompt token positions only** (never
  the teacher-forced target), scattered back onto the vocabulary by the prompt
  tokens' ids. Padding positions are masked out before the softmax, so a padded
  slot lends no probability to any token.
- **Gate** `p ∈ (0,1)`: `sigmoid` of a per-position linear read of the module's
  hidden state. The output distribution is `p·P_gen + (1−p)·P_copy`.

The copy source is built from the prompt alone (`train/run.py`, `source_tensors`)
and the core is frozen, so no gradient reaches the core through the copy path.
The query/key width is a quarter of the model width (at least 8). On CPU,
single-threaded, with `torch.use_deterministic_algorithms(True)`, the scatter is
deterministic, so runs are reproducible.

## 5. Tasks, data and evaluation

Unchanged from EXP-001 (`experiments/exp001/SPEC.md` sections 5 and 6): the same
generator, the same word-level vocabulary built only from generated training
text, the same two independent checkers, the calc tool and the program
interpreter, the same seen/unseen profession split. Evaluation is the prototype's
grounded score with its per-task and per-structure groups. The final exams stay
sealed; training sees only the `val` split and the `dev_*` development exams, and
this experiment reports those. Opening the sealed exams needs the validity gate
to pass (`train/exam.py`), which this CPU scale is not expected to clear.

## 6. Runs and budget

Five arms × two conditions × two seeds (0, 1) = 20 CPU runs at the `exp002`
scale, `--budget tokens` (equal training tokens). Each run: train the frozen core
once per seed, then train the arm's modules to the token budget, checkpointing so
a kill resumes. Every run records `copy`, the parameter counts, the token and
estimated-operation spend, and `billed_usd` = 0 (CPU, local). No paid API, no
GPU, no network.

## 7. Validity gate and how to read the result

The prototype's gate stands unchanged: arm M must reach `gate_score` on the
validation split in at least 80% of its seeds before any final exam is opened. At
the `exp002` CPU scale arm M is not expected to clear it; as in EXP-001 the gate
is reported honestly as a filter, and the copy contrast is read on the `dev_*`
exams, not the sealed finals.

Pre-declared reading of the copy contrast, per seed and averaged over seeds:

1. **Mechanism check (`train/copy_probe.py`).** On `dev_unseen` items that require
   naming a prompt word, count how many outputs emit a word that occurs only in
   that profession's briefing. Expectation: ≈0 for copy-off, >0 for copy-on. If
   copy-off already emits such words, the naming premise is wrong and the rest is
   moot.
2. **Capability.** Compare the grounded `dev_unseen` score, copy-on minus
   copy-off, for each arm, and within it the `plan` and `missing`/decline task
   groups and the `renamed`/`novel` structure groups. A positive, repeated gap
   there is evidence the copy head helps; a zero or negative gap is evidence it
   does not, at this scale.

No claim about architecture ranking is made from this CPU scale. EXP-002's output
is a decision about the copy mechanism: carry it into the EXP-001 full-scale
design, or not.

## 8. Scope and non-goals

- CPU only. No GPU run is authorised by this document.
- No change to the EXP-001 generator, checkers, vocabulary, gate or scoring.
- No pretrained weights, tokenizer or embedding anywhere (enforced by the
  EXP-001 test suite).
- Not a measurement-methodology experiment: that was fixed in the EXP-001
  prototype revision, and EXP-002 inherits it.

## 9. Changes

- 22 December 2026: first version, re-based onto the revised EXP-001 prototype
  (grounded scoring, per-task/per-structure groups, sealed-exam gate). The copy
  mechanism and the parameter-matched design are unchanged from the original
  EXP-002 draft; the measurement fixes that draft also introduced are dropped
  here because the prototype now provides them.
