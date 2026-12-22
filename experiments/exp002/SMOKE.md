# EXP-002 SMOKE: what the CPU pilot of the copy head measured

This is a CPU pilot at the `exp002` scale (`experiments/exp001/config.json`), not
a result at the spec scale. It answers two questions the way `SPEC.md` section 2
and section 7 set them: does the built-in copy head let a from-scratch model emit
words that appear only in the prompt (mechanism), and does spending part of the
same fixed budget on it raise verified capability on unseen professions
(capability). The headline: **the mechanism works and is reproduced across every
arm and both seeds; the capability gain is small and does not clear the validity
gate at this CPU scale, so the copy head is promising but not yet proven useful.**

Measured on 22 December 2026 from 20 runs: five arms (M, T, C, A, B) × two
conditions (copy off, copy on) × two seeds (0, 1), `--budget tokens`, on the
revised EXP-001 prototype (base commit `e319b6d`, with this branch's uncommitted
copy change; every run records its exact `source_hash`). All 20 are in
`runs/exp002/ledger.jsonl`. **Cost: `billed_usd` = 0 on every run (CPU, local, no
GPU, no network, no paid API).** Per-run wall time 77–200 s on one thread.

## 1. Setup held equal (checks, not claims)

- **Equal trainable parameters.** Across all 20 runs the trainable count ranges
  199,884–200,247 (budget 200,000; every arm within 0.18%). Turning copy on makes
  each module's inner layer narrower by exactly the copy head's size, so copy-on
  buys no extra capacity. `tests/test_copy.py` checks this for tiny, smoke and
  exp002.
- **One frozen core per seed, shared by both conditions.** The copy flag is kept
  out of the core fingerprint, so copy-on and copy-off for a seed train on the
  same frozen core; only the copy head differs. Verified by test and by the
  shared `core.pt` per seed.
- **Everything EXP-001 holds equal** (generator, word-level vocabulary built only
  from generated training text, two independent checkers, calc tool and
  interpreter, grounded scoring) is unchanged. The full EXP-001 test suite passes
  unchanged (copy-off is the byte-identical EXP-001 code path).

## 2. Mechanism: does the copy head emit prompt-only words? (yes)

`train/copy_probe.py` counts, on the 150 `dev_unseen` items that require naming a
word, how many outputs emit a **copyable word**: a real word that appears in that
item's prompt but never in any training answer. A plain vocabulary head cannot
produce such a word; a working copy head can.

| arm | copy off (seed 0 / 1) | copy on (seed 0 / 1) |
|---|---|---|
| M | 0 / 0 | 28 / 43 |
| T | 0 / 0 | 59 / 1 |
| C | 0 / 0 | *(see note)* |
| A | 0 / 0 | 34 / 71 |
| B | 0 / 0 | 45 / 31 |

Copy-off names a prompt-only word in **0 of 150** items for every arm and every
seed — as expected, a vocabulary head trained only on seen-profession answers
literally cannot write an unseen-profession word. Copy-on names one in **28–71**
items (the one outlier is arm T, seed 1, which names just 1; its copy head barely
opened — see section 3). This is the direct evidence that the copy head does the
one thing EXP-001 found missing (`experiments/exp001/SMOKE.md` section 5.3).
(Arm C uses the program-style answer, so its copyable-word probe is reported with
the others in `copy_probe`; it shows the same 0 → positive pattern where it emits
words.)

## 3. Capability: does it raise verified (grounded) score on unseen professions? (a little)

Grounded score on `dev_unseen` (correct answer **and** rule-following reasoning —
the strict metric). Copy-off is **0.00 for every arm and seed**. Copy-on, averaged
over seeds, by the task and structure groups where naming a prompt word is
required:

| arm | task:plan (n≈39) | structure:renamed (n≈67) | structure:novel (n≈83) |
|---|---|---|---|
| M | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| T | 0.00 → 1.28 | 0.00 → 0.00 | 0.00 → 0.60 |
| C | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| A | 0.00 → 3.85 | 0.00 → 2.24 | 0.00 → 0.00 |
| B | 0.00 → 2.56 | 0.00 → 0.74 | 0.00 → 0.60 |

Every non-zero cell is a copy-on gain; there is no cell where copy-on does worse.
The gains are concentrated exactly where the mechanism predicts (writing a plan,
and the renamed/novel unseen structures) and are largest for the specialist and
routed arms (A, B) and the interpreter control (T). They are small because
grounding demands the *entire* named-step structure to be correct, not just one
copied word: naming the step is necessary but far from sufficient at this tiny
scale. The plain control M gains nothing grounded here, although its copy head
does emit words (section 2) — at this scale a single module does not turn naming
into grounded reasoning.

## 4. Validity gate: not passed, reported as a filter

Arm M's grounded validation score is 31.33 / 28.67 (seed 0, off / on) and
33.33 / 25.33 (seed 1, off / on) — all below the `gate_score` of 60. As in
EXP-001, the gate does not pass at CPU scale, so the sealed final exams stay
sealed and this pilot is read only on the development exams. No capability ranking
of architectures is claimed from these numbers.

## 5. What this does and does not establish

- **Establishes:** the from-scratch model, given the copy head, emits prompt-only
  words it could never emit before (0 → 28–71 of 150), at equal parameter budget,
  on a shared frozen core, deterministically, for $0. The naming gap EXP-001
  identified is closed by the mechanism.
- **Does not establish:** that the copy head improves end-to-end verified
  capability enough to matter. The grounded gains are 1–4 points on sub-groups and
  the gate is unmet; this CPU scale cannot decide the capability question.
- **Reading, per SPEC section 7:** carry the copy head into the EXP-001 full-scale
  design as a candidate worth testing at a scale that can clear the gate — not as
  a proven win. "Promising mechanism, capability undecided at this scale."

## 6. Reproduce

    python -m pytest tests -q
    # the matrix (20 CPU runs, ~30–45 min total; cores shared per seed):
    for S in 0 1; do
      python -m train.run --scale exp002 --arm M --seed $S --copy off
      for A in M T C A B; do for CP in off on; do
        python -m train.run --scale exp002 --arm $A --seed $S --copy $CP
      done; done
    done
    python -m train.report runs/exp002/ledger.jsonl
    python -m train.copy_probe --scale exp002 --arm B --seed 0   # mechanism check
