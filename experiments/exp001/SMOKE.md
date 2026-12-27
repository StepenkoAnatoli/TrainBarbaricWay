# EXP-001 CPU prototype: what was measured and what failed

Date: 22 December 2026. CPU only, no GPU, no paid compute, no pretrained weights.

This is a smoke test. It proves that the generator, the checkers, all five arms, the exams, the gates, checkpointing and the ledgers work end to end. It is not a comparison of architectures: the validity gate failed, there are two seeds, and the models are about 0.2M parameters against the spec's 11M.

This is the eighth version of this report. It covers the exam redesign of spec section 19 (checklist items 1 to 3), with answerable check items scored in validated pairs that fail closed (spec revision 13), built at `a17ae8b` after the tenth review. Every number below comes from `experiments/exp001/smoke/ledger.jsonl`, produced at `a17ae8b` from a clean tree (the ledger records `git_dirty: false` and source hash `308a7dc974350018` for all 20 runs), with:

    python -m train.run --scale smoke --arm all --seed 0 --budget ops
    python -m train.run --scale smoke --arm all --seed 1 --budget ops
    python -m train.run --scale smoke --arm all --seed 0
    python -m train.run --scale smoke --arm all --seed 1

Tables are printed by `python -m train.report experiments/exp001/smoke/ledger.jsonl`. The breakdowns of model output in section 4 come from reloading the saved models; they are not in the ledger.

The final exams were never built. `python -m train.exam --scale smoke` refused at both budgets: arm M reached 60 on validation in 0 of 2 seeds, measured again from the saved models. The smoke scale has no final-exam secret in any case.

## 1. Tests

`python -m pytest tests -q` gives `157 passed in 708.60s` on 2 CPU cores, on the code committed as `a17ae8b`.

New in this version: every evaluated item, paired or not, must print exactly its chain's rules, plus at most one other known rule in its standard form. Tests: a rule changed identically in both twins (the review's reproduction), and five rule changes (operator changed, chain rule removed, chain rule repeated, unknown rule added, known rule added in a changed form) on solve, plan and unanswerable items, and a changed distractor rule. All 17 fail on the previous version's code. Previous version: a pair whose "right" proposal is itself wrong, with answers edited to match, is rejected, because each member's answer is recomputed by checker 2 from its own prompt; stored proposals and facts that differ from the prompt are rejected; pair ids must be absent or a non-empty string (`""`, `0`, `7`, `False` and a list are rejected); evaluation stops on an invalid pair before any model is run. Eight of these new tests fail on the previous version's code. Previous version: unanswerable check items are single items and cannot be scored as a pair; every generated split has only valid pairs; a valid pair answered correctly keeps its credit; and ten malformed structures get no credit (pair id removed, twin missing, either twin duplicated, three items sharing an id, a pair spanning two splits, a fact that differs between twins, different problems, a mislabelled wrong step, a pair id on a solve item). Earlier: every fixed check answer scores zero once paired, in both checkers.

## 2. What the redesign changed

| Item | Built |
|---|---|
| Check items (spec 19.1) | The prompt shows a full proposed solution, one value per step. Each problem appears twice: once entirely right, once with one wrong step and later steps worked out from it. The answer is `ok` or `wrong NAME VALUE`. Worked answers write the value; programs end `out ok` or `out wrong NAME` and the interpreter supplies the value. A check item is credited only if its twin is answered correctly too. |
| Renaming diagnostic (19.2) | `dev_renamed`: the six training rules with every name replaced by a made-up one. The made-up names appear in training prompts only as irrelevant facts. |
| Transfer profession (19.3) | `dev_transfer`: a fifth profession, rentals, with two renamed-structure rules and one new structure, and a second gate before any final exam. |
| Guessing floors (19.3) | Every split's floor measured from fixed strategies that compute nothing, recorded with every run and printed in every report. |

## 3. Results

### 3.1 Equal compute, grounded score, percent

Exam columns are development copies. The first row is each exam's guessing floor.

| Run id | Budget | Validation | Seen | Harder | Combo | Cross | Unseen | Renamed | Transfer | Unseen gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *guessing floor* | | 15 | 30 | 4 | 4 | 1 | 14 | 12 | 11 | |
| smoke-seed0-A-ops | ops | 26 | 36 | 1 | 6 | 1 | 0 | 0 | 0 | +0 |
| smoke-seed1-A-ops | ops | 30 | 50 | 1 | 6 | 3 | 0 | 0 | 0 | +0 |
| smoke-seed0-B-ops | ops | 21 | 19 | 3 | 7 | 2 | 0 | 0 | 0 | +0 |
| smoke-seed1-B-ops | ops | 13 | 20 | 0 | 6 | 4 | 0 | 0 | 0 | +0 |
| smoke-seed0-C-ops | ops | 61 | 71 | 0 | 6 | 4 | 0 | 0 | 0 | +0 |
| smoke-seed1-C-ops | ops | 57 | 70 | 0 | 8 | 7 | 0 | 0 | 0 | +0 |
| smoke-seed0-M-ops | ops | 26 | 42 | 0 | 4 | 5 | 0 | 0 | 0 | +0 |
| smoke-seed1-M-ops | ops | 34 | 50 | 0 | 7 | 5 | 0 | 0 | 0 | +0 |
| smoke-seed0-T-ops | ops | 33 | 45 | 5 | 6 | 4 | 0 | 0 | 0 | +0 |
| smoke-seed1-T-ops | ops | 29 | 44 | 0 | 3 | 4 | 0 | 0 | 0 | +0 |

### 3.2 Equal training tokens (exploratory), grounded score, percent

| Run id | Budget | Validation | Seen | Harder | Combo | Cross | Unseen | Renamed | Transfer | Unseen gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *guessing floor* | | 15 | 30 | 4 | 4 | 1 | 14 | 12 | 11 | |
| smoke-seed0-A | tokens | 24 | 37 | 0 | 5 | 2 | 0 | 0 | 0 | +0 |
| smoke-seed1-A | tokens | 29 | 43 | 0 | 3 | 3 | 0 | 0 | 0 | +0 |
| smoke-seed0-B | tokens | 8 | 14 | 1 | 5 | 0 | 0 | 0 | 0 | +0 |
| smoke-seed1-B | tokens | 19 | 34 | 2 | 4 | 3 | 0 | 0 | 0 | +0 |
| smoke-seed0-C | tokens | 63 | 69 | 1 | 7 | 5 | 0 | 0 | 0 | +0 |
| smoke-seed1-C | tokens | 56 | 70 | 1 | 6 | 6 | 0 | 0 | 0 | +0 |
| smoke-seed0-M | tokens | 25 | 41 | 0 | 6 | 2 | 0 | 0 | 0 | +0 |
| smoke-seed1-M | tokens | 32 | 48 | 1 | 5 | 9 | 0 | 0 | 0 | +0 |
| smoke-seed0-T | tokens | 27 | 45 | 0 | 6 | 4 | 0 | 0 | 0 | +0 |
| smoke-seed1-T | tokens | 29 | 48 | 1 | 5 | 2 | 0 | 0 | 0 | +0 |

### 3.3 Cost and behaviour, equal compute

| Run id | Training tokens | Supervised tokens | Padded tokens | Est. operations | Training seconds | Confident errors, dev unseen | Tool calls per answer | Router accuracy, validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 4,883,798 | 1,412,732 | 7,990,848 | 5.00e+12 | 191 | 72 | 0.12 | 100 |
| smoke-seed1-A-ops | 4,887,099 | 1,421,138 | 7,989,248 | 5.00e+12 | 200 | 59 | 0.28 | 100 |
| smoke-seed0-B-ops | 7,275,355 | 2,103,951 | 10,155,712 | 5.00e+12 | 256 | 50 | 0.09 | 87 |
| smoke-seed1-B-ops | 7,265,699 | 2,105,384 | 10,155,776 | 5.00e+12 | 211 | 50 | 0.22 | 75 |
| smoke-seed0-C-ops | 3,334,404 | 806,264 | 5,187,136 | 5.00e+12 | 197 | 61 | 0.00 | n/a |
| smoke-seed1-C-ops | 3,340,847 | 803,783 | 5,189,056 | 5.00e+12 | 167 | 60 | 0.00 | n/a |
| smoke-seed0-M-ops | 3,083,589 | 896,325 | 5,070,432 | 5.00e+12 | 184 | 67 | 0.29 | n/a |
| smoke-seed1-M-ops | 3,071,882 | 888,878 | 5,070,240 | 5.00e+12 | 185 | 62 | 0.32 | n/a |
| smoke-seed0-T-ops | 3,282,126 | 865,166 | 5,164,160 | 5.00e+12 | 194 | 83 | 0.00 | n/a |
| smoke-seed1-T-ops | 3,277,657 | 863,187 | 5,163,552 | 5.00e+12 | 188 | 54 | 0.00 | n/a |

At equal estimated operations, measured training seconds ranged from 167 to 256 in these runs. The same weights took 149 to 255 seconds at `5588e37` and 190 to 301 at `80a3c92`; earlier, comparable work took 84 to 144. The seconds vary with the machine from one set of runs to the next, so they say nothing about the arms. In every set of runs, equal estimated operations have not meant equal real time. The spec's rule to recalibrate on measured GPU time stands.

Money spent: $0. The runs took about three and a quarter hours on 2 CPU cores, one at a time, in four batches of five. The only changes since `80a3c92` are in item validation, which does not touch training: all 20 runs reproduced the previous version's final weights (by checkpoint hash) and every score exactly.

## 4. Findings

### 4.1 Guessing floors are far from zero

Fixed strategies that compute nothing score 15% (grounded) on validation, 30% on the development seen exam, 14% on development unseen, 12% on the renaming diagnostic and 11% on the transfer exam. These differ from the previous version because single unanswerable check items changed the generated data. All of it comes from two of the strategies: plan items with a one-rule chain, where naming the asked-for rule is the whole answer, and declines that name the asked-for rule's first input. The blind check strategy (always `ok`) scores nothing, because it fails one item of every pair.

Read against these floors:

- Arm M's 41 to 50 on the development seen exam is about 11 to 20 points above guessing.
- Every arm's 0 on development unseen, renamed and transfer is below guessing: the models are not merely failing, they are writing answers that a blind strategy would beat.
- Earlier versions of this report gave scores without floors. Those scores were above zero but not necessarily above guessing.

### 4.2 The renaming diagnostic points to names, not rules

Every arm scores 0 on `dev_renamed`, whose rules are exactly the training rules under made-up names. Reloading arms C and M (seed 0, equal compute):

- Most failures are declines or unusable output. C: 60 declines, 27 program errors, 10 wrong values, 3 malformed. M: 42 declines, 48 malformed, 10 wrong values. In the previous version every decline named an input the problem does not contain, such as `missing rate`; this version's declines were not broken down.

The models cannot use a name they were never trained to write, even when the rule itself is one they know. Earlier versions said "at this size". That was wrong: the eighth-review follow-up (4.5) showed that every item in `dev_unseen`, `dev_renamed` and `dev_transfer` needs an output token that training never supervises, so no amount of scale fixes it. That explains the zero on the unseen exam at least in part, before any question of applying new rules. This is the reading spec 19.2 was designed to give. It also means the unseen exam cannot separate the arms until name handling is fixed. Spec 19.2 already names the candidate fix for EXP-002: training some items under randomly drawn names.

### 4.3 Check items: no evidence that any arm compares, and the program form is unfair

The eighth review found two holes in pair scoring: unanswerable check pairs could be scored without reading either proposal, and malformed pairs kept their credit. Both are fixed (sections 1 and 7).

Result: every arm except C scores 0 on check items in every run. C gets a pair right in 3 of its 4 runs, never more than 2 pairs: 2 of 17 validation pairs (equal compute, seed 0), 1 of 17 (equal tokens, seed 0), 1 of 12 development-seen pairs (equal compute, seed 1). This is chance, not comparison. Graded one at a time before pairing (development seen, equal compute):

- C answers `wrong` to most right proposals (8 of 12 in seed 0, 11 of 12 in seed 1) as well as to wrong ones. Its occasional `ok` and its correct step names are what land the odd pair. With seed 1's own rates, a model ignoring the proposal would get about 12 × 1/12 × 7/12 ≈ 0.6 pairs; it got 1.
- M writes no usable verdict on almost every check item (all 24 in seed 0, 19 in seed 1).

Why C cannot compare, found after this design was built (4.5): in the program form, the verdict `out ok` or `out wrong NAME` is written before the interpreter has computed any step, so a program arm must do the arithmetic in its head. A worked-answer arm sees each calculator result before writing its verdict. The two twins' program targets are identical up to the verdict. So check items test mental arithmetic for arms C and T and comparison for M, A and B. This was a mistake in my design of spec 19.1, which said "the model still has to decide which step is wrong; the interpreter only reports a value the program already computed." Not fixed: it changes what is measured and awaits the owner's decision.

Pair scoring still does not stop a verdict that varies at random from landing a pair by chance, at most 25% of pairs. Not built: a chance baseline per run from its own verdict rates.

Arm C's lead on validation is 56 to 63, against 25 to 34 for M, and it comes from solve items: C solves 93 to 97% of validation solve items, grounded, and every other arm 0. 4.5 explains why that lead does not show what the comparison is meant to show.

### 4.4 The second gate would have stayed shut too

No arm reaches its transfer floor of 11 plus the 5-point margin: every arm scores 0 on `dev_transfer`. The first gate refused before the second was reached.

### 4.5 An independent review of the whole repository changes the plan

A review of `80a3c92` from five points of view (experimental design, measurement validity, code reliability, spec-code consistency, research direction) found three design problems. I confirmed the first two by running them.

1. The unseen, renamed and transfer exams cannot move. Every item in them (100 of 100 in each) needs an output token that training never supervises. On the seen exam, 0 of 100 do. Such a token's logit is only ever pushed down, so the zeros are structural. Candidate fix: draw rule and input names per training item from a large pool, or add a copy mechanism.
2. Check items are a different task for the program arms (4.3). Candidate fix: the interpreter prints each step's value before the verdict, for every arm.
3. Arm C's solve answer is its prompt's rule lines copied verbatim. The reviewer found 2,918 of 2,918 C solve statements in the training pool are spans of their prompt; not re-run here. A C win would therefore not show that writing rules as programs helps. The reviewer also notes that the frozen core is trained on prompts only, so it never sees answer tokens, and that there is no end-to-end plain baseline.

It also found about 20 smaller problems, including:
- The gates can only be checked once every arm is trained, and a second attempt would break the 60-hour cap.
- The win rule has low power and no "inconclusive" outcome.
- Dividing by measured seconds puts machine noise into the primary metric (this version's doubled seconds are an example).
- The second gate can be passed by plans and declines alone.
- The run fingerprint covers evaluation-only files, so a report fix invalidates every run.
- The gate demands exact equality on re-measurement, which a GPU may not give.
- Two checker edge cases: checker 1 accepts an empty calc, and deep nesting can raise RecursionError.
- Stale spec and README text.

None of these is fixed in this version. They change what the experiment measures, so they await the owner's decision.

## 5. Where the prototype still differs from the spec

| Spec | Prototype | Why |
|---|---|---|
| Checkpoint every 10 minutes | Every fixed number of steps, and on SIGTERM | Deterministic and testable. A time trigger is needed for the GPU run (spec section 18). |
| Plan answers verified by executing them | Compared with the one valid order | Every chain is linear, so there is exactly one valid plan. |
| Checkpoints copied off the machine | Kept locally | No rented machine is in use yet. |
| Second checker on a 5% sample | Every twentieth item | Same rate, fixed positions. |
| Primary metric per GPU-hour | Per CPU-hour, on development exams | No GPU yet, and the final exams are sealed. |

## 6. Not verified

- Nothing has run on a GPU.
- The `full` config has never been trained, and its budgets are placeholders.
- The low-data condition, retention runs and cross-seed statistics are not built or run.
- A chance baseline for pair scores, from each run's own verdict rates (4.3), is not built.
- Nothing in 4.5 is fixed.
- `train/inspect.py`'s pair-aware breakdown has no automated test. It was checked by hand: its check-item totals match the scored results for the runs shown in 4.3.

## 7. Review history

Independent reviews were made of `98b9257`, `9acc76e`, `64a058b`, `ad191a5` and `e319b6d`. The sixth, of `f01b1e7`, found no blocker to building the redesign. The seventh was the smoke result that showed arm C guessing (version 4, 4.3). The eighth, of `c04778b`, is below. A whole-repository review of `80a3c92` is summarised in 4.5. The first review's findings are summarised in spec section 17. The others are below, as they were written at the time; scores quoted in them are from the runs of their day, not from section 3.

### Second review of `9acc76e`: findings and fixes

| Finding | Reproduced here | Change |
|---|---|---|
| P1-R2-01 A constant, or arithmetic that ignored the rules, still verified | Yes, both checkers | Three scores: answer, consistent, grounded. Grounded needs one step per rule, in order, following each rule's formula with inputs as names or values. Checker 1 uses the generator's templates; checker 2 reads the formulas from the prompt and enumerates every allowed spelling. |
| P1-R2-02 A "comparison" that compared nothing verified a check item | Yes | Consistent needs a 0 or 1 comparison result; grounded needs the last result compared with the proposed value. |
| P1-R2-03 Fingerprints missed uncommitted edits | By reading the code | Fingerprint from the contents of every source file and the config. A test edits a copy of the source and sees the hash change; another refuses a run made with other source. |
| P1-R2-04 A crash after the result file could lose the ledger line | By reading the code | Ledger written once per run id and fingerprint and repaired on rerun. A test kills the process between the two writes. The third review found this still unsafe under concurrent writers; see section 8. |
| P1-R2-05 Final exams were evaluated before the gate | By reading the code | Development and final copies of every exam. Training reads only the development copies. `train/exam.py` opens the final copies only after the gate, and a test shows it refusing. The third review found a code-level threshold override; see section 8. |
| P2-R2-06 Checkers disagreed on `answer` as a name | Yes: `1` against `error` | One reserved-word list, held separately by both checkers; a test checks they match and tries every word as a name. |
| P2-R2-07 Outputs without `<eos>` were accepted | Yes | `<eos>` required by both; a test cuts it from every correct target. |
| P2-R2-08 Operation estimate ignored padding, attention and router | Yes, from the ledger | Estimate on padded batches with attention and router terms. The equal-compute budget was reset to what arm M uses on 3M tokens under the new estimate. Spec section 2 adds a recalibration rule on measured GPU time. |
| P2-R2-09 A training solve item could share rules and values with an exam check item | Yes: 7 items | An instance is now the rules and input values, without task type. |
| P2-R2-10 The report said the verified score removed the grading asymmetry | Agreed | It did not: programs could still score with constants. The grounded score addresses it; see section 5.2. |
| P3-R2-11 The three unseen "successes" did not show reasoning | Agreed | Under the grounded score there are none; see section 5.3. |
| P2-03 docstring | Yes | Docstring corrected. |

The second review's list of what must exist before a GPU run is in spec section 18, items 4 to 6, beside the three accepted exam changes.

While fixing these, the damaged-output test found one more disagreement: for a worked answer with a malformed step, checker 1 scored the whole output as malformed while checker 2 still read the final answer. The spec says anything outside the grammar scores zero, so checker 2 was changed to check every step's shape first.

### Third review of `64a058b`

The third review confirmed the 20 ledger records against this report's tables and raised four findings. Its production source changes touched only `train/run.py` (ledger writing) and `train/exam.py` (the gate). The runs were later repeated at `1206945` for section 9; see there.

| Finding | Reproduced here | Change |
|---|---|---|
| P1 The gate's threshold could be overridden from code | By reading the code | Override removed. The threshold comes only from the config file, which is part of every fingerprint. A test checks that neither function accepts a threshold. |
| P2 Concurrent ledger writes could double a record; a half-written line broke the ledger | Yes. The old code wrote 2 or 3 copies of one run in 3 of 5 trials of 12 processes; a truncated last line made every later write fail | File lock around read, check and append. A half-written last line is cut off and kept in a `.partial` file. Damage in any other line stops the run. Tests: 12 processes write one line; a truncated tail is repaired; inner damage is refused. |
| P2 Grounding needed adversarial tests | No false positive found | Five tests: an unrelated fact with the same value as an intermediate result, and as a given input, is rejected; an intermediate result written as its value is accepted; a repeated input may be spelled either way but not swapped; a rearranged formula in a worked answer is not grounded. All passed on the existing checkers. |
| P2 The operation estimate is not calibrated for GPU decisions | Yes, the 27% spread | Unchanged in code. The spec's 10% recalibration rule on measured GPU time stays, and is now item 12 of the GPU checklist. |
| P2 Section 18 omitted other GPU-start prerequisites | Agreed | Spec section 18 is now one checklist of 13 items, including provider terms, the $0 cash limit, the pilot, and freezing the `full` budgets. |

A test also now confirms that training asks only for the validation split and development exams, by recording every exam it evaluates. Another checks that every pair of splits, and every split internally, shares no problem instance.

### Fourth review of `ad191a5`

All 20 smoke runs were repeated at `1206945`, because the fourth review's fixes change how the development exams are drawn: they are no longer drawn interleaved with the final exams. In practice the training pool, the validation split and all five development exams came out byte-identical to the earlier runs (same content hashes), and every score, token count, operation count and loss is identical to the earlier runs. Only the measured training seconds differ.

To be exact about which earlier runs: they are the 20 runs made at `6fe4784`, whose ledger was committed to this repository in `c051212`. The ledger file as it stood at commit `6fe4784` itself still held the older runs from `5cd3569`, which used a different training pool and different scoring, so comparing against that file shows many differences. That is the comparison the fifth review made.

| Finding | Reproduced here | Change |
|---|---|---|
| P1 Editing the ledger's scores could open the gate | Yes: with the arm M score raised in the ledger, the old command passed the gate and went on to the per-run checks, which do not look at scores. (My reproduction then stopped at a fingerprint check its own test setup caused, so building and evaluating the exams was not observed.) | The exam command finds every run on disk, requires exactly one identical ledger record for each, reloads every arm M model and measures its validation score again. The gate is decided on the measurement; any disagreement stops it. Tests forge the ledger, the result file and both, drop a record and double one; every case is refused. |
| P2 The training data loader built the final exams | Yes: 100 final unseen items in `Data(...)` | It no longer does. Only `train/exam.py` calls the final-exam builder, after the gate; a test checks that no other file does. |
| P2 Ledger locking claimed more than one machine can check | Agreed | Stated in the code and spec: processes on one machine, local filesystem, Linux or macOS. |
| P2 A complete last record without its newline was discarded; the set-aside copy was not durable before the cut | By reading the code | A complete record is kept. A half-written one is written to `.partial` and made durable before it is cut. |
| P2 Reading hid an unfinished last line | Yes | Reads return the unfinished line. The exam command repairs the ledger under the lock first. |
| P2 Grounding tests only showed the checkers agree | Agreed | A mutation test on 600 items per style: wrong operator, extra operand, missing operand, an unrelated same-valued name, a wrong intermediate variable, and two re-spellings that must stay grounded. The expected answer comes from the kind of change, not from a checker. Both checkers matched it in every case. |
| P2 and P3 Checklist gaps | Agreed | Spec section 18, items 14 to 16: the Stage 0b ledger check, the 60-hour cap across all work, and the same GPU model for every compared run. |

The gate can still be bypassed by someone who edits the code. That changes the source fingerprint, so every run would have to be trained again under the edited code.

### Fifth review of `e319b6d`

All 20 smoke runs were repeated at `340ed5e`, because the config changed (a seed list and a final-exam commitment), and the config is part of every fingerprint. The training pool, validation split and development exams are again byte-identical, and every score, token count, operation count and loss matches the runs made at `6fe4784` (ledger committed in `c051212`) and at `1206945`. Only the measured seconds differ. `python -m train.exam` refused at both budgets.

| Finding | Reproduced here | Change |
|---|---|---|
| R5-01 P1 Final exams could be generated by calling the generator directly | Yes: 100 final unseen items built without the gate | A permission check in the code would not help, because the generator is ordinary code that anyone could call or copy. Instead the final exams are drawn from a random stream keyed by a secret that only the owner holds, outside the repository. Only its SHA-256 commitment is in the config. Without the secret they cannot be produced; a wrong secret gives unrelated exams (tested). `python -m train.exam --make-secret PATH` creates one and refuses to write inside the repository. The smoke scale has no commitment, so it has no final exams at all. |
| R5-02 P1 A copied seed folder counted as another seed | Yes: `seed00` was read as a second seed 0 | The gate uses the config's fixed seed list and needs every listed seed. Any folder not named exactly `seed<N>` for a listed seed stops it (tested with `seed00` and with an unlisted seed). |
| R5-03 P2 The scan was not a complete inventory | Agreed | Every entry must be a ledger, a listed seed folder, a core or a correctly named finished run. Tests: stray file, stray folder, unfinished run, a duplicate run under another name, a missing arm, and a ledger record with no run on disk all stop the gate. Each result now records a hash of its final weights; a test changes the weights while keeping the fingerprint, and it is caught. |
| R5-04 P2 The smoke report's comparison contradicted the ledger | No contradiction, but an ambiguous reference: the review compared against the ledger file as it stood at `6fe4784`, which still held older runs from `5cd3569` | Section 9 now names `c051212` as the commit holding the `6fe4784` runs. |
| R5-05 P2 Checklist gaps | Agreed | Spec section 18 items 17 to 20: the fixed seed list, the owner-held secret, the inventory tests, and the owner's written approval naming the commit. |
| R5-06 P3 Mutation coverage used only training items | Yes | 300 items from training and 300 from the three-rule development exam, per style. |

What the gate still cannot stop: someone who holds the secret and also edits the code or the recorded files. Editing code changes the source fingerprint, so every run would have to be trained again. Without the secret, nothing in this repository can produce the final exams.

### Eighth review of `c04778b`

| Finding | Reproduced here | Change |
|---|---|---|
| P1 Unanswerable check pairs could be scored without comparing proposals: both twins had the same answer, `missing NAME` | Yes: both twins kept credit after pairing | Unanswerable check items are single items, scored with the other unanswerable items. So that the shares stay as before, a third of check draws are unanswerable. The check-item scores in the previous version counted answerable items only, so they were not affected; the totals counted each unanswerable check problem twice. |
| P1 Pair scoring failed open: a check item with no pair id kept its credit, and a duplicated twin under the same id passed | Yes, both | Pair scoring validates every pair (same split, same problem, identical prompts apart from the proposal, one right proposal answered `ok`, one whose first difference is its recorded wrong step and is named in its answer) and gives no credit to anything else. Evaluation stops if any exam holds an invalid pair. Tests for ten malformed structures. |
| P2 Claims too broad | Agreed | Spec 19.1 and this report state pair scoring for answerable check items only. |

### Ninth review of `0ecaf9e`

| Finding | Reproduced here | Change |
|---|---|---|
| P1 Pair validation trusted the "right" proposal: two wrong proposals passed if the answers were edited to match | Yes: the review's reproduction, with the fabricated value written into both the stored proposal and the prompt, was accepted | Each member's answer must equal the one checker 2 recomputes from its own prompt, and its stored proposal and facts must be the ones its prompt shows. |
| P2 A falsy pair id (`""`) counted as no pair | Yes | A pair id must be None or a non-empty string. `paired()` now groups only validated ids; a list id had crashed it (found by the new test). |
| P2 No tests for these, or for evaluation stopping | Agreed | Tests for a fabricated right proposal, four stored-field mismatches, five invalid ids, and evaluation stopping before any model work. Eight fail on the previous code; three of the new cases were already caught by it. |
| Report claims in 4.5 cannot be checked from the ledger | Agreed | They come from reloading models and from the whole-repository review, as 4.5 says. |

### Tenth review of `ba821f2`

| Finding | Reproduced here | Change |
|---|---|---|
| P2 Checker 2 recomputes from the stored chain, so a rule changed identically in both twins' prompts was accepted | Yes: `cost = reorder * price` printed as `reorder + price` in both twins, accepted | Every evaluated item, paired or not, must print exactly its chain's rules as the generator instantiates them, plus at most one other known rule in its standard form. Anything else gets no credit and stops evaluation. 17 tests, all failing on the previous code. |

### Eleventh review of `609d28b`

Both findings are in the tests, which are not part of the run fingerprint, so the smoke runs at `a17ae8b` still stand.

| Finding | Reproduced here | Change |
|---|---|---|
| P2 The changed-distractor test could pass for the wrong reason, for example by picking a check item rejected for its missing twin | Not with today's data, which picks an unpaired plan item, but nothing guaranteed it | The test now picks an unpaired item, checks that it passes untouched, changes only the extra rule, and checks the exact rejection reason. The other rule tests now also check their reasons. |
| P3 No test of two standard extra rules | Yes | New test. With the one-extra-rule limit removed from the code, it fails; with the standard-form check removed, the changed-distractor test fails. |

### Twelfth review of `90df306`

Tests only again; the smoke runs at `a17ae8b` still stand.

| Finding | Reproduced here | Change |
|---|---|---|
| P3 No test of a malformed rule line | Agreed: no mutation produced one | Two cases: a rule line without `=`, and a rule line without its final full stop. |
| P3 The per-task rule tests accepted any rule-related reason | Agreed | Each mutation now names its exact expected reason, and is applied to an unpaired item that prints only its chain's rules. With each of five parts of the rule check disabled in turn (the malformed check, the repeat check, the standard-form check replaced by the one-extra-rule error, the formula check, the every-rule check), between 3 and 7 tests fail. |

