# EXP-001 CPU prototype: what was measured and what failed

Date: 22 December 2026. CPU only, no GPU, no paid compute, no pretrained weights.

This is a smoke test. It proves that the generator, the checkers, all five arms, the exams, the gates, checkpointing and the ledgers work end to end. It is not a comparison of architectures: the validity gate failed, there are two seeds, and the models are about 0.2M parameters against the spec's 11M.

This is the fourth version of this report. It covers the exam redesign of spec section 19 (checklist items 1 to 3), built at `15cfa9d`. Every number below comes from `experiments/exp001/smoke/ledger.jsonl`, produced at that commit from a clean tree (the ledger records `git_dirty: false` and source hash `ef3114e5bca04d7d` for all 20 runs), with:

    python -m train.run --scale smoke --arm all --seed 0 --budget ops
    python -m train.run --scale smoke --arm all --seed 1 --budget ops
    python -m train.run --scale smoke --arm all --seed 0
    python -m train.run --scale smoke --arm all --seed 1

Tables are printed by `python -m train.report experiments/exp001/smoke/ledger.jsonl`. The breakdowns of model output in section 4 come from reloading the saved models; they are not in the ledger.

The final exams were never built. `python -m train.exam --scale smoke` refused at both budgets: arm M reached 60 on validation in 0 of 2 seeds, measured again from the saved models. The smoke scale has no final-exam secret in any case.

## 1. Tests

`python -m pytest tests -q` gives `113 passed in 564.75s` on 2 CPU cores, at `15cfa9d`.

## 2. What the redesign changed

| Item | Built |
|---|---|
| Check items (spec 19.1) | The prompt shows a full proposed solution, one value per step. A quarter are entirely right; the rest have one wrong step, with later steps worked out from it. The answer is `ok` or `wrong NAME VALUE`. Worked answers write the value; programs end `out ok` or `out wrong NAME` and the interpreter supplies the value. |
| Renaming diagnostic (19.2) | `dev_renamed`: the six training rules with every name replaced by a made-up one. The made-up names appear in training prompts only as irrelevant facts. |
| Transfer profession (19.3) | `dev_transfer`: a fifth profession, rentals, with two renamed-structure rules and one new structure, and a second gate before any final exam. |
| Guessing floors (19.3) | Every split's floor measured from fixed strategies that compute nothing, recorded with every run and printed in every report. |

## 3. Results

### 3.1 Equal compute, grounded score, percent

Exam columns are development copies. The first row is each exam's guessing floor.

| Run id | Budget | Validation | Seen | Harder | Combo | Cross | Unseen | Renamed | Transfer | Unseen gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *guessing floor* | | 15 | 28 | 6 | 5 | 5 | 14 | 16 | 9 | |
| smoke-seed0-A-ops | ops | 27 | 44 | 1 | 6 | 3 | 0 | 0 | 0 | +0 |
| smoke-seed1-A-ops | ops | 31 | 47 | 2 | 4 | 2 | 0 | 0 | 0 | +0 |
| smoke-seed0-B-ops | ops | 18 | 20 | 0 | 8 | 1 | 0 | 0 | 0 | +0 |
| smoke-seed1-B-ops | ops | 18 | 19 | 2 | 8 | 3 | 0 | 0 | 0 | +0 |
| smoke-seed0-C-ops | ops | 75 | 86 | 4 | 3 | 6 | 0 | 0 | 0 | +0 |
| smoke-seed1-C-ops | ops | 74 | 77 | 1 | 8 | 6 | 0 | 0 | 0 | +0 |
| smoke-seed0-M-ops | ops | 28 | 46 | 0 | 8 | 7 | 0 | 0 | 0 | +0 |
| smoke-seed1-M-ops | ops | 27 | 45 | 1 | 6 | 7 | 0 | 0 | 0 | +0 |
| smoke-seed0-T-ops | ops | 26 | 46 | 4 | 6 | 4 | 0 | 0 | 0 | +0 |
| smoke-seed1-T-ops | ops | 28 | 49 | 0 | 4 | 4 | 0 | 0 | 0 | +0 |

### 3.2 Equal training tokens (exploratory), grounded score, percent

| Run id | Budget | Validation | Seen | Harder | Combo | Cross | Unseen | Renamed | Transfer | Unseen gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *guessing floor* | | 15 | 28 | 6 | 5 | 5 | 14 | 16 | 9 | |
| smoke-seed0-A | tokens | 26 | 42 | 1 | 7 | 3 | 0 | 0 | 0 | +0 |
| smoke-seed1-A | tokens | 27 | 41 | 1 | 5 | 1 | 0 | 0 | 0 | +0 |
| smoke-seed0-B | tokens | 9 | 8 | 0 | 2 | 1 | 0 | 0 | 0 | +0 |
| smoke-seed1-B | tokens | 21 | 31 | 2 | 7 | 5 | 0 | 0 | 0 | +0 |
| smoke-seed0-C | tokens | 77 | 84 | 3 | 7 | 6 | 0 | 0 | 0 | +0 |
| smoke-seed1-C | tokens | 73 | 84 | 1 | 11 | 7 | 0 | 0 | 0 | +0 |
| smoke-seed0-M | tokens | 29 | 46 | 3 | 6 | 5 | 0 | 0 | 0 | +0 |
| smoke-seed1-M | tokens | 29 | 44 | 1 | 6 | 6 | 0 | 0 | 0 | +0 |
| smoke-seed0-T | tokens | 31 | 49 | 5 | 7 | 5 | 0 | 0 | 0 | +0 |
| smoke-seed1-T | tokens | 26 | 47 | 0 | 4 | 5 | 0 | 0 | 0 | +0 |

### 3.3 Cost and behaviour, equal compute

| Run id | Training tokens | Supervised tokens | Padded tokens | Est. operations | Training seconds | Confident errors, dev unseen | Tool calls per answer | Router accuracy, validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 4,847,313 | 1,407,345 | 7,976,992 | 5.00e+12 | 124 | 47 | 0.23 | 100 |
| smoke-seed1-A-ops | 4,838,171 | 1,404,533 | 7,977,568 | 5.00e+12 | 125 | 51 | 0.20 | 100 |
| smoke-seed0-B-ops | 7,272,424 | 2,102,021 | 10,155,232 | 5.00e+12 | 154 | 48 | 0.23 | 81 |
| smoke-seed1-B-ops | 7,273,316 | 2,107,468 | 10,157,952 | 5.00e+12 | 164 | 44 | 0.23 | 81 |
| smoke-seed0-C-ops | 3,320,698 | 796,479 | 5,185,248 | 5.00e+12 | 121 | 53 | 0.00 | n/a |
| smoke-seed1-C-ops | 3,331,919 | 798,635 | 5,188,544 | 5.00e+12 | 112 | 61 | 0.00 | n/a |
| smoke-seed0-M-ops | 3,050,949 | 882,857 | 5,065,184 | 5.00e+12 | 130 | 40 | 0.11 | n/a |
| smoke-seed1-M-ops | 3,053,119 | 884,157 | 5,065,024 | 5.00e+12 | 129 | 52 | 0.30 | n/a |
| smoke-seed0-T-ops | 3,257,499 | 853,852 | 5,160,160 | 5.00e+12 | 120 | 31 | 0.00 | n/a |
| smoke-seed1-T-ops | 3,262,412 | 857,812 | 5,160,000 | 5.00e+12 | 102 | 61 | 0.00 | n/a |

At equal estimated operations, measured training seconds ranged from 102 to 164 in these runs, a spread of about 61%, against 23% to 34% in earlier sets. The cause of the larger spread is not established. In every set of runs, equal estimated operations have not meant equal real time. The spec's rule to recalibrate on measured GPU time stands.

Money spent: $0. The four commands took roughly 70 minutes on 2 CPU cores, two at a time. That was watched, not logged.

## 4. Findings

### 4.1 Guessing floors are far from zero

Fixed strategies that compute nothing score 15% (grounded) on validation, 28% on the development seen exam, 14% on development unseen, 16% on the renaming diagnostic and 9% on the transfer exam. All of it comes from two of the strategies: plan items with a one-rule chain, where naming the asked-for rule is the whole answer, and declines that name the asked-for rule's first input. The blind check strategy (always `ok`) scores nothing grounded.

Read against these floors:

- Arm M's 44 to 46 on the development seen exam is about 16 to 18 points above guessing, not 45.
- Every arm's 0 on development unseen, renamed and transfer is below guessing: the models are not merely failing, they are writing answers that a blind strategy would beat.
- Earlier versions of this report gave scores without floors. Those scores were above zero but not necessarily above guessing.

### 4.2 The renaming diagnostic points to names, not rules

Every arm scores 0 on `dev_renamed`, whose rules are exactly the training rules under made-up names. Reloading arms C and M (seed 0, equal compute):

- Two thirds of C's answers and three quarters of M's are declines that name a training-profession input the problem never mentions, such as `missing rate` or `missing sales` for a problem about `trosk` and `plim`.
- C's failures: 67 declines, 16 malformed, 12 program errors, 5 wrong values. M's: 75 declines, 21 malformed, 4 wrong values.

So at this size the models cannot use a name they were never trained to write, even when the rule itself is one they know. That explains the zero on the unseen exam at least in part, before any question of applying new rules. This is the reading spec 19.2 was designed to give. It also means the unseen exam cannot separate the arms until name handling is fixed. Spec 19.2 already names the candidate fix for EXP-002: training some items under randomly drawn names.

### 4.3 Arm C's check-item scores are guessing: a flaw in the design

Only arm C answers any check item correctly: 36 to 55% of check items on validation and the development seen exam, against 0 for every other arm, including T, which uses the same program form. Reloading C's models and breaking down its 57 answerable check items per seed:

- It answers `ok` almost never: 0 times in seed 0, 3 times in seed 1.
- On one-step problems it always answers `wrong` naming the only step. That is right whenever the proposal has an error, which is 75% of the time, and it needs no comparison. 19 of 19 such items in each seed.
- On two-step problems it names both steps often whichever is wrong. There is some signal in seed 0: when the first step was wrong it named it 9 times out of 11. In seed 1, 5 out of 10.

The grounding check credits this, because a program's `out wrong NAME` carries no value that the model had to work out; the interpreter supplies it. This answers open question 1 of spec 19.4 in the negative: the program form gives the program arms a shortcut on check items. Worked-answer arms must write the correct value, and scored 0 on check items.

Arm C's lead on validation (73 to 77, against 27 to 29 for M) and on development seen (77 to 86) is therefore partly guessing on check items. Its plan and solve scores are unaffected; they are in the ledger by task type.

Proposed fix, not built: score check items in pairs. Each problem appears twice in an exam, once with an entirely right proposal and once with an error, and the pair scores only if both are answered correctly. Every fixed answer then scores 0 (always `wrong` fails the right one, always `ok` fails the faulty one), in every answer style, so the only way to score is to compare.

### 4.4 The second gate would have stayed shut too

No arm reaches its transfer floor of 9 plus the 5-point margin: every arm scores 0 on `dev_transfer`. The first gate refused before the second was reached.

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
- The paired check scoring proposed in 4.3 is not built.

## 7. Review history

Five independent reviews were made of earlier versions of the prototype, of `98b9257`, `9acc76e`, `64a058b`, `ad191a5` and `e319b6d`. The sixth, of `f01b1e7`, found no blocker to building the redesign. The first review's findings are summarised in spec section 17. The others are below, as they were written at the time; scores quoted in them are from the runs of their day, not from section 3.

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

