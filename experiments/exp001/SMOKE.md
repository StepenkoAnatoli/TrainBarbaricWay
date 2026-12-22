# EXP-001 CPU prototype: what was measured and what failed

Date: 22 December 2026. CPU only, no GPU, no paid compute, no pretrained weights.

This is a smoke test. It proves that the generator, the checkers, all five arms, checkpointing and the ledgers work end to end. It is not a comparison of architectures, and nothing below should be read as one: the validity gate failed, there are two seeds, and the models are about 0.2M parameters against the spec's 11M.

This is the third version of this report, with a short addendum after a third review (section 8). The prototype has had three independent reviews, of `98b9257`, `9acc76e` and `64a058b`; section 2 lists the second review's findings and what changed. Every score below comes from `experiments/exp001/smoke/ledger.jsonl`, produced at commit `6fe4784` from a clean tree (the ledger records `git_dirty: false` and source hash `97a6d2bb1e058e30` for all 20 runs), with:

    python -m train.run --scale smoke --arm all --seed 0 --budget ops
    python -m train.run --scale smoke --arm all --seed 1 --budget ops
    python -m train.run --scale smoke --arm all --seed 0
    python -m train.run --scale smoke --arm all --seed 1

The tables are printed by `python -m train.report experiments/exp001/smoke/ledger.jsonl`. Examples of model output in section 5 come from reloading the saved models; they are not in the ledger.

All scores here are on the validation split and the **development** copies of the exams. The final exams were not opened: `python -m train.exam --scale smoke --budget ops` refused with "arm M reached 60 on validation in 0 of 2 seeds".

## 1. Tests

`python -m pytest tests -q` gave `68 passed in 349.35s` on 2 CPU cores at commit `6fe4784`, and `79 passed in 257.62s` after the round-3 changes in section 8.

Each round-2 finding that can be shown on the reviewed commit `9acc76e` was reproduced there before any change: the bare-constant program and the fabricated one-step calculation both got verified credit, the invalid comparison verified a check item, the checkers split on `answer` as a name, an output without `<eos>` was accepted, and 7 seen-exam items reused a training item's rules and values under another task. Running the new test file against `9acc76e` fails 34 of 44 tests, but most of those fail on the new data layout and the new five-part grade rather than on the bugs, so that run is not offered as evidence.

## 2. Second review of `9acc76e`: findings and fixes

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

## 3. Smoke results

Sizes: core 95,582 parameters, about 120,000 trainable parameters per arm, 6,000 training problems, 100 items per exam, one CPU thread.

### 3.1 Equal compute (the spec's main comparison), grounded score, percent

| Run id | Validation | Seen | Harder | Combo | Cross | Unseen |
|---|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 24 | 42 | 0 | 5 | 1 | 0 |
| smoke-seed1-A-ops | 31 | 47 | 5 | 7 | 1 | 0 |
| smoke-seed0-B-ops | 15 | 18 | 3 | 5 | 3 | 0 |
| smoke-seed1-B-ops | 20 | 24 | 0 | 7 | 4 | 0 |
| smoke-seed0-C-ops | 62 | 76 | 2 | 5 | 2 | 0 |
| smoke-seed1-C-ops | 64 | 69 | 1 | 7 | 7 | 0 |
| smoke-seed0-M-ops | 20 | 46 | 1 | 5 | 3 | 0 |
| smoke-seed1-M-ops | 25 | 36 | 3 | 6 | 3 | 0 |
| smoke-seed0-T-ops | 29 | 51 | 2 | 3 | 3 | 0 |
| smoke-seed1-T-ops | 31 | 43 | 2 | 8 | 3 | 0 |

Exam columns are the development copies. At equal estimated operations, the arms processed between 3.0M (M) and 7.3M (B) training tokens.

### 3.2 Equal training tokens (exploratory), grounded score, percent

| Run id | Validation | Seen | Harder | Combo | Cross | Unseen |
|---|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A | 17 | 32 | 0 | 1 | 1 | 0 |
| smoke-seed1-A | 28 | 37 | 5 | 5 | 2 | 0 |
| smoke-seed0-B | 12 | 14 | 3 | 3 | 4 | 0 |
| smoke-seed1-B | 13 | 12 | 0 | 8 | 5 | 0 |
| smoke-seed0-C | 57 | 74 | 0 | 3 | 4 | 0 |
| smoke-seed1-C | 63 | 69 | 0 | 8 | 4 | 0 |
| smoke-seed0-M | 18 | 45 | 0 | 4 | 4 | 0 |
| smoke-seed1-M | 29 | 41 | 4 | 10 | 2 | 0 |
| smoke-seed0-T | 30 | 50 | 1 | 4 | 3 | 0 |
| smoke-seed1-T | 28 | 43 | 0 | 7 | 2 | 0 |

### 3.3 Grounded, consistent and answer-only, equal compute, percent

| Run id | Validation: grounded / consistent / answer | Dev seen: grounded / consistent / answer |
|---|---:|---:|
| smoke-seed0-A-ops | 24 / 26 / 27 | 42 / 43 / 43 |
| smoke-seed1-A-ops | 31 / 33 / 38 | 47 / 48 / 50 |
| smoke-seed0-B-ops | 15 / 17 / 18 | 18 / 19 / 20 |
| smoke-seed1-B-ops | 20 / 20 / 22 | 24 / 24 / 26 |
| smoke-seed0-C-ops | 62 / 75 / 75 | 76 / 87 / 87 |
| smoke-seed1-C-ops | 64 / 76 / 76 | 69 / 81 / 81 |
| smoke-seed0-M-ops | 20 / 21 / 25 | 46 / 47 / 49 |
| smoke-seed1-M-ops | 25 / 26 / 27 | 36 / 38 / 39 |
| smoke-seed0-T-ops | 29 / 37 / 37 | 51 / 58 / 58 |
| smoke-seed1-T-ops | 31 / 39 / 39 | 43 / 51 / 51 |

### 3.4 Cost and behaviour, equal compute

| Run id | Training tokens | Supervised tokens | Padded tokens | Est. operations | Training seconds | Confident errors, dev unseen | Tool calls per answer | Router accuracy, validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 4,759,722 | 1,532,348 | 7,938,080 | 5.00e+12 | 153 | 58 | 0.20 | 100 |
| smoke-seed1-A-ops | 4,747,083 | 1,525,911 | 7,938,400 | 5.00e+12 | 146 | 64 | 0.26 | 100 |
| smoke-seed0-B-ops | 7,263,527 | 2,321,861 | 10,128,000 | 5.00e+12 | 159 | 59 | 0.70 | 77 |
| smoke-seed1-B-ops | 7,263,377 | 2,326,082 | 10,130,080 | 5.00e+12 | 150 | 61 | 0.31 | 74 |
| smoke-seed0-C-ops | 3,445,217 | 885,761 | 5,220,128 | 5.00e+12 | 127 | 62 | 0.00 | n/a |
| smoke-seed1-C-ops | 3,457,519 | 887,393 | 5,222,464 | 5.00e+12 | 131 | 76 | 0.00 | n/a |
| smoke-seed0-M-ops | 3,004,810 | 963,291 | 5,050,720 | 5.00e+12 | 129 | 61 | 0.50 | n/a |
| smoke-seed1-M-ops | 3,006,719 | 964,136 | 5,049,888 | 5.00e+12 | 128 | 70 | 0.53 | n/a |
| smoke-seed0-T-ops | 3,366,726 | 939,852 | 5,190,784 | 5.00e+12 | 135 | 60 | 0.00 | n/a |
| smoke-seed1-T-ops | 3,370,984 | 944,544 | 5,192,000 | 5.00e+12 | 125 | 73 | 0.00 | n/a |

A confident error is a wrong answer given without declining. At equal estimated operations, measured training seconds ranged from 125 to 159, a spread of about 27%: the estimate is not yet equal real compute, which is what the spec's GPU recalibration rule is for.

Money spent: $0. The four commands took roughly 70 minutes of wall-clock time on 2 CPU cores, two at a time. That figure was watched, not logged.

## 4. Validity gate

Failed. Arm M scored 20 and 25 (grounded) on the validation split at equal compute, against the required 60. No arm comparison may be read from these runs, and the final exams stay sealed.

## 5. Findings

### 5.1 Worked-answer arms lose little between the scores

For M, A and B, grounded is within 0 to 7 points of the answer-only score. Most of their correct answers now come with working that follows the rules. That is a change from the previous report, where 3 to 22 points separated the two scores; the earlier gap came largely from guessed ok/wrong check items, and the instance-level deduplication and stricter grammar changed what the models were trained and tested on, so the two reports are not directly comparable.

### 5.2 The program arms were guessing too, in a different way

At equal compute, arm C loses 11 to 13 points between consistent and grounded, and T loses 7 to 8. Looking at the validation outputs (seed 0, equal compute), all 13 of C's consistent-but-ungrounded answers are check items. C copies the rules correctly and then compares the result with a number of its own instead of the proposed value:

    asked: is profit -37 ?
    wrote: run : vat = sales * rate / 1 0 0 ; profit = vat - costs ; out profit == - 1 end

When the true answer is "wrong", comparing with almost any made-up number also gives "wrong", so the program scored by accident. T does the same, and also writes wrong input values. This is the asymmetry the review pointed to: the earlier verified score let program arms collect check items this way. The grounded score removes that credit from every arm alike.

### 5.3 No arm solved anything in an unseen profession

Across all twenty runs, no development unseen item was answered with grounded reasoning. Five runs got between one and three unseen answers right by answer alone, and none of those survive the grounded check. The previous report's three unseen "successes" do not hold up either.

### 5.4 Why the unseen exam fails: still a likely cause, not a proven one

The likely cause is unchanged: unseen-profession words never appear in any training answer, so no arm is rewarded for writing them. Two other explanations are still not ruled out: the models may not apply a rule they are shown even with familiar names, and plan answers are the same for every arm. The renaming diagnostic in spec section 18 is designed to separate these.

### 5.5 An early signal that is still not a result

Arm C scored highest on the development seen exam in all four of its runs (76, 69, 74 and 69, grounded), against 36 to 46 for M. With a failed validity gate and toy sizes, this supports nothing. It is recorded so nobody rediscovers it and mistakes it for a finding.

### 5.6 Arm B's router is still weak

Arm B's router picks the right task module 61 to 77% of the time on validation; arm A's picks the right profession every time. This may explain much of B's low score.

## 6. Where the prototype still differs from the spec

| Spec | Prototype | Why |
|---|---|---|
| Checkpoint every 10 minutes | Checkpoint every fixed number of steps, and on SIGTERM | Deterministic and testable. A time trigger is needed for the GPU run (spec section 18). |
| Check items name the wrong step | Check items answer only ok or wrong | Accepted change, not yet built (spec section 18). |
| Plan answers verified by executing them | Compared with the one valid order | Every chain is linear, so there is exactly one valid plan. |
| Checkpoints copied off the machine | Kept locally | No rented machine is in use yet. |
| Second checker on a 5% sample | Every twentieth item | Same rate, fixed positions. |
| Primary metric per GPU-hour | Per CPU-hour, on development exams, in the training ledger | No GPU yet, and the final exams are sealed. |

## 7. Not verified

- Nothing has run on a GPU. Speed, memory and reproducibility there are unknown.
- The `full` scale config has never been trained, and its operation budget is a placeholder.
- The low-data condition has not been run.
- Retention runs and cross-seed statistics are not built.
- The final-exam command has run only at the tiny test scale, where the gate is set to zero.
- The three accepted exam changes in spec section 18 are not built, so the unseen exam cannot yet separate the arms.

## 8. Addendum: third review of `64a058b`

The third review confirmed the 20 ledger records against this report's tables and raised four findings. The scores in this report were not rerun for this addendum: they are historical evidence from `6fe4784`. The round-3 changes touch only `train/run.py` (ledger writing) and `train/exam.py` (the gate), not the generator, the checkers, the models or the training loop, so the numbers above would not change. A rerun would carry a new source hash.

| Finding | Reproduced here | Change |
|---|---|---|
| P1 The gate's threshold could be overridden from code | By reading the code | Override removed. The threshold comes only from the config file, which is part of every fingerprint. A test checks that neither function accepts a threshold. |
| P2 Concurrent ledger writes could double a record; a half-written line broke the ledger | Yes. The old code wrote 2 or 3 copies of one run in 3 of 5 trials of 12 processes; a truncated last line made every later write fail | File lock around read, check and append. A half-written last line is cut off and kept in a `.partial` file. Damage in any other line stops the run. Tests: 12 processes write one line; a truncated tail is repaired; inner damage is refused. |
| P2 Grounding needed adversarial tests | No false positive found | Five tests: an unrelated fact with the same value as an intermediate result, and as a given input, is rejected; an intermediate result written as its value is accepted; a repeated input may be spelled either way but not swapped; a rearranged formula in a worked answer is not grounded. All passed on the existing checkers. |
| P2 The operation estimate is not calibrated for GPU decisions | Yes, the 27% spread | Unchanged in code. The spec's 10% recalibration rule on measured GPU time stays, and is now item 12 of the GPU checklist. |
| P2 Section 18 omitted other GPU-start prerequisites | Agreed | Spec section 18 is now one checklist of 13 items, including provider terms, the $0 cash limit, the pilot, and freezing the `full` budgets. |

A test also now confirms that training asks only for the validation split and development exams, by recording every exam it evaluates. Another checks that every pair of splits, and every split internally, shares no problem instance.
