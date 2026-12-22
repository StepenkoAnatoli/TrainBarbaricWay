# EXP-001 CPU prototype: what was measured and what failed

Date: 22 December 2026. CPU only, no GPU, no paid compute, no pretrained weights.

This is a smoke test. It proves that the generator, the checkers, all five arms, checkpointing and the ledger work end to end. It is not a comparison of architectures, and nothing below should be read as one: the validity gate failed, there are two seeds, and the models are about 0.2M parameters against the spec's 11M.

This is the second version of this report. The first was written at commit `98b9257` and reviewed independently; section 2 lists what the review found and what changed. Every score in this version comes from `experiments/exp001/smoke/ledger.jsonl`, produced at commit `5cd3569` from a clean checkout, with:

    python -m train.run --scale smoke --arm all --seed 0 --budget ops
    python -m train.run --scale smoke --arm all --seed 1 --budget ops
    python -m train.run --scale smoke --arm all --seed 0
    python -m train.run --scale smoke --arm all --seed 1

The tables are printed by `python -m train.report experiments/exp001/smoke/ledger.jsonl`. The examples of model output in section 5 were produced separately, by reloading the saved models; they are not in the ledger.

## 1. Tests

`python -m pytest tests -q` gives `53 passed in 168.31s` on 2 CPU cores, at commit `5cd3569`.

The tests added after the review were also run against the reviewed commit `98b9257`: 26 of the 36 generator and checker tests fail there. Some fail on the bugs themselves (fabricated working credited, malformed output accepted, different arithmetic limits, distractors bringing reserved pairs together). Others fail because the old code had no field for the new check at all, such as the renamed or novel tag or the verified score. The test that reserved pairs are never composed in training passes on both commits, which matches the review's point that composition was already blocked and only co-occurrence was not.

## 2. Independent review of `98b9257`: findings and fixes

| Finding | Reproduced here | Change |
|---|---|---|
| P1-01 Arm A changed policy when an exam was labelled unseen or cross | By reading the code | A and B now mix modules by router weights computed from the prompt alone, on every exam. A test files the same prompts under different exams and gets identical routes and outputs. |
| P2-02 Equal tokens is not equal compute | Yes, from the first ledger | `--budget ops` gives every arm the same estimated operations. Padded and supervised tokens are recorded. The spec now decides on equal compute. |
| P2-03 Tool results are supervised when copied later | Yes | Claim corrected. Supervised tokens are recorded per run. |
| P1-04 Reserved rules appeared together through distractors | 1,737 of 3,000 training prompts showed both rules of a reserved pair; none composed them | Distractors can no longer bring a reserved pair together. Reverse-order composition remains in training and is stated in the spec. Tests check the full prompt text. |
| P2-05 Deduplication compared prompt text | Risk real; no exam item repeated a training problem at the time | Deduplication on the canonical problem, with a test. |
| P2-06 Four unseen rules are renamed training rules | Yes | Unseen items tagged renamed or novel and scored separately. A test proves the four twins compute the same thing. |
| P1-07 Correct final answer accepted after fabricated working | Yes, both checkers | Verified score: every calculation shown must equal its expression and the answer must be the last result. Both checkers implement it separately. |
| P1-08 Different arithmetic limits in the two checkers | Yes: `error` against `1` | One range, plus or minus 10^12 for every number, implemented separately in both, with boundary tests. |
| P2-09 Both checkers accepted malformed output | Yes: `plan garbage balance` and `run garbage out 1 end` | Exact grammar in both checkers. 18 malformed outputs are tested against three task types. |
| P1-10 A run could resume after settings or data changed | By reading the code | Every saved file carries a fingerprint of config, data, vocabulary, seed, arm and commit. A mismatch is refused. |
| P2-11 A damaged newest checkpoint stopped recovery | Yes: `RuntimeError` | Falls back to the previous checkpoint. |
| P2-12 The finished core was not written atomically | By reading the code | Atomic write. A damaged core file is retrained. |
| P2-13 The explanation for zero unseen scores was too strong | Agreed | Corrected in section 5.3. |
| P2-14 Low-data condition still built the core on the full pool | By reading the code | Stated as module-level data efficiency in the code and the spec. |

The review's three decisions on the earlier proposals (check items naming the wrong step, a renaming diagnostic with held-out names, and a development-transfer exam) are accepted and listed in the spec, section 18. They are not built yet.

## 3. Smoke results

Sizes: core 95,582 parameters, about 120,000 trainable parameters per arm, 6,000 training problems, 100 items per exam, one CPU thread.

### 3.1 Equal compute (the spec's main comparison), verified score, percent

| Run id | Validation | Seen | Harder | Combo | Cross | Unseen | Unseen gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 30 | 39 | 2 | 7 | 9 | 0 | +0 |
| smoke-seed1-A-ops | 30 | 39 | 1 | 5 | 5 | 0 | +0 |
| smoke-seed0-B-ops | 18 | 18 | 1 | 8 | 4 | 0 | +0 |
| smoke-seed1-B-ops | 29 | 34 | 1 | 6 | 6 | 0 | +0 |
| smoke-seed0-C-ops | 73 | 76 | 1 | 7 | 6 | 0 | +0 |
| smoke-seed1-C-ops | 76 | 81 | 0 | 5 | 10 | 0 | +0 |
| smoke-seed0-M-ops | 22 | 29 | 0 | 6 | 1 | 0 | +0 |
| smoke-seed1-M-ops | 26 | 40 | 1 | 4 | 4 | 0 | +0 |
| smoke-seed0-T-ops | 41 | 47 | 2 | 9 | 9 | 1 | +1 |
| smoke-seed1-T-ops | 33 | 38 | 1 | 4 | 8 | 1 | +1 |

At equal compute, arms A and B processed 5.19M and 6.85M training tokens against about 3.00M for M, T and C, because they run one module per example.

### 3.2 Equal training tokens (exploratory), verified score, percent

| Run id | Validation | Seen | Harder | Combo | Cross | Unseen | Unseen gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A | 23 | 31 | 0 | 5 | 2 | 0 | +0 |
| smoke-seed1-A | 26 | 31 | 1 | 7 | 4 | 0 | +0 |
| smoke-seed0-B | 12 | 8 | 1 | 4 | 1 | 0 | +0 |
| smoke-seed1-B | 10 | 11 | 1 | 6 | 3 | 0 | +0 |
| smoke-seed0-C | 69 | 76 | 0 | 10 | 8 | 0 | +0 |
| smoke-seed1-C | 73 | 83 | 0 | 5 | 9 | 0 | +0 |
| smoke-seed0-M | 22 | 37 | 0 | 9 | 4 | 0 | +0 |
| smoke-seed1-M | 26 | 40 | 1 | 7 | 7 | 0 | +0 |
| smoke-seed0-T | 43 | 44 | 2 | 11 | 5 | 0 | +0 |
| smoke-seed1-T | 34 | 35 | 2 | 6 | 5 | 1 | +1 |

### 3.3 Verified against answer-only, equal compute, percent

| Run id | Validation, verified / answer-only | Seen, verified / answer-only |
|---|---:|---:|
| smoke-seed0-A-ops | 30 / 46 | 39 / 50 |
| smoke-seed1-A-ops | 30 / 41 | 39 / 54 |
| smoke-seed0-B-ops | 18 / 27 | 18 / 21 |
| smoke-seed1-B-ops | 29 / 34 | 34 / 37 |
| smoke-seed0-C-ops | 73 / 73 | 76 / 76 |
| smoke-seed1-C-ops | 76 / 76 | 81 / 81 |
| smoke-seed0-M-ops | 22 / 37 | 29 / 39 |
| smoke-seed1-M-ops | 26 / 48 | 40 / 52 |
| smoke-seed0-T-ops | 41 / 41 | 47 / 47 |
| smoke-seed1-T-ops | 33 / 33 | 38 / 38 |

The equal-token runs show the same pattern; all twenty runs are in `train.report`.

### 3.4 Cost and behaviour, equal compute

| Run id | Training tokens | Supervised tokens | Padded tokens | Est. operations | Training seconds | Confident errors, unseen | Tool calls per answer | Router accuracy, validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 5,186,539 | 1,665,618 | 8,666,848 | 2.56e+12 | 128 | 55 | 0.15 | 100 |
| smoke-seed1-A-ops | 5,185,721 | 1,673,918 | 8,650,976 | 2.56e+12 | 126 | 61 | 0.21 | 100 |
| smoke-seed0-B-ops | 6,848,677 | 2,187,359 | 9,559,424 | 2.56e+12 | 119 | 56 | 0.36 | 62 |
| smoke-seed1-B-ops | 6,848,960 | 2,199,430 | 9,550,496 | 2.56e+12 | 123 | 55 | 0.17 | 57 |
| smoke-seed0-C-ops | 3,002,114 | 773,345 | 4,551,168 | 2.56e+12 | 102 | 66 | 0.00 | n/a |
| smoke-seed1-C-ops | 3,002,850 | 773,414 | 4,555,520 | 2.56e+12 | 111 | 63 | 0.00 | n/a |
| smoke-seed0-M-ops | 3,001,818 | 962,398 | 5,037,472 | 2.56e+12 | 132 | 64 | 0.52 | n/a |
| smoke-seed1-M-ops | 3,002,261 | 965,014 | 5,036,928 | 2.56e+12 | 125 | 64 | 0.38 | n/a |
| smoke-seed0-T-ops | 3,001,777 | 841,965 | 4,625,280 | 2.56e+12 | 107 | 57 | 0.00 | n/a |
| smoke-seed1-T-ops | 3,001,223 | 841,905 | 4,618,432 | 2.56e+12 | 99 | 41 | 0.00 | n/a |

Money spent: $0. The four commands above took roughly 45 minutes of wall-clock time on 2 CPU cores, two seeds at a time. That figure was watched, not logged.

## 4. Validity gate

Failed. Arm M scored 22 and 26 (verified) on the validation split at equal compute, against the required 60. Under the spec, no arm comparison may be read from these runs.

## 5. Findings

### 5.1 The verified score removed much of the plain model's credit

Arms M, A and B lose 3 to 22 points between answer-only and verified scores; T and C lose nothing. In M's validation outputs (seed 0, equal compute), 15 answers were correct but unverified, and 14 of those were check items: broken working followed by a correct "ok" or "wrong", which a coin gets right half the time. For example:

    work : trips = calc ( ( 3 + 1 + 1 - 1 ) / 1 ) = 4 ; same = calc ( 1 ; same = calc ( 1 ; answer ok

T and C lose nothing by construction: a program's answer comes from running it, so a correct answer from a program is always verified. This is the asymmetry the review pointed out, and the verified score removes it. It also puts M's validation score well below the first report's 41 and 38, which were answer-only and overstated what the plain model could do.

### 5.2 No arm solved anything in an unseen profession

Across all twenty runs, three unseen items were answered with verified reasoning, all of them check items and all by arm T. No solve, plan or unanswerable item in an unseen profession was answered correctly by any arm, for renamed rules or novel ones (full breakdown in `train.report`).

### 5.3 Why the unseen exam fails: a likely cause, not a proven one

On unseen items the models answer with training-profession words. From the equal-compute models, seed 0:

- Asked to plan `quote then rebate` in pricing, arm C wrote `plan : vat`, a bookkeeping word.
- Asked to plan `overtime` in payroll, arm C wrote `plan : reorder` and arm M wrote `missing price`, both inventory words.

The likely cause: unseen-profession words appear in training prompts only as irrelevant facts and are never part of a training answer, so no arm is ever rewarded for writing them. The output layers can produce those words; nothing has taught the models to. The first report said the models "never write an unseen word", which was too strong, and it did not establish this as the cause.

Two other explanations are not ruled out:

- The models may not apply a rule they are shown, even with familiar names. The renaming diagnostic in the spec, section 18, is designed to separate the two: it uses held-out names with rules the models already know.
- Plan answers are the same for every arm, so plan items cannot show any advantage for rule-writing in the first place.

### 5.4 An early signal that is still not a result

Arm C scored highest on the seen-profession exam in all four of its runs (76, 81, 76 and 83, verified), against 29 to 40 for M. With a failed validity gate and toy sizes, this supports nothing. It is recorded so nobody rediscovers it and mistakes it for a finding.

### 5.5 Arm B's router is weak

Arm B's router picks the right task module 57 to 71% of the time on validation; arm A's picks the right profession every time. B's modules are split by task type, and the prompt shows the task in a word or two near the end. At this size the router does not learn that reliably, which may explain much of B's low score.

## 6. Where the prototype still differs from the spec

| Spec | Prototype | Why |
|---|---|---|
| Checkpoint every 10 minutes | Checkpoint every fixed number of steps, and on SIGTERM | Deterministic and testable. A time trigger is a small addition for the GPU run. |
| Check items name the wrong step | Check items answer only ok or wrong | Accepted change, not yet built (spec section 18). |
| Plan answers verified by executing them | Compared with the one valid order | Every chain is linear, so there is exactly one valid plan. |
| Checkpoints copied off the machine | Kept locally | No rented machine is in use yet. |
| Second checker on a 5% sample | Every twentieth item | Same rate, fixed positions. |
| Primary metric per GPU-hour | Per CPU-hour in the ledger | No GPU yet. |

## 7. Not verified

- Nothing has run on a GPU. Speed, memory and reproducibility there are unknown.
- The `full` scale config has never been trained.
- The low-data condition has not been run.
- Retention runs and cross-seed statistics are not built.
- The three accepted changes in spec section 18 are not built, so the unseen exam cannot yet separate the arms.
