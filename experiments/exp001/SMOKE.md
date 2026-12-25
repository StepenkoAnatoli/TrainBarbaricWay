# EXP-001 CPU prototype: what was measured and what failed

Date: 23 December 2026. CPU only, no GPU, no paid compute, no pretrained weights.

This is a smoke test. It proves that the generator, both checkers, all six arms, the exams, the gates, checkpointing, rescoring and the ledgers work end to end. It is not a comparison of architectures: the validity gate failed, there are two seeds, and the models are about 0.4M parameters against the spec's 11M.

This is the tenth version of this report: the redesign of spec section 20, with the fixes of revision 15 after its review. Every number below comes from `experiments/exp001/smoke/ledger.jsonl`, produced at `779d639` from a clean tree (the ledger records `git_dirty: false`, training hash `758e6a00d584c2d1` and evaluation hash `ef3145f4b0f689a5` for all 24 runs), with:

    python -m train.run --scale smoke --arm all --seed 0 --budget ops
    python -m train.run --scale smoke --arm all --seed 1 --budget ops
    python -m train.run --scale smoke --arm all --seed 0
    python -m train.run --scale smoke --arm all --seed 1

Tables are printed by `python -m train.report experiments/exp001/smoke/ledger.jsonl`. The breakdowns in section 4 come from reloading the saved models; they are not in the ledger.

The final exams were never built. `python -m train.exam --scale smoke` refused at both budgets: arm M reached 60 on validation in 0 of 2 seeds, measured again from the saved models.

## 1. Tests

`python -m pytest tests -q` gives `188 passed in 3395.97s` on 2 CPU cores, on the code committed as `779d639`.

New in this version (review of `8a5c5d8`): a routed arm's output is the router-weighted mixture of its modules' probabilities (the review's numbers); the copy head stays exactly normalised with a 200,000-word vocabulary; a rescore interrupted between a run's result file and its ledger line is repaired by the next rescore; an edit to the exam command, such as its gate threshold, changes the evaluation fingerprint. The normalisation and interruption tests fail on the previous behaviour, checked in a separate copy of the repository.

New in version 9:
- Every rule reads back exactly in both forms, through the generator's own parser and through checker 2's independent one; a misread reordered rule gives checker 2 no formula to match.
- Both forms appear in every split at about half each, and twins share their form.
- Random names appear only in training, on about half of it. The pool shares no word with any profession, held-out name or the grammar. A renamed item is its original under other names, in its prompt, all three answer styles and its instance key. A renamed training item cannot hide its original from an exam.
- The vocabulary holds every name even when training never shows it.
- The interpreter's reply to `show end` is the only unlearned part of a program check answer; a forged reply, an old `out wrong NAME` verdict and fixed verdicts after the real reply all score nothing.
- Every module and arm E has the same parameter budget as before (E: core plus one module, within 2%); arm E's token budget is the core's plus a module's.
- An evaluation-only edit changes only the evaluation hash, a training edit only the training hash, and report, inspection, exam and ledger code change neither. After an evaluation change, a finished run is refused until rescored; rescoring keeps its training record and weights; a training change is refused for rescoring.
- Weight decay applies to linear weights only; the learning rate warms up, then follows the cosine down to a tenth.
- The copy head puts all its mass on words already in the context when its gate is closed, even against an output layer that prefers another word.
- During generation the interpreter answers `show end` before the model gives its verdict.

Checked by breaking the code in a separate copy of the repository: a rename that misses the answer, a vocabulary without every name, a reordered form with its inputs swapped, and checker 2 dropping brackets each make between one and seven tests fail.

## 2. What the redesign changed

| Item (spec 20) | Built |
|---|---|
| Copy head and random training names (20.1) | Every module, and arm E, mixes its output layer with copying a word from the context, through a gate. Half the training items have every name replaced from a pool of 400 made-up names. |
| Check items the same task in every arm (20.2) | A check program ends `show`; the interpreter prints every step's value; the model then writes `answer ok` or `answer wrong NAME VALUE`. |
| Rules in words, in two forms (20.3) | `NAME is ...` in the program's order or reordered (operation first). Each item gets one form at random; twins share it; every score is also given per form. |
| Core trained on answers (20.4) | The frozen core learns from prompts with answers in all three styles. |
| Arm E (20.5) | One model, about core plus one module in size, trained from random weights on worked answers, with the core's budget plus a module's. |
| Optimiser (20.6) | AdamW; weight decay 0.01 on linear weights only; gradient clipping at 1.0; linear warm-up, then cosine to a tenth of the peak. In the config. |
| Fingerprints (20.7) | Training and evaluation fingerprints; `--rescore` scores finished runs again after an evaluation-only change. |
| Smoke budgets | The larger vocabulary (542 words, from 122) made a module's output layer bigger, so the smoke module budget rose from 120,000 to 240,000 parameters (tiny: 40,000 to 120,000), and the equal-compute budget from 5×10¹² to 8.7×10¹², about what arm M uses at equal tokens. |

## 3. Results

### 3.1 Grounded score on every development exam

| Run id | Budget | Validation | Seen | Harder | Combo | Cross | Unseen | Renamed | Transfer | Unseen gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *guessing floor* | | 18 | 31 | 4 | 6 | 4 | 13 | 15 | 12 | |
| smoke-seed0-A-ops | ops | 17 | 30 | 0 | 3 | 10 | 6 | 3 | 7 | +2 |
| smoke-seed1-A-ops | ops | 21 | 30 | 0 | 2 | 7 | 10 | 9 | 11 | +5 |
| smoke-seed0-B-ops | ops | 14 | 26 | 1 | 4 | 4 | 2 | 1 | 4 | +2 |
| smoke-seed1-B-ops | ops | 4 | 7 | 0 | 1 | 1 | 1 | 1 | 1 | +2 |
| smoke-seed0-C-ops | ops | 45 | 54 | 1 | 21 | 15 | 9 | 11 | 13 | +2 |
| smoke-seed1-C-ops | ops | 46 | 52 | 0 | 12 | 14 | 12 | 12 | 12 | +7 |
| smoke-seed0-E-ops | ops | 26 | 32 | 0 | 14 | 17 | 12 | 11 | 10 | +10 |
| smoke-seed1-E-ops | ops | 21 | 34 | 0 | 6 | 7 | 11 | 5 | 5 | +12 |
| smoke-seed0-M-ops | ops | 17 | 25 | 0 | 2 | 10 | 7 | 5 | 6 | +5 |
| smoke-seed1-M-ops | ops | 20 | 29 | 0 | 9 | 9 | 9 | 6 | 10 | +5 |
| smoke-seed0-T-ops | ops | 16 | 32 | 0 | 14 | 15 | 7 | 5 | 16 | +2 |
| smoke-seed1-T-ops | ops | 19 | 35 | 0 | 12 | 12 | 10 | 7 | 12 | +7 |
| smoke-seed0-A | tokens | 16 | 24 | 0 | 1 | 10 | 5 | 4 | 11 | +0 |
| smoke-seed1-A | tokens | 14 | 27 | 0 | 1 | 11 | 7 | 6 | 13 | +2 |
| smoke-seed0-B | tokens | 9 | 8 | 1 | 0 | 1 | 0 | 1 | 3 | +0 |
| smoke-seed1-B | tokens | 5 | 4 | 2 | 2 | 1 | 2 | 1 | 2 | +5 |
| smoke-seed0-C | tokens | 47 | 55 | 1 | 20 | 13 | 9 | 13 | 12 | +5 |
| smoke-seed1-C | tokens | 43 | 52 | 0 | 12 | 13 | 10 | 15 | 11 | +10 |
| smoke-seed0-E | tokens | 34 | 46 | 1 | 13 | 16 | 8 | 6 | 10 | +5 |
| smoke-seed1-E | tokens | 28 | 39 | 0 | 13 | 11 | 10 | 5 | 7 | +7 |
| smoke-seed0-M | tokens | 15 | 26 | 0 | 3 | 10 | 5 | 5 | 9 | +0 |
| smoke-seed1-M | tokens | 15 | 30 | 0 | 9 | 14 | 10 | 5 | 11 | +5 |
| smoke-seed0-T | tokens | 22 | 33 | 0 | 16 | 15 | 9 | 4 | 11 | +10 |
| smoke-seed1-T | tokens | 16 | 32 | 0 | 7 | 11 | 8 | 6 | 12 | +7 |

### 3.2 By rule form

| Run id | Validation: words / reordered | Dev seen | Dev unseen | Dev renamed | Dev transfer | Unseen gain: words / reordered |
|---|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 14 / 20 | 41 / 20 | 8 / 2 | 0 / 7 | 4 / 10 | +8 / +2 |
| smoke-seed1-A-ops | 24 / 18 | 46 / 17 | 14 / 5 | 9 / 9 | 6 / 15 | +14 / +5 |
| smoke-seed0-B-ops | 12 / 16 | 39 / 15 | 2 / 2 | 0 / 2 | 4 / 4 | +2 / +2 |
| smoke-seed1-B-ops | 4 / 4 | 11 / 4 | 0 / 2 | 0 / 2 | 0 / 2 | +0 / +2 |
| smoke-seed0-C-ops | 47 / 43 | 67 / 43 | 14 / 2 | 15 / 7 | 8 / 17 | +14 / +2 |
| smoke-seed1-C-ops | 47 / 45 | 63 / 43 | 15 / 7 | 13 / 11 | 8 / 15 | +15 / +7 |
| smoke-seed0-E-ops | 29 / 22 | 48 / 19 | 14 / 10 | 7 / 15 | 10 / 10 | +14 / +10 |
| smoke-seed1-E-ops | 20 / 22 | 52 / 19 | 10 / 12 | 4 / 7 | 4 / 6 | +10 / +12 |
| smoke-seed0-M-ops | 18 / 16 | 37 / 15 | 8 / 5 | 4 / 7 | 0 / 12 | +8 / +5 |
| smoke-seed1-M-ops | 16 / 24 | 41 / 19 | 12 / 5 | 6 / 7 | 8 / 12 | +12 / +5 |
| smoke-seed0-T-ops | 18 / 14 | 46 / 20 | 10 / 2 | 4 / 7 | 10 / 21 | +10 / +2 |
| smoke-seed1-T-ops | 20 / 18 | 46 / 26 | 12 / 7 | 7 / 7 | 8 / 15 | +12 / +7 |
| smoke-seed0-A | 12 / 20 | 37 / 13 | 8 / 0 | 2 / 7 | 8 / 13 | +8 / +0 |
| smoke-seed1-A | 12 / 16 | 39 / 17 | 10 / 2 | 4 / 9 | 10 / 15 | +10 / +2 |
| smoke-seed0-B | 8 / 10 | 15 / 2 | 0 / 0 | 0 / 2 | 2 / 4 | +0 / +0 |
| smoke-seed1-B | 2 / 8 | 9 / 0 | 0 / 5 | 2 / 0 | 0 / 4 | +0 / +5 |
| smoke-seed0-C | 51 / 43 | 70 / 43 | 12 / 5 | 17 / 9 | 10 / 13 | +12 / +5 |
| smoke-seed1-C | 49 / 37 | 65 / 41 | 10 / 10 | 17 / 13 | 10 / 12 | +10 / +10 |
| smoke-seed0-E | 43 / 24 | 59 / 35 | 10 / 5 | 4 / 9 | 8 / 12 | +10 / +5 |
| smoke-seed1-E | 29 / 27 | 57 / 24 | 12 / 7 | 6 / 4 | 2 / 12 | +12 / +7 |
| smoke-seed0-M | 14 / 16 | 39 / 15 | 8 / 0 | 4 / 7 | 4 / 13 | +8 / +0 |
| smoke-seed1-M | 16 / 14 | 46 / 17 | 14 / 5 | 4 / 7 | 10 / 12 | +14 / +5 |
| smoke-seed0-T | 20 / 24 | 48 / 20 | 8 / 10 | 2 / 7 | 8 / 13 | +8 / +10 |
| smoke-seed1-T | 16 / 16 | 43 / 22 | 8 / 7 | 6 / 7 | 8 / 15 | +8 / +7 |

Guessing floors by form (same order / reordered): validation 18 / 18, seen 30 / 31, unseen 12 / 15, renamed 13 / 17, transfer 6 / 17. Each form has about 50 items per exam, so one item is about 2 points.

### 3.3 Cost and behaviour

| Run id | Training tokens | Supervised tokens | Padded tokens | Est. operations | Training seconds | Confident errors, unseen | Tool calls per answer | Router accuracy, validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke-seed0-A-ops | 5,146,323 | 1,429,443 | 8,424,832 | 8.70e+12 | 221 | 85 | 0.88 | 99 |
| smoke-seed1-A-ops | 5,140,793 | 1,431,060 | 8,420,832 | 8.70e+12 | 249 | 79 | 0.80 | 100 |
| smoke-seed0-B-ops | 7,903,848 | 2,187,019 | 11,214,624 | 8.70e+12 | 268 | 78 | 0.89 | 88 |
| smoke-seed1-B-ops | 7,902,148 | 2,199,184 | 11,211,360 | 8.70e+12 | 239 | 86 | 1.04 | 78 |
| smoke-seed0-C-ops | 2,976,107 | 682,828 | 4,991,808 | 8.70e+12 | 183 | 80 | 0.32 | n/a |
| smoke-seed1-C-ops | 2,969,332 | 679,417 | 4,993,568 | 8.71e+12 | 194 | 83 | 0.27 | n/a |
| smoke-seed0-E-ops | 2,768,709 | 2,610,603 | 4,548,160 | 1.07e+13 | 224 | 81 | 1.04 | n/a |
| smoke-seed1-E-ops | 2,761,720 | 2,602,948 | 4,545,952 | 1.07e+13 | 251 | 83 | 1.01 | n/a |
| smoke-seed0-M-ops | 3,023,989 | 840,037 | 4,960,864 | 8.70e+12 | 196 | 84 | 0.88 | n/a |
| smoke-seed1-M-ops | 3,021,666 | 841,484 | 4,961,280 | 8.70e+12 | 191 | 84 | 0.99 | n/a |
| smoke-seed0-T-ops | 2,930,020 | 734,516 | 4,972,672 | 8.70e+12 | 217 | 86 | 0.29 | n/a |
| smoke-seed1-T-ops | 2,941,050 | 735,786 | 4,972,768 | 8.70e+12 | 185 | 80 | 0.32 | n/a |
| smoke-seed0-A | 3,001,592 | 836,517 | 4,917,888 | 5.08e+12 | 137 | 88 | 1.00 | 100 |
| smoke-seed1-A | 3,000,441 | 830,301 | 4,921,536 | 5.08e+12 | 135 | 89 | 0.88 | 100 |
| smoke-seed0-B | 3,000,908 | 838,642 | 4,267,456 | 3.32e+12 | 94 | 75 | 0.89 | 79 |
| smoke-seed1-B | 3,000,423 | 831,796 | 4,254,592 | 3.30e+12 | 89 | 74 | 1.00 | 76 |
| smoke-seed0-C | 3,000,201 | 687,259 | 5,034,528 | 8.78e+12 | 177 | 83 | 0.33 | n/a |
| smoke-seed1-C | 3,001,696 | 686,329 | 5,036,064 | 8.78e+12 | 188 | 83 | 0.27 | n/a |
| smoke-seed0-E | 4,500,468 | 4,241,444 | 7,392,192 | 1.73e+13 | 366 | 66 | 0.96 | n/a |
| smoke-seed1-E | 4,502,002 | 4,243,502 | 7,388,672 | 1.73e+13 | 379 | 70 | 0.86 | n/a |
| smoke-seed0-M | 3,001,788 | 833,751 | 4,943,648 | 8.67e+12 | 196 | 82 | 1.08 | n/a |
| smoke-seed1-M | 3,001,186 | 834,884 | 4,927,488 | 8.64e+12 | 192 | 83 | 0.99 | n/a |
| smoke-seed0-T | 3,000,340 | 752,618 | 5,081,792 | 8.89e+12 | 187 | 81 | 0.27 | n/a |
| smoke-seed1-T | 3,000,292 | 753,168 | 5,071,520 | 8.87e+12 | 210 | 86 | 0.31 | n/a |

At equal compute arm E gets the core's measured operations as well as arm_ops, so its total is about 1.07×10¹³. Measured training seconds at equal compute ranged from 183 to 268 (180 to 283 in version 9, for the same weights). They vary with the machine from one set of runs to the next, so they say nothing about the arms.

Money spent: $0. The runs took about four and a half hours on 2 CPU cores, one at a time, in four batches of six.

Against version 9's runs at `ffad924`, all 24 trained to exactly the same weights (by checkpoint hash): the copy head's normalisation fix subtracts the same constant from every log-probability, which does not change training. Only arms A and B scored differently, because their modules are now mixed correctly: B's validation score rose in three of four runs (9 to 14 at equal compute, seed 0), and A's fell from 18 to 17 in one. No finding below changes.

## 4. Findings

### 4.1 The copy head works: every name written comes from the problem

Reloading the equal-compute models of arms M, C and E for both seeds and reading what they wrote on `dev_renamed` and `dev_unseen`:

| Arm, seed | Names written, renamed / unseen | In the problem | Training names the problem lacks |
|---|---:|---:|---:|
| M, 0 | 201 / 172 | 100% | 0 |
| C, 0 | 673 / 714 | 100% | 0 |
| E, 0 | 191 / 192 | 100% | 0 |
| M, 1 | 168 / 176 | 100% | 0 |
| C, 1 | 688 / 520 | 100% | 0 |
| E, 1 | 201 / 215 | 100% | 0 |

Before the redesign, every decline on `dev_renamed` named a training input the problem did not contain (55 of 55 for C, 62 of 62 for M), and no arm could write a held-out name. Now every arm writes the held-out names (`trosk`, `plim`, `gorv`). The first failure the whole-repository review found is fixed: the unseen, renamed and transfer exams can now move.

### 4.2 But no arm applies an unfamiliar rule yet

- Every unseen and renamed score is at or below its guessing floor. Three of the 24 transfer scores are above theirs, by 1 to 4 points: C seed 0 at equal compute (13 against 12), T seed 0 at equal compute (16 against 12) and A seed 1 at equal tokens (13 against 12). Almost all of their points come from plan items (9, 14 and 13 of 24); they solve 3, 1 and 0 of 39 transfer calculations, so none of them applies a transferred rule. On the unseen exam almost every point comes from plan items; no arm solves an unseen calculation (one exception: C, 4% once). This is the same at both budgets.
- Arm M is at or near its floor even on validation and the seen exam (15 to 20, against 18; 25 to 30, against 31). Its validation loss is lower than before the redesign (0.53 against 0.76), so it fits training answers better, but it copies the wrong digits from the facts and almost never declines an unanswerable problem (0 to 10% on validation, against 53% in the last version's seed 0). A likely reason: half the training items now have random names, so a model can no longer memorise which inputs each rule needs; it has to check the facts, and a model of this size has not learned to.
- So the redesign's first check (20.1: arm M beats its floor on `dev_renamed`) fails at smoke scale, but for a different reason than before: the names can be written, the reasoning is missing.

### 4.3 The gap between the rule forms is visible, as designed

- Arm C solves 97 to 100% of the validation calculation items in both forms, so it can untangle the reordered form for rules it has trained on.
- On the unseen exam C's gain at equal compute is +14 and +15 on the same-order form, where its program is close to a copy of the rule line, but +2 and +7 on the reordered form.
- Arm E's gain is +10 and +12 on the reordered form, the largest of any arm at equal compute; all others are +2 to +7. At equal tokens it does not lead: E gets +5 and +7, C +5 and +10, T +10 and +7.
- With about 40 reordered unseen items per seed, one item is 2.4 points, and every unseen score is below its floor, so none of these gaps is evidence of an architecture effect.

### 4.4 Check items: still nothing above chance

Every arm scores 0 on check items on validation, except three runs that get 1 of 17 pairs (arms C, M and T at equal compute, seed 1). That is chance level. The program arms now see every step's value before their verdict (20.2), so the unfairness found in version 6 is gone, but no arm at this size compares a proposal with the computed values.

### 4.5 What this means for the next step

The redesign removed the structural zero: the primary metric can now move. At smoke scale it does not, because the models cannot yet solve unfamiliar problems even when they can write their names. The next informative test is a larger CPU run of arm M alone (a few million parameters, more data), to see whether arm M can beat its floors on the seen and renaming exams at all before any comparison of arms (spec 20.1).

## 5. Where the prototype still differs from the spec

| Spec | Prototype | Why |
|---|---|---|
| Checkpoint every 10 minutes | Every fixed number of steps, and on SIGTERM | Deterministic and testable. A time trigger is needed for the GPU run (spec section 18). |
| Plan answers verified by executing them | Compared with the one valid order | Every chain is linear, so there is exactly one valid plan. |
| Checkpoints copied off the machine | Kept locally | No rented machine is in use yet. |
| Second checker on a 5% sample | Every twentieth item | Same rate, fixed positions. |
| Primary metric per GPU-hour | Per CPU-hour, on development exams | No GPU yet, and the final exams are sealed. |
| Guessing floors per form | Computed for this report only | `train/report.py` prints the floors of whole exams. |

## 6. Not verified

- Nothing has run on a GPU, and the `full` config has never been trained; its budgets are placeholders.
- The low-data condition, retention runs and cross-seed statistics are not built or run.
- A chance baseline for pair scores, from each run's own verdict rates, is not built.
- The smaller findings of the whole-repository review that section 20 does not cover (gates checked only after every arm is trained, the win rule's power, seconds in the metric, the second gate passable by plans and declines, exact equality on re-measurement, checker 1's empty calc, deep nesting) are not fixed.
- The name probe in 4.1 is a script run for this report, not part of the ledger or the tests.

## 7. Review history

### Review of the redesign at `8a5c5d8` (PR #4)

| Finding | Reproduced here | Change |
|---|---|---|
| P1 Arms A and B mixed their modules' log-probabilities linearly, so the chosen word could differ from the probability mixture | Yes, with the review's numbers | The evaluation code mixes probabilities: log of the router-weighted sum, computed stably |
| P1 The exam command, with both gates and final-exam scoring, was in neither fingerprint | Yes | `train/exam.py` and `train/rescore.py` are in the evaluation fingerprint; changing the gate threshold changes it (test) |
| P2 A rescore interrupted between result file and ledger line left no current ledger record | Yes, by reading; a test now interrupts it | A run found already current is registered again |
| P2 Scoring code in the training file forced retraining for scoring changes | Yes | Scoring moved to `train/evaluate.py`, rescoring to `train/rescore.py`; the training file only trains |
| P3 The copy head's floor made probabilities sum to slightly more than one | Yes: 1.0002 with 200,000 words | The floor's total is divided out |

The reviews below are of the prototype before the redesign (PR #2). Their scores are from the runs of their day.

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

