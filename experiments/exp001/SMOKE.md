# EXP-001 CPU prototype: what was measured and what failed

Date: 22 December 2026. CPU only, no GPU, no paid compute, no pretrained weights.

This is a smoke test. It proves that the generator, the checkers, all five arms, checkpointing and the ledger work end to end. It is not a comparison of architectures, and nothing below should be read as one: the validity gate failed (as expected at this size), there are two seeds, and the models are about 0.2M parameters against the spec's 11M.

Every score in the two results tables comes from `experiments/exp001/smoke/ledger.jsonl`, produced at commit `81b266a` with `python -m train.run --scale smoke --arm all --seed 0` and `--seed 1`. The breakdown by task type comes from `python -m train.inspect`, which reloads the saved models; it is not in the ledger.

## 1. What was built

| Spec item | State |
|---|---|
| Task generator, four professions, three task types, unanswerable items | Built |
| Five exams: seen, harder, new rule combinations, cross-profession, unseen professions | Built |
| Calc tool and program interpreter sharing one evaluator | Built |
| Two independently written checkers | Built |
| Core model and the five arms M, T, A, B, C with equal trainable parameters | Built |
| Routers for A and B; equal-weight combination for A on unseen and cross-profession exams | Built |
| Checkpoints, SIGTERM handling, resume | Built |
| Run ledger with tokens, estimated operations, seconds, money | Built |
| Starting scores measured before training | Built |
| Low-data condition | Flag exists (`--pool-frac`), not run |
| Retention continuation | Not built |
| Statistics across seeds (intervals, the six comparisons) | Not built |
| GPU run at spec scale | Not built into the command; blocked until the owner approves |

## 2. Tests

`python -m pytest tests -q` gives `22 passed in 107.68s` on 2 CPU cores (last run of this session).

| Test | What it proves |
|---|---|
| Both checkers agree on the truth of 10,000 generated items | Spec Stage 0a check |
| Both checkers accept every correct target in all three answer styles | Grading does not favour an arm |
| Both checkers agree on about 10,000 deliberately damaged outputs | Grading of wrong answers is consistent |
| No prompt is shared between training, validation and any exam | No direct leakage |
| Reserved rule pairs never appear in training, validation, seen or harder items | The combination exam is really new |
| Training uses only the two training professions, one at a time | Cross-profession and unseen exams are really new |
| No unseen-profession rule appears in any training prompt | No leakage of unseen rules |
| At least 95% of unseen-exam tokens are in the training vocabulary | Spec's token rule (measured: all of them) |
| Tool output is exactly what is masked out of the training loss | Arms are not trained to imitate the calculator |
| All arms have trainable parameter counts within 2% at every scale | Equal budgets |
| All arms spend the same token budget within 2% | Equal budgets |
| Same seed gives identical losses, scores and outputs | Reproducible |
| A different seed gives a different model | Seeds do something |
| A run killed by SIGTERM resumes and matches an uninterrupted run | Spec section 10 |
| No file loads pretrained weights | Owner rule |

Resume, measured separately at the smallest scale: an uninterrupted run and a run killed at step 7 and resumed both ended at step 89 with validation loss 1.79232 and identical scores on every exam. The spec allows 1% difference; on CPU the difference was zero.

## 3. Smoke results

Sizes: core 95,582 parameters, about 120,000 trainable parameters per arm, 6,000 training problems, 100 items per exam, 3.0M training tokens per arm, one CPU thread.

Final score on each exam, percent correct:

| Arm | Seed | Validation | Seen | Harder | Combo | Cross | Unseen | Unseen at start | Unseen gain | Run id |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 0 | 43 | 43 | 6 | 12 | 13 | 8 | 0 | +8 | smoke-seed0-A |
| A | 1 | 37 | 40 | 3 | 11 | 6 | 4 | 0 | +4 | smoke-seed1-A |
| B | 0 | 27 | 23 | 3 | 14 | 12 | 12 | 0 | +12 | smoke-seed0-B |
| B | 1 | 19 | 14 | 3 | 11 | 12 | 6 | 0 | +6 | smoke-seed1-B |
| C | 0 | 58 | 69 | 3 | 6 | 3 | 0 | 0 | +0 | smoke-seed0-C |
| C | 1 | 66 | 72 | 1 | 6 | 7 | 0 | 0 | +0 | smoke-seed1-C |
| M | 0 | 41 | 45 | 3 | 11 | 12 | 5 | 0 | +5 | smoke-seed0-M |
| M | 1 | 38 | 48 | 5 | 17 | 14 | 4 | 0 | +4 | smoke-seed1-M |
| T | 0 | 28 | 42 | 6 | 6 | 3 | 0 | 0 | +0 | smoke-seed0-T |
| T | 1 | 30 | 39 | 1 | 7 | 5 | 0 | 0 | +0 | smoke-seed1-T |

Cost and behaviour:

| Arm | Seed | Confident errors, unseen | Tokens per answer | Tool calls per answer | Training tokens | Training seconds | Est. operations | Router accuracy, validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | 47 | 13.1 | 0.38 | 3,001,767 | 92 | 1.48e+12 | 100 |
| A | 1 | 19 | 16.8 | 0.65 | 3,001,759 | 97 | 1.48e+12 | 100 |
| B | 0 | 55 | 21.7 | 0.59 | 3,001,183 | 68 | 1.12e+12 | 63 |
| B | 1 | 65 | 12.2 | 0.37 | 3,000,037 | 68 | 1.12e+12 | 77 |
| C | 0 | 26 | 6.2 | 0.00 | 3,001,650 | 122 | 2.56e+12 | n/a |
| C | 1 | 15 | 4.0 | 0.00 | 3,000,566 | 115 | 2.56e+12 | n/a |
| M | 0 | 55 | 13.9 | 0.55 | 3,002,155 | 135 | 2.56e+12 | n/a |
| M | 1 | 15 | 13.0 | 0.34 | 3,000,175 | 129 | 2.56e+12 | n/a |
| T | 0 | 27 | 7.7 | 0.00 | 3,001,156 | 110 | 2.56e+12 | n/a |
| T | 1 | 25 | 5.2 | 0.00 | 3,000,507 | 106 | 2.56e+12 | n/a |

Money spent: $0. Both seeds, all five arms, took roughly 20 minutes of wall-clock time on 2 CPU cores, running the two seeds side by side. That figure was watched, not logged.

## 4. Validity gate

Failed, as expected at this size. Arm M scored 41 and 38 on the validation split against the required 60. Under the spec, no arm comparison may be read from these runs.

## 5. Failures and findings

### 5.1 No arm solved anything in an unseen profession

Unseen-exam results by task type, correct out of total (from `train.inspect`):

| Arm | Seed | Check | Plan | Solve | Unanswerable |
|---|---:|---:|---:|---:|---:|
| A | 0 | 7 / 23 | 0 / 30 | 1 / 29 | 0 / 18 |
| A | 1 | 4 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| B | 0 | 12 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| B | 1 | 6 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| C | 0 | 0 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| C | 1 | 0 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| M | 0 | 5 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| M | 1 | 4 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| T | 0 | 0 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |
| T | 1 | 0 / 23 | 0 / 30 | 0 / 29 | 0 / 18 |

Across all ten runs, one solve item was answered correctly and no plan or unanswerable item was.

### 5.2 The unseen scores above zero are guessing

A check item is answered "ok" or "wrong", so a blind guess is right half the time. Every unseen point scored by A, B and M except one came from check items, and none of them beat a coin: the best was 12 of 23. So the "Unseen gain" column above measures guessing, not capability. Arms T and C scored zero because they answer check items through a program, and their programs failed.

### 5.3 Why the unseen exam failed: the models never write an unseen word

On unseen items the models answered with training-profession words. Examples from seed 0:

- Asked to plan `rebate` in pricing, arm M wrote `plan : trips`, an inventory word.
- Asked for `crew` in payroll, arm C wrote `missing boxes income`.
- Arm C declined 74 of 100 unseen items by naming a missing training-profession value.

The cause is in the task design, not in one arm. Unseen-profession words do appear in training prompts, as irrelevant facts, so the spec's 95% token rule passes. But no training answer ever contains one, so no arm ever learns to write them. Reading a new rule and copying its names into an answer is exactly the skill the exam needs, and nothing in training asks for it with these words.

### 5.4 An early signal that is not a result

Arm C scored highest on the seen-profession exam in both seeds (69 and 72, against 45 and 48 for M). On the same exam it scored 26 of 27 on plan items and 26 of 38 on solve items in seed 0. This is two seeds at toy size with a failed validity gate, so it supports nothing. It is recorded so that nobody rediscovers it and mistakes it for a finding.

### 5.5 The second checker caught two real ambiguities

While testing on damaged outputs, the two checkers at first disagreed on 32 of about 10,000. Both checkers were "right" under different readings of the language:

- One evaluated only the branch of a conditional that was taken; the other evaluated both, so an unknown name in the unused branch was an error for one and not the other.
- One read `0 6` as six; the other rejected a number with a leading zero.

A third disagreement was in how much text after the word `answer` is read. All three are now defined in one way and implemented separately in both checkers: both branches are evaluated, leading zeros are errors, and only the number directly after `answer` is read. Without the second checker these would have been silent grading differences between arms that use the interpreter and arms that do not.

### 5.6 Numbers depend on the CPU thread count

An earlier probe of arm M, seed 0, with two threads scored 49 on the seen exam; the ledger run with one thread scored 45. Same code and seed. The code now pins one thread, and the reproducibility test passes at that setting. Any GPU run will need its own reproducibility check, and the spec already allows for results that do not repeat bit for bit.

## 6. Where the prototype differs from the spec

| Spec | Prototype | Why |
|---|---|---|
| Equal budget in GPU-seconds | Equal budget in training tokens | Token counts repeat exactly on CPU; seconds do not. Seconds are still recorded. |
| Checkpoint every 10 minutes | Checkpoint every fixed number of steps, and on SIGTERM | Deterministic and testable. A time-based trigger is a small addition for the GPU run. |
| Check tasks name the wrong step | Check tasks answer only "ok" or "wrong" | Simpler first version. See 5.2: this made the items guessable. |
| Plan answers are verified by executing them | Plan answers are compared with the one valid order | Every chain is linear, so there is exactly one valid plan. |
| Checkpoints copied off the machine | Kept locally | No rented machine is in use yet. |
| Second checker on a 5% sample | Every twentieth item | Same rate, fixed positions. |
| Estimated operations | A simple formula stored with each run | It ignores embeddings, attention's quadratic term and evaluation. |

## 7. Suggested changes to the spec

Not applied. These need the owner's decision and a review, because they change what the experiment measures.

1. Stop counting guessable items at face value. Either make check items name the wrong step, as the spec originally said, or score them against the 50% guessing rate. Report every exam by task type in the ledger.
2. Give every arm a fair chance to write new words. Options: let training answers include the words of the unseen professions in some harmless role, or add a copy mechanism to the model (see `docs/METHODS.md`, lead 3). As designed, the unseen exam may sit at zero for every arm at any scale, and then it cannot separate them.
3. Add a second validity gate: before any comparison is read, at least the plain model must score above the guessing floor on the unseen exam in the pilot. If nothing can, the exam is redesigned first.

## 8. Not verified

- Nothing has been run on a GPU. Speed, memory and reproducibility there are unknown.
- The `full` scale config has never been trained. Its parameter counts were checked (about 7.75M core, 3.0M per arm); its token budgets are placeholders.
- The low-data flag has not been run.
- Test-time route selection for arms A and B processes a whole exam in one batch. That is fine at 100 items and needs chunking before 1,000-item exams.
- Whether larger models cross the validity gate on these tasks is unknown.
