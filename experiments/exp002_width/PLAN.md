# EXP-002a: does training on wider prompts fix the three-rule-line collapse?

Written before any run. CPU only, $0, no pretrained weights, sealed exams untouched.

## Why

- Training prompts print one or two rule lines, never three. The harder exam always prints three (each profession has three rules).
- Printing a profession's third rule as an unused line collapses every arm checked, even on one-rule problems. Arm C solve at depth 1 goes from 47/55 to 2/42 (`experiments/diagnostics/rule_lines.py`).
- So the harder exam's 0 says nothing yet about depth. A position-encoding test would read 0 against 0, so it waits until a model has skill on wide prompts (step 3).

## Change

`decoy_lines` (scale `smoke_wide`): each training prompt gets 0–2 extra rule lines, chosen uniformly.

- Each decoy has the shape of a random rule template, with every name replaced by a training-pool name not otherwise in the prompt.
- No real rule name is ever printed as a decoy, so no reserved pair (combo) or cross-profession pair (cross) is ever shown together in training.
- Decoys use their own random stream. The training problems, answers and instances, the validation split and every exam are byte-identical to `smoke` (tested).
- Equal training tokens, so wide runs see somewhat fewer problems for the same budget.

## Runs

| | arm C | arm E |
|---|---|---|
| `smoke` (baseline) | seeds 0, 1, 2 | seeds 0, 1, 2 |
| `smoke_wide` | seeds 0, 1, 2 | seeds 0, 1, 2 |

12 runs, `--budget tokens`, written to `runs/exp002`. The generator changed, so the baselines are retrained under the new code rather than taken from the EXP-001 smoke runs.

## Measurement

`experiments/exp002_width/probe.py` builds development-only control sets.

- **Size and exclusions:** 300 answerable solve or plan items each, excluding every instance in the training pool, the validation split and the development exams.
- **Numbers:** up to 99, except in big.
- **Scoring:** solve and plan are scored separately (grounded), never as one total.

| Set | Chains | Rule lines printed |
|---|---|---|
| plain1, plain2 | seen chains of depth 1 / 2 | as generated (1–2) |
| three1, three2 | seen chains of depth 1 / 2 | all three rules of the profession |
| deep | the harder exam's three-rule chains | 3 |
| big | seen chains, numbers up to 999 | as generated |

The usual run scores (validation, development exams) are recorded too, as a regression check.

## Decision rule (per arm; solve items, three1 and three2 pooled)

- **Positive** if in all 3 seeds the wide run's three-line solve rate is at least half of its own plain solve rate (plain1 and plain2 pooled), and the plain solve rate is no more than 10 points below the baseline run of the same seed.
- **Negative** if the wide run's three-line solve rate stays below 20% in every seed.
- Anything else is **inconclusive**.
- If positive, read deep. Solve and plan still at 0–2% there means depth itself is the barrier, which needs depth-3 training data. In-profession triples would contaminate the harder exam, so that is an owner decision.
- Plan items are reported the same way as a secondary result, with no decision attached.
