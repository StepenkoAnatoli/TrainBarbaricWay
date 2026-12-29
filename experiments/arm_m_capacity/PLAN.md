# Arm-M capacity pilot (CPU-M1)

Pre-registered before the runs. A **development experiment**, not the formal
validity gate in `experiments/exp001/SPEC.md`.

## Question

The EXP-001 redesign gave every module a copy head, so a from-scratch model can
now write names it never trained to write. That fixed the *naming* failure but
not the *reasoning* failure: at the smoke scale (core 153,374 + module 240,013
params) arm M still stays at or below its guessing floor on held-out rules.

**Is that a capacity/training-budget limit, or a limit of the method itself?**
This pilot gives arm M more parameters and more data and asks whether it begins
to apply rules rather than copy names and guess.

Origin: an external review proposed scaling arm M to ~1.6M params on CPU before
any GPU run. Numbers below were re-derived against the current `main`
(`model/net.py` with built-in copy heads), not taken from that review.

## Configurations (in `experiments/exp001/config.json`)

| | smoke (baseline) | **cpu_m1** (pilot) | cpu_m1_ctl (capacity control) |
|---|---|---|---|
| dim / heads | 64 / 4 | 128 / 4 | 64 / 4 |
| core_layers / core_hidden | 2 / 128 | 3 / 256 | 2 / 128 |
| module_params (target) | 240K | 1.0M | 240K |
| core params (measured) | 153,374 | 569,758 | 153,374 |
| arm M trainable (measured) | 240,013 | 1,000,125 | 240,013 |
| **core + arm M** | 393,387 | **1,569,883** | 393,387 |
| n_train / n_val / n_exam | 6K / 100 / 100 | 30K / 1000 / 1000 | 30K / 1000 / 1000 |
| core_tokens / arm_tokens | 1.5M / 3M | 10M / 30M | 10M / 30M |
| batch / lr / warmup | 32 / 0.003 / 30 | 32 / 0.001 / 200 | 32 / 0.001 / 200 |
| final_commitment | null | null | null |

`cpu_m1_ctl` is the **capacity control**: the smoke architecture trained on the
*same* larger data and token budget as `cpu_m1` (identical `data_seed`,
`n_train`, `n_val`, `n_exam`, so the development data and guessing floors are
identical). A gain in `cpu_m1` that `cpu_m1_ctl` does not show is attributable to
capacity; a gain both show is attributable to more training.

Guessing floors are recomputed on the 1000-item development splits by
`train/evaluate.py` (`floors.guessing_floor(data.splits[e])`) — the smoke floors
are not assumed to carry over.

## Runs

Arm M only (the capacity question is about arm M). Seeds 0 and 1 (exploration).

```
python -m train.run --scale cpu_m1     --arm M --seed 0 --budget tokens
python -m train.run --scale cpu_m1     --arm M --seed 1 --budget tokens
python -m train.run --scale cpu_m1_ctl --arm M --seed 0 --budget tokens
python -m train.run --scale cpu_m1_ctl --arm M --seed 1 --budget tokens
```

CPU only, one thread per run, two runs in parallel on two cores. Each run
checkpoints every 200 steps and resumes from its last checkpoint. **$0 external
spend** (no GPU, no paid API, no network). Wall-time is unknown until measured;
an external estimate put a two-seed pilot at a few hours, but that is a planning
guess, not a measurement.

## Success criteria (development targets, not the gate)

Floors are the recomputed 1000-item dev floors.

| Metric (dev split) | Target |
|---|---|
| validation | ≥ 60 (the gate score) |
| dev_seen | floor + 10 |
| dev_renamed | floor + 10 |
| dev_unseen (reordered) | floor + 5 |
| dev_transfer | floor + 5 |

Grounded calculation must contribute: plans and declines alone do not count as
reasoning. Paired check accuracy is reported separately against its chance
baseline.

## Stopping rules

| Condition | Decision |
|---|---|
| cpu_m1 reaches the dev targets | confirm with seeds 2, 3, 4 |
| cpu_m1 misses | one recalibration to a larger CPU-M2 scale |
| CPU-M2 misses | stop; investigate task design rather than add budget |
| loss improves but reasoning does not | do not raise the budget automatically |
| memory / disk / time cap exceeded | stop safely |
| checker disagreement or leakage found | invalidate the affected results |

## Amendment (2026-12-28): capacity control + width-controlled run

`cpu_m1` was run (seeds 0, 1) and **missed** the generalization targets:
`dev_renamed`, `dev_unseen` and `dev_transfer` are all below their recomputed
floors on both seeds, while validation and `dev_seen` pass (see `REPORT.md`).
Per the stopping rule, one recalibration follows. The owner chose to run **both**
of these $0 CPU runs instead of a single larger CPU-M2:

1. **`cpu_m1_ctl`** (already specified above) — the capacity control, to confirm
   `cpu_m1`'s in-distribution gain over smoke is capacity, not the larger budget.
2. **`cpu_m1_wide`** (new scale) — `cpu_m1`'s architecture with `decoy_lines: 2`,
   the EXP-002a prompt-width fix, and otherwise identical data and token budget
   (differs from `cpu_m1` only by `decoy_lines`). EXP-002a showed prompt width
   affects held-out solve, so `cpu_m1`'s `dev_unseen` / `dev_transfer` miss is
   confounded by its narrow training prompts (`decoy_lines: 0`). `cpu_m1_wide`
   separates width from capacity there. `dev_renamed` is same-width as training,
   so its miss is already width-independent and this run is not expected to change
   that reading.

Added runs (arm M, seeds 0 and 1):

```
python -m train.run --scale cpu_m1_wide --arm M --seed 0 --budget tokens
python -m train.run --scale cpu_m1_wide --arm M --seed 1 --budget tokens
```

(The `cpu_m1_ctl` commands are already listed under "Runs".) Same success
criteria and floors as above; floors are recomputed per split. Results append to
`REPORT.md`. Still `final_commitment: null`; still not the gate.

## Amendment 2 (2026-12-28): equal-examples budget for `cpu_m1_wide`

**Problem.** `train/run.py` counts the token budget as `sum(len(ids))`, prompt
plus answer. `decoy_lines` lengthens only the prompt, so at the same 10M / 30M
token budgets `cpu_m1_wide` would see about 15% fewer examples, optimizer steps
and supervised answer tokens than `cpu_m1` and `cpu_m1_ctl`. A wide miss would
then not separate prompt width from less training. The first `cpu_m1_wide` seed-0
attempt used those unscaled budgets. It was stopped during module training
(about step 3,200 of 14,118), never scored, and is set aside under
`runs/_superseded/`. No `cpu_m1_wide` result exists from it.

**Measurement** (`experiments/arm_m_capacity/measure_budget.py`, no training).
The script rebuilds both scales' training pools exactly as `train/run.py` does,
checks that they hold the same items in the same order with the same answers,
then replays the per-step sampling (`random.Random(f"{seed}/core/{step}")` and
`f"{seed}/M/{step}"`). The replay reproduces the finished `cpu_m1` runs exactly:
core 4,938 / 4,945 steps and 10,000,554 / 10,001,073 tokens; module
14,118 / 14,107 steps, 30,002,210 / 30,000,530 tokens and
8,344,670 / 8,348,078 supervised tokens, for seeds 0 / 1.

| | `cpu_m1` | `cpu_m1_wide` | ratio |
|---|---|---|---|
| Pools aligned (same items, order, answers; 0 skipped as too long; V = 542) | | | yes |
| Mean decoy lines per training item | 0 | 1.0065 | |
| Core pool mean example length (tokens) | 63.318 | 74.287 | 1.17325 |
| Module pool mean example length (tokens) | 66.400 | 77.370 | 1.16520 |
| Core, over the exact sampled steps (seed 0 / 1) | | | 1.17357 / 1.17332 |
| Module, over the exact sampled steps (seed 0 / 1) | | | 1.16516 / 1.16524 |

**Budgets.** Each base budget is raised by the measured ratio. The value sits
inside the replay-verified range where both seeds stop at exactly the same step
as `cpu_m1`:

- `core_tokens`: 10,000,000 → **11,734,100**. Range for both seeds:
  11,733,808–11,734,428. Effective ratio 1.17341.
- `arm_tokens`: 30,000,000 → **34,956,400**. Range for both seeds:
  34,955,502–34,957,355. Effective ratio 1.16521.

With these budgets the wide run's core trains on the same 4,938 / 4,945 batches
of the same examples. Its module trains on the same 14,118 / 14,107 batches
(451,776 / 451,424 examples) with the same 8,344,670 / 8,348,078 supervised
answer tokens. `cpu_m1_ctl` has the same data and budget as `cpu_m1`, so the
same counts hold for it. The core's own supervised count is necessarily larger
for wide, because the core learns every prompt token, decoys included. That
difference is the width treatment itself, not extra training.

The learning-rate cosine follows `tokens / budget`, so its per-step position
differs from `cpu_m1` by at most the per-batch length jitter. Its start (step 0),
its end (step N) and its warm-up (by step) are identical.

**Comparison.** `cpu_m1_wide` against `cpu_m1` / `cpu_m1_ctl` is an
**equal-examples** comparison (same examples, steps and supervised answer
tokens), **not equal-tokens**. Equal tokens would give the wide run about 15%
less training, so a miss could not be attributed to width. `cpu_m1_wide` now
differs from `cpu_m1` only in `decoy_lines: 2`, `core_tokens` and `arm_tokens`.
`arm_ops` is left as it is; it is unused under `--budget tokens`. Seeds stay
0 and 1. The run commands, floors and win/miss criteria are unchanged.

**Reported per run:** examples (steps × batch; the replay confirms every batch
is full), optimizer steps, supervised tokens, total tokens and wall time, for
the core and the module, from each `result.json`.

## What this is not

Not the sealed final exams (`final_commitment` is null; `train.exam` stops after
the gate). Not a GPU run. Not an architecture comparison — it is arm M against
itself at a larger size, with one capacity control. No result is claimed here;
this file is the plan. Measured results will go in `REPORT.md` with their ledger
paths.
