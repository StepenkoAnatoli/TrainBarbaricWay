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

## What this is not

Not the sealed final exams (`final_commitment` is null; `train.exam` stops after
the gate). Not a GPU run. Not an architecture comparison — it is arm M against
itself at a larger size, with one capacity control. No result is claimed here;
this file is the plan. Measured results will go in `REPORT.md` with their ledger
paths.
