# EXP arm-M capacity (CPU-M1): more capacity fits the training distribution, but held-out reasoning stays at or below chance

Pre-registered plan: `PLAN.md`. Config: `../exp001/config.json`, scale `cpu_m1`.
Evidence (committed, because `runs/` is gitignored): `results/cpu_m1-seed{0,1}-M.result.json`
and `results/cpu_m1.ledger.jsonl`, copied verbatim from `runs/cpu_m1/`.

Two runs (arm M, seeds 0 and 1), CPU only, **$0** (`billed_usd` = `{free_credit: 0.0, cash: 0.0}`
in both result files). Pinned to `main` at commit `8402068`, clean tree. Each run: core 10M
tokens then module 30M tokens (`budget tokens`), ~1h46m of module+core compute per seed, scored on
eight 1,000-item development splits. Guessing floors below are **recomputed on the actual dev
splits** by `train/evaluate.py` (`floors.guessing_floor`), not assumed.

## The model

| | core params | arm-M trainable | total | notes |
|---|---:|---:|---:|---|
| `cpu_m1` (this run) | 569,758 | 1,000,125 | **1,569,883** | dim 128, 3 core layers, module ~1.0M |
| `smoke` (EXP-001 baseline) | 153,374 | 240,013 | 393,387 | dim 64, 2 core layers |

Same fixed vocabulary (V=542), same task generator, `final_commitment: null`.
`decoy_lines` unset → **0** on both: training prompts are narrow (1–2 rule lines, no decoys).
This is the known EXP-002a prompt-width condition; its consequences are in "Width" below.

## Results (grounded %, both seeds; floor = recomputed guessing floor on the 1,000-item split)

| phase | floor | seed 0 | seed 1 | pre-registered target | verdict |
|---|---:|---:|---:|---|---|
| val | 16.1 | 66.5 | 67.9 | ≥ 60 | **pass** (both) |
| dev_seen | 16.8 | 70.1 | 70.7 | ≥ floor + 10 | **pass** (+53) |
| dev_renamed | 18.5 | 12.9 | 12.8 | ≥ floor + 10 | **miss — below floor** |
| dev_unseen | 14.3 | 6.9 | 8.0 | ≥ floor + 5 | **miss — below floor** |
| dev_transfer | 16.4 | 9.1 | 9.1 | ≥ floor + 5 | **miss — below floor** |
| dev_harder | 3.5 | 3.0 | 6.3 | — | ~floor (3-rule depth) |
| dev_combo | 5.9 | 14.3 | 13.7 | — | above floor |
| dev_cross | 5.5 | 14.7 | 13.2 | — | above floor |

The untrained-arm baseline (`start`) is 0.0 on every split for both seeds, so every point above is
learned. Validation loss is very low (0.067 / 0.041), i.e. the model fits training answers tightly.
On the held-out **solve** (calculation) items the grounded score is near zero — renamed 4.3 / 3.4,
unseen 2.6 / 4.2, transfer 3.2 / 3.2 (of ~310–326 solve items each). What little renamed/unseen/
transfer score exists comes from plan and unanswerable items, not from applying a held-out rule.

## What this says

1. **Capacity sharply improved in-distribution performance.** At smoke scale (~240K params) arm M
   sat at or near its floor even on validation and the seen exam (EXP-001 `SMOKE.md` §4.2: val 15–20
   vs floor 18; seen 25–30 vs floor 31 — "the names can be written, the reasoning is missing"). At
   1.57M params val and seen are 66–71%, i.e. **+50 and +53 over their floors** on both seeds. More
   capacity (and more data) did buy a large, reproducible gain — but only where the test distribution
   matches training.

2. **It did not buy held-out generalization.** Renamed, unseen and transfer are **below their
   guessing floors on both seeds**, and held-out solve is ≈ chance. This is the same qualitative
   outcome as smoke, now with 6.5× the parameters. On this task, at this scale, the generalization
   failure is **not** a capacity bottleneck.

## Width (the EXP-002a confound, and why it does not rescue the headline)

Training prompts here are narrow (`decoy_lines: 0`). EXP-002a showed prompt width matters: a single
extra unused rule line collapsed paired one-rule solve (137/151 → 6/151, smoke C), and decoys lifted
three-line solve in all six seed pairs. So a miss on a **wider** held-out split could in principle be
a width effect rather than a capacity/method effect.

That caveat applies to **unseen** and **transfer** (which introduce new rules and can be wider), so
for those the honest reading of the miss is "width **or** capacity/method."

It does **not** apply to **dev_renamed**: renamed is the training professions' own rules and
structures with only the names replaced — **same prompt width as training**. The ~1.57M model still
scores below the renamed floor on both seeds (12.8–12.9 vs 18.5), and the copy head does write the
new names (EXP-001 `SMOKE.md` §4.1). So the core generalization miss — new names, same width — is
**not** explained by prompt width. That is the clean part of this result: at 1.57M params, arm M
cannot do same-width new-name reasoning above chance.

## Verdict under the pre-registered rule

- Validity gates pass: val 66.5 / 67.9 (≥ 60), gate recorded `passed: true` in both result files.
- Generalization targets **miss** on both seeds: renamed, unseen and transfer are all below floor.
- Primary conclusion (clean, width-independent): **capacity is not the limiting factor for
  same-width new-name generalization (renamed).** For unseen/transfer the miss is confounded by
  width and cannot, on this run alone, separate capacity from width.

## Stopping rule → what is not yet done (needs the owner's go-ahead)

PLAN.md's rule: if `cpu_m1` misses, spend one recalibration. Two candidates, both already costed at
~$0 CPU:

- **Capacity control `cpu_m1_ctl`** (smoke architecture, same 30K data / 10M+30M tokens): confirms
  the gain over smoke is capacity, not the larger data budget. Already in the config; not yet run.
- **Width-controlled re-run** (`decoy_lines: 2` on `cpu_m1`): the only way to turn the unseen/transfer
  miss from "width or capacity" into a clean answer. Changes what is measured and carries EXP-002a's
  in-distribution cost, so it is a plan amendment, not a free fix.

Not started; no further runs launched. `final_commitment` stays `null`; this is a development
experiment, not the gate. *(Since then the owner chose both. Results are in the next section.)*

## Recalibration: capacity control (`cpu_m1_ctl`) and width control (`cpu_m1_wide`)

Plan: `PLAN.md` amendments 1 and 2. All four runs: arm M, seeds 0 and 1, CPU only, **$0**
(`billed_usd` = `{free_credit: 0.0, cash: 0.0}` in all four result files and ledgers), clean tree.
`cpu_m1_ctl` ran at `01194b1` and `cpu_m1_wide` at `7863ccd`; `cpu_m1_ctl`'s config is identical
at both commits. Evidence: `results/cpu_m1_ctl-seed{0,1}-M.result.json`, `results/cpu_m1_ctl.ledger.jsonl`,
`results/cpu_m1_wide-seed{0,1}-M.result.json`, `results/cpu_m1_wide.ledger.jsonl`, copied verbatim
from `runs/`. The dev splits and floors are the same for all three scales: decoys touch only
training prompts.

### Training actually done, per run (from each `result.json`)

Examples = steps × batch 32. The `measure_budget.py` replay confirms every batch is full.

| run | core steps | core examples | core tokens | core s | module steps | module examples | module supervised | module tokens | module s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu_m1 s0 | 4,938 | 158,016 | 10,000,554 | 1,020 | 14,118 | 451,776 | 8,344,670 | 30,002,210 | 6,343 |
| cpu_m1 s1 | 4,945 | 158,240 | 10,001,073 | 1,005 | 14,107 | 451,424 | 8,348,078 | 30,000,530 | 6,455 |
| cpu_m1_ctl s0 | 4,938 | 158,016 | 10,000,554 | 310 | 14,118 | 451,776 | 8,344,670 | 30,002,210 | 1,777 |
| cpu_m1_ctl s1 | 4,945 | 158,240 | 10,001,073 | 307 | 14,107 | 451,424 | 8,348,078 | 30,000,530 | 1,777 |
| cpu_m1_wide s0 | 4,938 | 158,016 | 11,736,309 | 777 | 14,118 | 451,776 | 8,344,670 | 34,957,355 | 5,991 |
| cpu_m1_wide s1 | 4,945 | 158,240 | 11,734,428 | 896 | 14,107 | 451,424 | 8,348,078 | 34,957,961 | 5,917 |

Steps, examples and module supervised answer tokens are identical across the three scales, seed
by seed, as amendment 2 predicted. The comparison is equal-examples. Wall seconds are training
time only (scoring excluded) and come from a shared 2-core box with different amounts of
parallel work, so they are not a speed comparison. The `cpu_m1` cores, for example, ran beside
another seed.

### Scores (grounded %, seed 0 / seed 1)

| phase | floor | target | cpu_m1 | cpu_m1_ctl (240K module) | cpu_m1_wide (decoys 2) |
|---|---:|---:|---|---|---|
| val | 16.1 | ≥ 60 | 66.5 / 67.9 | **48.7 / 52.7** (gate fails) | 67.8 / 68.1 |
| dev_seen | 16.8 | ≥ 26.8 | 70.1 / 70.7 | 51.9 / 56.4 | 70.0 / 71.0 |
| dev_renamed | 18.5 | ≥ 28.5 | 12.9 / 12.8 | 12.1 / 15.4 | 13.3 / 17.2 |
| dev_unseen | 14.3 | ≥ 19.3 | 6.9 / 8.0 | 7.0 / 9.6 | 10.3 / 10.2 |
| dev_transfer | 16.4 | ≥ 21.4 | 9.1 / 9.1 | 8.5 / 11.4 | 12.4 / 10.0 |
| dev_harder | 3.5 | — | 3.0 / 6.3 | 0.3 / 0.5 | 8.8 / 11.6 |
| dev_combo | 5.9 | — | 14.3 / 13.7 | 5.6 / 12.9 | 14.9 / 24.5 |
| dev_cross | 5.5 | — | 14.7 / 13.2 | 8.5 / 14.5 | 19.5 / 23.3 |
| val_loss | | | 0.067 / 0.041 | 0.171 / 0.133 | 0.057 / 0.051 |

Held-out **solve** items only (grounded %, about 310–326 items per split, seed 0 / seed 1):

| | renamed | unseen | transfer |
|---|---|---|---|
| cpu_m1 | 4.3 / 3.4 | 2.6 / 4.2 | 3.2 / 3.2 |
| cpu_m1_ctl | 1.5 / 2.8 | 2.2 / 2.2 | 1.3 / 1.0 |
| cpu_m1_wide | 2.8 / 7.1 | 4.8 / 3.5 | 1.9 / 3.2 |

Paired **check** items score 0.0 grounded on renamed, unseen and transfer in every run. The one
exception is 0.8 on `cpu_m1_ctl` seed 0, renamed. The untrained `start` score is 0.0 on every
split in every run.

### Capacity-control answer (`cpu_m1_ctl` vs `cpu_m1`: same data and examples, 4× smaller)

- **In-distribution, capacity matters.** At the smaller size val drops by 15–18 points and
  seen by 14–18. `cpu_m1_ctl` fails the validity gate (48.7 / 52.7 < 60), while `cpu_m1` passes.
  `cpu_m1_ctl` is still far above smoke's near-floor scores, so `cpu_m1`'s gain over smoke is
  part larger data and budget, part capacity. Both are needed to clear the gate.
- **Held-out, capacity does nothing measurable.** Renamed, unseen and transfer are the same
  within about 3 points, all below floor on both scales. Solve rates are 1–4% on both.
  Quadrupling the model did not move held-out reasoning.

### Width-control answer (`cpu_m1_wide` vs `cpu_m1`: same examples, decoys 2)

- **No in-distribution cost** at this capacity: val and seen are unchanged or slightly up. At
  smoke scale, EXP-002a's decoys had cost in-distribution fit.
- **Small, same-sign lifts:**
  - unseen +3.4 / +2.2;
  - transfer +3.3 / +0.9;
  - renamed +0.4 / +4.4;
  - harder +5.8 / +5.3, combo +0.6 / +10.8, cross +4.8 / +10.1.

  At n = 1,000 one split's binomial SE is about 1 point, so the unseen lift on both seeds is
  probably real but small. With two seeds this is not established (inferred).
- **The lift is mostly not reasoning.** Held-out solve rates stay at 2–7%, the same band as
  `cpu_m1`. On unseen and transfer most of the gain comes from **plan** items: wide 32.9 / 33.3
  and 43.0 / 33.3, against cpu_m1 19.2 / 21.4 and 25.7 / 29.1. Check items stay at 0.
- **Still a miss.** Renamed, unseen and transfer stay below their guessing floors on both seeds,
  far from the targets (28.5 / 19.3 / 21.4). Prompt width explains part of the unseen and
  transfer gap to `cpu_m1`, a few points, and not the miss itself.

### Verdict and stopping rule

Both recalibration runs **miss** the pre-registered generalization targets on both seeds.

| question | answer |
|---|---|
| Is capacity limiting? | In-distribution, yes: below ~1.6M params arm M fails the gate. Held-out, no measurable effect from 0.39M to 1.57M. |
| Is prompt width limiting? | Not for the miss. Decoys lift held-out scores by a few points, mostly through plan items, and cost nothing in-distribution. Held-out solve stays at 2–7%. |
| Is the training signal the limit? | Consistent with it, not tested here. val_loss falls to 0.04–0.07 while held-out solve stays near zero, which matches PLAN's "loss improves but reasoning does not" row. |

PLAN's stopping rules for this case:
- A recalibration that misses means "stop; investigate task design rather than add budget".
- "Loss improves but reasoning does not" means "do not raise the budget automatically".

So no larger CPU-M2 or GPU run is proposed. The next step is a task-design or training-signal
investigation, which is the owner's call. The 1.57M model fits its training distribution
(val 66–68, seen 70–71). It does not apply held-out rules (solve 2–7%) or paired checks (0%).

## Limits

- Two seeds, one capacity point, CPU scale. No claim beyond "at 1.57M params on this task."
- Floors are recomputed per split; smoke (n=100) and cpu_m1 (n=1,000) floors are on different splits,
  so the smoke-vs-cpu_m1 comparison is qualitative (near-floor → well-above-floor on val/seen), not a
  subtraction.
- `dev_harder` (three-rule chains) is ~floor, consistent with EXP-002a's depth barrier; untouched here.
