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
experiment, not the gate.

## Limits

- Two seeds, one capacity point, CPU scale. No claim beyond "at 1.57M params on this task."
- Floors are recomputed per split; smoke (n=100) and cpu_m1 (n=1,000) floors are on different splits,
  so the smoke-vs-cpu_m1 comparison is qualitative (near-floor → well-above-floor on val/seen), not a
  subtraction.
- `dev_harder` (three-rule chains) is ~floor, consistent with EXP-002a's depth barrier; untouched here.
