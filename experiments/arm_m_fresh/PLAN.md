# Arm M with fresh names on every exposure (`cpu_m1_fresh`): pre-registered plan

Written and committed before any training. Approved by the owner on 2026-12-29: "Yes", in answer to "Should I write
the pre-registered plan for the fresh-names run and train it?". In the same message the owner asked that the loss
composition be registered before training (section "Loss composition"). CPU only, $0, no GPU.

## Why

The bind head (`experiments/arm_m_bind/REPORT.md`) took renamed-validation solve from 47 / 28 to 163 / 123 of 319,
short of the 60% target. Other figures, seed 0 / seed 1:

| | its own training items | new items, pool names |
|---|---|---|
| solve | 385 / 378 of 500 | 163 / 123 of 319 |
| fact operands right, teacher-forced | 100 / 100% | 92.3 / 87.1% |

- **The training items keep their names.** Each training item keeps the one set of random names it was given at
  build time, for the whole run. So the module can still fit an item as a whole, names included.
- **This run** gives every training example new random pool names each time it is drawn. Fitting a named instance
  then stops helping. This is the review's second ranked step (GPT).

## What changes, and nothing else

**`cpu_m1_fresh` is `cpu_m1_bind` exactly, plus `"fresh_names": true`.** That means:
- the same data, all names random;
- the same bind head, budgets and seeds;
- the same sampling of every step, and the same optimizer.

**The renaming** (`train/run.py`, `step_fn`; `train/common.py`, `freshly_named`):
- After a step's examples are drawn, each one has every name replaced by training-pool names. They come from a random
  stream of their own (`{seed}/M/{step}/names`), so which examples are drawn does not change.
- Only the names change. Every step checks that the lengths, the supervised tokens and the bind head's query
  positions are the same as before renaming; otherwise it stops with an error. Tested on `tiny_fresh` against
  `tiny_bind`: identical steps, tokens, padded and supervised tokens.
- **Module training only.** The core is trained as before, and checked by state hash to be `cpu_m1_rn`'s (and
  `cpu_m1_bind`'s).
- **Not changed:** validation, the exams, the vocabulary and the names drawn from (the 400-name training pool).

**Expected, not a criterion:** the professions' own names still never appear in training. So the gap between them
and the pool names (`val` against `val_poolnames`) should not close.

## Loss composition (registered before training)

1. **Chosen settings, as in `cpu_m1_bind`:**
   - Total loss = LM loss + bind loss, weight 1.0.
   - The bind loss's gradients flow into the module's shared block and norm (no detach); the frozen core gets none.
   - Rationale: this run changes one thing against `cpu_m1_bind`, the names. So it keeps that run's loss as it was.
     A weight or detach change would be a second variable.
2. **Logged apart** (`train/run.py`, `train_loop` and `run_arm`), in the result's `loss_log`:
   - At every checkpoint (every 200 steps, about 71 per seed) and at the end.
   - **Training:** the mean LM loss and the mean bind loss over the steps since the last entry.
   - **Validation:** the LM loss, the bind loss and their total, on `val` (the professions' names) and on
     `val_poolnames` (pool names, built exactly as `diagnose.py` builds it, tested).
   - The logging changes nothing in training: it uses no random state and runs without gradients.
   - Checked: a `tiny_bind` run ends with the same weights by state hash at `5b9d575`, before the logging, and with
     it.
3. **Reading of a miss, fixed now.**
   - **Converged.** The bind loss has converged if both hold:
     - its mean training value over the last quarter of the log is at most 0.01 per operand;
     - its final `val_poolnames` value is within 10% of its mean over the last quarter of the log.
   - **Degraded.** The LM loss is degraded if its final `val_poolnames` value is more than 10% above `cpu_m1_rn`'s on
     the same seed: 0.338 / 0.599 (`experiments/arm_m_bind/results/losses/`).
     - Held-out, because training items are not comparable here: this run never trained on their stored names.
     - The training-item and `val` values are reported alongside, against `cpu_m1_rn` and `cpu_m1_bind`.
   - **F1 or F2 missed, bind loss converged, LM not degraded:** fresh names do not help beyond the bind head. That is
     a limit of the mechanism and the data, not interference.
   - **F1 or F2 missed, bind loss not converged or LM degraded:** auxiliary-loss interference, or under-training on
     harder data. The next test is a sweep of the bind weight, or a detached head.

## Criteria, fixed now

Baseline: `cpu_m1_bind`, seed 0 / seed 1 (`experiments/arm_m_bind/results/diagnosis/`).

| | criterion | seed 0 | seed 1 |
|---|---|---|---|
| **F1** (primary) | `val_poolnames` training-shaped solve ≥ `cpu_m1_bind` + 10 points (163 / 123 of 319) | ≥ 195 | ≥ 155 |
| **F2** | `dev_renamed` training-shaped solve ≥ `cpu_m1_bind` + 10 points (68 / 56 of 326) | ≥ 101 | ≥ 89 |
| **full success** | arm_m_rn's W1: `val_poolnames` training-shaped solve ≥ 60% | ≥ 192 | ≥ 192 |

- Each criterion must hold on **both** seeds.
- **Also reported:**
  - the recorded scores and the validity gate;
  - the swap and flip probes;
  - teacher-forced accuracy by role (fact operands against B2's bars);
  - the fit on its own training items (`fit.py`);
  - final loss parts (`losses.py`) and the `loss_log` curves.
- **Predictions, not criteria:**
  - Flip probe: the printed operator is still followed 0 times.
  - New formula shapes are still solved 0 times.
  - Training counts are identical to `cpu_m1_bind`, seed by seed.

## Reading, fixed now

| outcome (both seeds) | reading | next |
|---|---|---|
| F1 and F2 | fresh names make binding hold on unseen names | per-item operator variation (`experiments/arm_m_rn/PROBES.md`) |
| a miss | by the loss reading above | as stated there |
| the seeds disagree | inconclusive | reported as is; no third seed without the owner's approval |

## Measures, cost and guards

- **Measures, as for `cpu_m1_bind`:**
  - `diagnose.py` (`val val_poolnames train_random dev_seen dev_renamed dev_unseen dev_transfer`);
  - `probes.py`, `fit.py` and `losses.py`.
- **Per seed:** core about 0.25 h, module about 2.2 h (renaming and logging included), scoring about 1.5 h, measures
  about 1 h. Both seeds run in parallel, one thread each. CPU only, $0.
- **Clean tree.** Run on a clean tree at the commit that adds this plan.
- **Results** go in `experiments/arm_m_fresh/REPORT.md` with `results/`. The draft PR is stacked on #10, for the owner
  to merge after the merge gate.
