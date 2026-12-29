# Arm M with all training names random (`cpu_m1_rn`): results

Pre-registered in `PLAN.md` (committed in `e7f6396` before any run) and approved by the owner. Two seeds were run on CPU.
They cost $0, ran on a clean tree at `e7f6396`, and used no GPU.

**Verdict, as the plan reads it: "not W1, `train_random` fit < 80%".**

- Neither target is met. With this architecture, training objective and budget, and without the name shortcut, the
  model does not fit the task.
- Removing the shortcut cost the model its in-distribution scores, and it gained very little on held-out names.
- The plan's next step for this outcome is help with binding (a pointer over the facts) or a curriculum. That is the
  owner's call, and nothing has been started.
- The zero-training probes run since (`PROBES.md`) refine it:
  - Writing the right numbers in for the model lifts `val_poolnames` solve from 15% / 9% to 65% / 56%.
  - The model never writes a printed operator that differs from the trained formula.

> **Corrected 2026-12-29, after an outside review (GPT).**
>
> - `diagnose.py` counted a negative intermediate value as a new formula shape. It is fixed in `c102d32`, and the
>   diagnosis below is recomputed.
> - With the fix, all 319 `val_poolnames` solve items are training-shaped, not 304. W1 on them is 47/319 = 14.7% and
>   28/319 = 8.8%; `cpu_m1` gets 6.3% / 6.9%. The verdict does not change.
> - `PLAN.md` is left as pre-registered.
> - Wording that claimed more than the evidence shows is narrowed below.

## The run was what the plan said

Seed by seed, the training counts are identical to `cpu_m1`, as predicted:

| | seed 0 | seed 1 |
|---|---|---|
| core steps / tokens | 4938 / 10,000,554 | 4945 / 10,001,073 |
| module steps | 14,118 | 14,107 |
| module tokens | 30,002,210 | 30,000,530 |
| supervised answer tokens | 8,344,670 | 8,348,078 |
| padded tokens | 48,941,760 | 48,914,080 |
| skipped (too long) | 0 | 0 |
| wall time, core + module (seconds, training only) | 757 + 4852 | 756 + 4829 |

- Every non-training data hash equals `cpu_m1`'s; only the `train` hash differs (`1088cd0f…` against `a7c16424…`).
- Each module run resumed once from its checkpoint after a time limit stopped the job (`resumes: 1`).
- Both seeds ran at the same time, one thread each, on a 4-core box. Wall times are therefore not a speed comparison.

## Pre-registered criteria

| criterion | target | `cpu_m1_rn` seed 0 / 1 | `cpu_m1` seed 0 / 1 | met |
|---|---|---|---|---|
| W1: training-shaped solve on `val_poolnames` | ≥ 60% | 47/319 = **14.7%** / 28/319 = **8.8%** (corrected; first reported as 47/304, 28/304) | 6.3% / 6.9% | no |
| W2: `dev_renamed` grounded | ≥ 28.5 | **15.7 / 17.4** | 12.9 / 12.8 | no |
| `train_random` fit (500 solve items) | 80% (decides the row) | **65.0% / 77.8%** | 58.2% / 66.6% | below 80 on both |
| secondary: `dev_unseen` | ≥ 19.3 | 7.7 / 11.0 | 6.9 / 8.0 | no |
| secondary: `dev_transfer` | ≥ 21.4 | 8.3 / 14.0 | 9.1 / 9.1 | no |

Both seeds agree on every row, so the reading is not "mixed".

## Recorded scores (grounded %, seed 0 / seed 1)

| phase | floor | `cpu_m1_rn` | `cpu_m1` |
|---|---:|---|---|
| val | 16.1 | 19.7 / 14.5 (gate ≥ 60 fails) | 66.5 / 67.9 |
| dev_seen | 16.8 | 20.0 / 14.1 | 70.1 / 70.7 |
| dev_renamed | 18.5 | 15.7 / 17.4 | 12.9 / 12.8 |
| dev_unseen | 14.3 | 7.7 / 11.0 | 6.9 / 8.0 |
| dev_transfer | 16.4 | 8.3 / 14.0 | 9.1 / 9.1 |
| dev_harder | 3.5 | 0.0 / 0.1 | 3.0 / 6.3 |
| dev_combo | 5.9 | 1.2 / 2.4 | 14.3 / 13.7 |
| dev_cross | 5.5 | 7.2 / 6.0 | 14.7 / 13.2 |
| val loss | | 0.637 / 1.103 | 0.067 / 0.041 |

## What the diagnosis shows

Run with `experiments/arm_m_capacity/diagnose.py` (fixed classifier, `c102d32`), from the same checkpoints. Every
recorded split it rescored reproduced exactly. Solve items are counted one at a time, as in `DIAGNOSIS.md`.

| solve items, training-shaped formulas | `cpu_m1_rn` s0 / s1 |
|---|---|
| its own training items, random names (500) | 325 / 389 correct (65.0 / 77.8%) |
| `val_poolnames`: new instances, trained names (319) | 47 / 28 (14.7 / 8.8%) |
| val with the professions' names, never seen in training (319) | 35 / 26 (11.0 / 8.2%) |
| `dev_renamed`, held-out names (326) | 19 / 18 |
| any never-trained formula shape (163 `dev_unseen` + 166 `dev_transfer` per seed) | 0 / 0 |

- **The shortcut was removed.** Fixed-name val solve drops from 71–73% to 8–11%. `cpu_m1`'s fixed-name scores relied on
  the familiar names. `PROBES.md` shows that what the familiar names give it is binding values to names; it does not
  read the printed operator either way.
- **Untrained name embeddings were not the main cost.** That was the plan's known risk, but val with never-seen names
  (8–11%) is close to val with trained pool names (9–15%).
- **Training items are fitted far better than new instances.** It solves 65–78% of the training items it saw, but only
  9–15% of new instances with the same formula shapes and trained names. That is consistent with memorizing instances,
  but it does not prove it.
- **The commonest first error is a wrong number.** Of the 319 `val_poolnames` solve items, the first error is a wrong
  number in 166 / 168 (seed 0 / seed 1).
  - In 140 / 161 of those, the wrong number equals another printed fact's value. In 1 / 2 it equals one of the item's
    step values.
  - A match of values is consistent with retrieving the wrong fact; it does not prove it. `PROBES.md` tests it
    directly.
  - Wrong-shape and wrong-step-count errors come next (26 / 27 and 38 / 36). Counts are in
    `results/diagnosis/*.json`.
- **New formula shapes stay at 0.** That was expected; this run did not address them.

## Reading and next step (owner's decision; nothing started)

The plan's row for this outcome is: *"Without the shortcut this model cannot fit the task in this budget. Next: binding
help (a pointer over facts) or a curriculum; the owner decides."*

The candidates and the zero-training evidence on them are in `PROBES.md`.

## Limits

- Two seeds, one scale, one generator. The `train_random` fit is measured on the first 500 answerable solve items of the
  training pool, not all of it.
- Seed 1's fit (77.8%) is close to the 80% line that decides between two rows. The verdict rests on both seeds being
  under it, as the plan requires.
- The criteria were set before the run, but W1's threshold (60%) is a choice made in `PLAN.md`, anchored to `cpu_m1`.
- Both the core and the module were trained with random names. This run cannot tell whether the core's representations
  or the module is responsible for the failure.
- The guessing floors are a specific blind-strategy baseline, not a statistical chance level.

## Evidence

- `results/cpu_m1_rn-seed{0,1}-M.result.json` and `results/cpu_m1_rn.ledger.jsonl`: the run records.
- `results/diagnosis/cpu_m1_rn-seed{0,1}.json`: the diagnosis counts, sub-kinds and examples (fixed classifier).
- `results/probes/*.json` and `PROBES.md`: the zero-training probes.
- Command:
  `python experiments/arm_m_capacity/diagnose.py --scale cpu_m1_rn --seed N --out runs --splits val val_poolnames train_random dev_seen dev_renamed dev_unseen dev_transfer`
