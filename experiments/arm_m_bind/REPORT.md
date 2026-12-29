# Arm M with a bind head (`cpu_m1_bind`): results

Pre-registered in `PLAN.md` (committed in `7e59ca9` before any training) and approved by the owner. Two seeds were run
on CPU, on a clean tree at `7e59ca9`. They cost $0 and used no GPU.

**Verdict, as the plan reads it: B1 and B2 on both seeds; full success not reached.**

- A trained choice of where each operand's value comes from, with the value then copied whole, recovers a large part
  of the renamed collapse.
  - On validation renamed with pool names, solve rises from 47 / 28 to **163 / 123 of 319** (51 / 39%).
  - The bar for full success was 60%.
- It does not make the model read the printed rule.
  - With one printed operator flipped, the model still writes the printed one 0 times.
  - New formula shapes are still solved 0 times.
- The plan's next step for this outcome: fresh random names on every exposure, then per-item operator variation. It
  is the owner's decision, and nothing has been started.

## The run was what the plan said

- **The core is the same.** Each seed's retrained core has the same weights as `cpu_m1_rn`'s, checked by state hash,
  with 4,938 and 4,945 core steps. So the comparison isolates the module and its head.
- **Training counts are identical to `cpu_m1_rn`, seed by seed,** as predicted:

  | | seed 0 | seed 1 |
  |---|---|---|
  | module steps | 14,118 | 14,107 |
  | tokens | 30,002,210 | 30,000,530 |
  | supervised tokens | 8,344,670 | 8,348,078 |
  | padded tokens | 48,941,760 | 48,914,080 |

- **Equal parameters:** 1,000,124 trainable against 1,000,125.
- **Time and cost.** Module training took 1.8 h per seed and the core 0.25 h, with one resume after the 2 h job limit.
  The cost was $0.
- **Tests.** The full suite at `7e59ca9` passed: 219 tests.
- **A loader bug found after training.** `diagnose.py` and `train/inspect.py` built arm M without its bind head, so
  they could not load the new checkpoints. Both stopped with an error before grading anything. It is fixed in
  `562a0c0`, with a regression test that fails without the fix and passes with it. Training and scoring were not
  affected: `train.run` builds the arm through `new_arm`, which reads the flag.

## Criteria

Measured on validation renamed with pool names (`val_poolnames`, 319 solve items, all training-shaped).

| | criterion | `cpu_m1_rn` s0 / s1 | `cpu_m1_bind` s0 / s1 | met |
|---|---|---|---|---|
| **B1** | solve ≥ `cpu_m1_rn` + 20 points (≥ 111 / ≥ 92) | 47 / 28 | **163 / 123** | yes, both |
| **B2** | fact-operand accuracy, teacher-forced (≥ 84.5 / ≥ 76.9%) | 68.9 / 53.8% | **92.3 / 87.1%** | yes, both |
| full success | solve ≥ 60% (≥ 192) | 14.7 / 8.8% | 51.1 / 38.6% | no |

- **Solve** is from `diagnose.py`, which decodes as scoring does, bind head included. Every recorded split score it
  rescored reproduced. The probes' strict grader gives the same 163 / 123.
- **B2** comes from `probes.py`.
  - For the bind arm, an operand is right if the number its head would copy, given the right prefix, is the right
    number.
  - For `cpu_m1_rn`, all of the number's tokens must be right.

## Everything else measured

Solve items correct (seed 0 / seed 1). Every row is training formula shapes only, except where marked.

| items | `cpu_m1_rn` | `cpu_m1_bind` |
|---|---|---|
| its own training items, random names (500) | 325 / 389 | 385 / 378 |
| `val_poolnames` (319) | 47 / 28 | **163 / 123** |
| val with the professions' names (319) | 35 / 26 | 109 / 47 |
| `dev_seen` (329) | 45 / 29 | 117 / 54 |
| `dev_renamed`, held-out names (326) | 19 / 18 | 68 / 56 |
| `dev_unseen`, training-shaped (150) | 14 / 11 | 36 / 29 |
| `dev_transfer`, training-shaped (144) | 4 / 6 | 23 / 14 |
| never-trained shapes (163 `dev_unseen` + 166 `dev_transfer`) | 0 / 0 | **0 / 0** |

Recorded scores (`cpu_m1_rn` → `cpu_m1_bind`). These mix solve, check and plan items, and pair the check items, so
they move less than the solve counts:

| | val | dev_seen | dev_renamed | dev_unseen | dev_transfer |
|---|---|---|---|---|---|
| seed 0 | 19.7 → 28.4 | 20.0 → 29.9 | 15.7 → 20.5 | 7.7 → 11.0 | 8.3 → 10.0 |
| seed 1 | 14.5 → 16.9 | 14.1 → 17.9 | 17.4 → 21.1 | 11.0 → 14.0 | 14.0 → 15.7 |

- **The other recorded targets are not met.** The validity gate (val ≥ 60) fails. arm_m_rn's other targets are not
  met either: `dev_renamed` ≥ 28.5, `dev_unseen` ≥ 19.3, `dev_transfer` ≥ 21.4.

### What changed

- **Values follow the name now.** In the swap probe (two inputs' values exchanged, 319 items), the model's operands
  were counted by what they followed:

  | operand followed (seed 0 / seed 1) | `cpu_m1_rn` | `cpu_m1_bind` |
  |---|---|---|
  | the name (new value) | 99 / 65 | 219 / 195 |
  | the old value | 57 / 71 | 9 / 13 |

- **The head fits its training items fully, and holds up on new ones.**

  | fact-operand accuracy, teacher-forced (seed 0 / seed 1) | `cpu_m1_rn` | `cpu_m1_bind` |
  |---|---|---|
  | its own training items, random names (500) | 94.3 / 97.3% | **100 / 100%** |
  | new items, pool names | 68.9 / 53.8% | 92.3 / 87.1% |

  Counts are in `results/fit/` and `results/probes/`.
- **Wrong numbers are no longer the main error.** On `val_poolnames`, the first errors are:

  | first error (seed 0 / seed 1) | `cpu_m1_rn` | `cpu_m1_bind` |
  |---|---|---|
  | wrong number | 166 / 168 | 46 / 68 |
  | wrong step name | 33 / 46 | 28 / 36 |
  | wrong formula, a training shape | 26 / 27 | 26 / 38 |
  | wrong number of steps | 38 / 36 | 36 / 36 |

  What is left is about evenly spread between wrong numbers, step names, formula and step count.

### What did not change

- **The printed operator is still ignored.**
  - On the 136 flip items, the model wrote the printed operator 0 times on either seed.
  - With pool names, it wrote the trained formula 77 and 77 times.
  - As predicted, binding does not teach rule reading.
- **New formula shapes:** still solved 0 times.
- **The professions' own names do worse than pool names:** 109 / 47 against 163 / 123.
  - The first errors on these items are mostly wrong numbers, 104 / 91. Teacher-forced fact-operand accuracy there is
    82.4 / 66.3%.
  - Inference, not tested: with every training name random, these names never appear in training. So the core never
    learned their embeddings, and the head has less to match on.
  - `cpu_m1_rn` shows the same gap: 35 / 26 against 47 / 28.
- **Seed 1 is weaker on the professions' names.** On val and `dev_seen` it also has many malformed outputs (72 and 82).
  `cpu_m1_rn` seed 1 had the same (101 and 91), so this comes from the shared core and data, not from the head.

## Loss composition (measured after the run; see the addendum to `PLAN.md`)

- **How the loss was composed.** The bind loss was added to the LM loss with weight 1.0, and its gradients reach the
  module's shared block (no detach). So the intervention is the head, the copy and the auxiliary labels together.
- **Final values,** from `losses.py` on each run's final checkpoint. Per-checkpoint values were not logged during this
  run.
  - **LM loss:** the mean per answer token the module is trained on.
  - **Bind loss:** the mean per operand.

| seed 0 / seed 1 | `cpu_m1_rn` LM | `cpu_m1_bind` LM | `cpu_m1_bind` bind |
|---|---|---|---|
| training items, as trained (2,000) | 0.061 / 0.047 | 0.084 / 0.087 | 0.0001 / 0.0002 |
| `val_poolnames` (1,000 items) | 0.338 / 0.599 | 0.248 / 0.438 | 0.366 / 0.773 |
| val, the professions' names (1,000 items) | 0.414 / 0.785 | 0.301 / 0.630 | 1.039 / 2.876 |

- **The bind loss converged on training items** (about 0.0001). It stays higher on new items, and highest on the
  professions' names, which this run's training never shows.
- **The LM loss is higher on training items** than `cpu_m1_rn`'s, by 0.023 and 0.040, **and lower on held-out
  items**, on both seeds.
  - Inference, not tested: this fits the auxiliary loss, or the module's 129 fewer inner units, costing some fit on
    training items. This run cannot tell those two apart.
  - Whether it limits the 60% target is also untested. A sweep of the bind weight, or a detached head, would say.
- **The pre-registered criteria were met anyway.** By the addendum's reading, there is no miss to attribute.

## Reading and next step (owner's decision; nothing started)

The plan's row for this outcome is: *"trained binding recovers a large part of the renamed collapse. Next: fresh random
names per exposure, then per-item operator variation."*

1. **Fresh random names on every exposure** (data only). Today each training item keeps one set of random names for
   the whole run. New names each time it is drawn would keep any name from carrying its own information.
   - Correction to the first version of this report: drawn from the training pool as now, it would not close the gap
     between the professions' names and the pool names. Those names would still never appear in training.
2. **Per-item operator variation.** The flip probe shows this is needed before a printed rule can matter at all. It
   needs `tasks/check1.py` to grade formulas that no template names.

## Limits

- Two seeds, one scale, one generator, validation for the probes.
- The copy is a decoding mechanism the model does not learn, like the calc tool. The model learns only which name to
  copy from. Results for this arm are not comparable with arms that write every digit themselves, except as stated
  here.
- The B2 measure is not the same quantity for the two arms. Both say whether the operand ends up exactly right given
  the right prefix.
- The oracle conditions of `probes.py` were not run on the bind arm: its oracle decoder does not copy.

## Evidence

- `results/cpu_m1_bind-seed{0,1}-M.result.json`, `results/cpu_m1_bind.ledger.jsonl`: the run records.
- `results/diagnosis/cpu_m1_bind-seed{0,1}.json`: counts, sub-kinds and examples. The command:
  `python experiments/arm_m_capacity/diagnose.py --scale cpu_m1_bind --seed N --out runs --splits val val_poolnames train_random dev_seen dev_renamed dev_unseen dev_transfer`
- `results/probes/cpu_m1_bind-seed{0,1}.json`: `python experiments/arm_m_rn/probes.py --scale cpu_m1_bind --seed N --out runs`
- `results/fit/{cpu_m1_bind,cpu_m1_rn}-seed{0,1}.json`: `python experiments/arm_m_bind/fit.py --scale S --seed N --out runs`
- `results/losses/{cpu_m1_bind,cpu_m1_rn}-seed{0,1}.json`: `python experiments/arm_m_bind/losses.py --scale S --seed N --out runs`
- The runs were trained and scored at `7e59ca9`; reproduce them there. A later change to a training file changes the
  training fingerprint, and `train.run` then refuses to reuse their checkpoints, as for every earlier run.
