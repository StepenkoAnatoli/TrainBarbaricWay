# Zero-training probes: arm M binds values only for familiar names, and never follows a printed operator

Run on 2026-12-29 from the finished `cpu_m1` and `cpu_m1_rn` checkpoints (seeds 0 and 1). They were suggested by an
outside review (GPT) of PR #9 as the cheapest way to choose the next experiment before spending training time. No
training; CPU only; $0.

**Answer.** Two separate deficits, and binding is the larger recoverable one on training-shaped items.

1. **Value binding.**
   - With the professions' own names, `cpu_m1` retrieves a fact's value by its name: it does so in 243 / 250 of 319
     swap items.
   - With unfamiliar names it mostly does not, in either model. Writing the right numbers in for the model recovers
     most of the loss:
     - `cpu_m1`: 20 / 22 → 173 / 171 of 319;
     - `cpu_m1_rn`: 47 / 28 → 208 / 180.
2. **Rule reading.**
   - With one printed `plus` ↔ `minus` flipped, the model writes the printed operator **0 times** in 544 tries
     (136 items × 4 runs × 2 name sets).
   - When its output lines up with the item's steps, it writes the trained formula instead.
   - This holds with random names too, so the formula comes from the rule line's pattern, not from the names.
   - No binding fix alone can make it follow a printed operator.

## Method

`experiments/arm_m_rn/probes.py`. The items are the 319 answerable solve items of validation, each in two versions:
- **`val`:** the professions' own names;
- **`pool`:** renamed with training-pool names, as in `diagnose.py`.

All conditions decode greedily with the calc tool in the loop, as scoring does.

| condition | what changes | what it tests |
|---|---|---|
| base | nothing | |
| shuffle | the fact lines in another order; answers unchanged | does retrieval depend on position? |
| swap | two inputs' values exchanged; answers recomputed | does the written operand follow the name (new value) or not (old value)? |
| flip | `words`-form items only: one printed `plus` ↔ `minus`; answers recomputed (136 items) | does the operator follow the print or the trained formula? |
| oracle numbers | every number the model starts inside `calc ( … )` is replaced by the right one for that step and place | how much binding alone would recover (an upper-bound estimate, not accuracy) |
| oracle expression | the whole right expression is written after each `calc (` | what is left: step names, step count, answer |
| teacher forcing | the right answer as prefix; next-token accuracy by role (a number counts only if all its tokens are right) | which part of the answer is weak |

Checks, all passing:
- **The decoder is unchanged.** With no forcing, the oracle decoder's outputs equal `train.evaluate.generate`'s. This is
  asserted on every run.
- **The grader agrees with the repository's.** The strict grader (same steps, names, expressions and answer) agrees with
  the repository's grounded grade on every base item: 226 / 233 / 35 / 26 grounded in both, 0 disagreements.
- **The edits are graded as intended,** on all 319 items of both sets:
  - The right answers grade correct in every condition. They read as `by_name` (swap) and `printed` (flip).
  - The original answers grade wrong on the edited items. They read as `old_value` and `training`.

## Results (correct of 319, or of 136 for flip)

Order in every cell: `cpu_m1` seed 0, seed 1, `cpu_m1_rn` seed 0, seed 1.

| condition | `val` names | `pool` names |
|---|---|---|
| base | 226 / 233 / 35 / 26 | 20 / 22 / 47 / 28 |
| shuffle facts | 228 / 244 / 43 / 26 | 19 / 20 / 50 / 32 |
| swap two values | 174 / 183 / 35 / 12 | 12 / 15 / 40 / 16 |
| flip one operator | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** |
| oracle numbers | 299 / 298 / 207 / 142 | **173 / 171 / 208 / 180** |
| oracle expression | 309 / 308 / 233 / 162 | 211 / 199 / 240 / 223 |

### Swap: what the first operand of a swapped input was (319 items)

| | `val` names | `pool` names |
|---|---|---|
| followed the name (new value) | 243 / 250 / 96 / 50 | 48 / 61 / 99 / 65 |
| the old value, now printed on the other input's line | 2 / 4 / 62 / 48 | 71 / 64 / 57 / 71 |
| another number | 64 / 59 / 91 / 68 | 101 / 94 / 90 / 94 |
| output does not line up with the item's steps | 10 / 6 / 70 / 153 | 99 / 100 / 73 / 89 |

### Flip: which operator it wrote at the flipped place (136 items)

| | `val` names | `pool` names |
|---|---|---|
| the printed one | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** |
| the trained formula's | 130 / 132 / 65 / 66 | 81 / 64 / 75 / 71 |
| another formula | 2 / 3 / 37 / 17 | 16 / 27 / 44 / 28 |
| does not line up | 4 / 1 / 34 / 53 | 39 / 45 / 17 / 37 |

### Teacher forcing: % of next-token predictions right, by role

| role (count over 319 items) | `val` names | `pool` names |
|---|---|---|
| operand from a fact (1156) | **95.4 / 95.9** / 63.1 / 52.2 | **48.9 / 55.0** / 68.9 / 53.8 |
| operand from an earlier step (258) | 97.7 / 96.5 / 96.5 / 99.2 | 96.5 / 98.4 / 97.7 / 97.3 |
| literal in the rule (260) | 100 everywhere | 100 everywhere |
| operator (1279) | 96.9 / 97.3 / 92.4 / 93.3 | 90.9 / 91.7 / 92.9 / 92.8 |
| step name (525) | 100 / 100 / 85.7 / 77.7 | 83.2 / 79.0 / 87.0 / 84.0 |
| final answer (319) | 98.1 / 97.5 / 98.1 / 96.9 | 96.9 / 97.8 / 98.7 / 98.1 |

## Reading

GPT's pre-stated map: correct operators with poor retrieval and a large oracle gain point to the binding head;
incorrect operators even with corrected operands point to rule-learning data. Both hold here, on different items.

- **Retrieval is not by position.** Shuffling the fact lines barely changes anything (±11 items).
- **Retrieval is by name only for familiar names.**
  - With the professions' names, `cpu_m1` reads a fact operand right 95–96% of the time under teacher forcing, and
    follows the name in 243 / 250 swap items.
  - With pool names, those fall to 49–55% and 48 / 61. `cpu_m1_rn` is at 52–69% with either kind of name.
  - Copying an earlier step's result (96–99%) and the final answer (97–99%) are fine. The weak link is taking a
    printed fact's value by its name.
- **The old value turns up often with pool names** (57–71 of 319). It is now printed on the *other* input's line, so
  this is not positional retrieval. Inference, not tested: the model may choose numbers by their typical size for the
  role (for example `rate`-like operands are drawn from 1–50), not by name.
- **Binding is the largest recoverable loss on training-shaped items.**
  - Right numbers alone lift pool-name solve from 6–15% to 54–65% (oracle numbers). `cpu_m1_rn` seed 0 reaches 208 / 319
    (65%), above `PLAN.md`'s W1 bar of 60%.
  - This is an upper-bound estimate. A trained binding mechanism would have to earn it.
- **The printed operator is ignored.**
  - On training-shaped items, operators are mostly right (91–97% teacher-forced) only because there are six formulas
    to choose from.
  - Once the print disagrees with the trained formula, the model follows the trained formula every time it lines up,
    and the printed operator never.
  - That is why new formula shapes are solved 0 times (`DIAGNOSIS.md`). Fixing binding will not change it.

## What this suggests for the next run (owner's decision; nothing started)

The review's ranking holds, with one addition from the flip probe:

1. **Binding first.**
   - Explicit variable selection: a head trained to pick which printed name an operand refers to, with that name's whole
     value then copied deterministically, previous step results included.
   - Train it on the frozen `cpu_m1_rn` cores, same budget and seeds.
   - Pre-register as the review suggested:
     - ≥ +20 points of `val_poolnames` solve over `cpu_m1_rn` on both seeds;
     - binding errors, measured by these probes (teacher-forced fact operands, swap), at least halved;
     - W1's 60% as full success.
   - Weakened if binding improves but solve does not.
2. **Fresh random names on every exposure** (data-only): a cheaper alternative or a companion to (1). Today each
   training item keeps one fixed set of random names for the whole run.
3. **Then operator variation per training item** (operators and operand order varied per item, simple cases first).
   The flip probe shows this is needed for the printed rule to matter at all. It needs `tasks/check1.py` to grade
   formulas that no template names.
4. **The name-share curriculum is not recommended now.** Nothing here favours it over (1) or (2).

## Limits

- Two models, two seeds each, validation only; 319 solve items, 136 for flip, one flip per item, `words` form only.
- The oracles are upper-bound estimates under greedy decoding, not what a trained mechanism would reach.
- "Followed the name" is judged at the first operand of a swapped input in the first step that uses one. Outputs that
  do not line up are counted separately, not as failures of binding.
- Evidence: `results/probes/{cpu_m1,cpu_m1_rn}-seed{0,1}.json`. Command:
  `python experiments/arm_m_rn/probes.py --scale S --seed N --out runs`.
