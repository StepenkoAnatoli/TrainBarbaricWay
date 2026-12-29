# Arm-M failure diagnosis: correct values only for familiar names, and a trained formula picked without reading the operator

**Question.** Why does arm M fit its training distribution (val 66–68, seen 70–71) yet solve
only 2–7% of held-out solve items (`REPORT.md`)? Answered read-only, from the finished `cpu_m1`
and `cpu_m1_wide` checkpoints (seeds 0 and 1). No training, CPU only, $0.

> **Corrected 2026-12-29, after an outside review (GPT) of PR #9.**
>
> - **Two classifier bugs, fixed in `c102d32`.**
>   - A negative intermediate value made a training formula look new. Example: 20 `dev_renamed` items were counted as
>     new-shape. Every val, `dev_seen` and `dev_renamed` item is in fact training-shaped.
>   - "Another fact's value" also counted the item's own step values.
>   - All tables below are recomputed with the fixed classifier.
> - **The first headline is withdrawn.** The first version said "the model keys formulas to names; it does not read the
>   rules". The zero-training probes on PR #9 (`experiments/arm_m_rn/PROBES.md`) show a different split:
>   - **The formula is picked without reading the printed operator.** With the operator word flipped, it writes the
>     trained formula, never the printed one, *also under random names*. So the formula is not keyed to the names.
>   - **The values are retrieved by name only for familiar names.** Writing the right numbers in for it recovers most
>     of the renamed collapse.

**Answer.** Two failures, measured separately:

1. **Binding values to unfamiliar names (the main cause of the renamed collapse).**
   - Changing only the names drops solve on training-shaped items from about 77% (`dev_seen`) to 3–7%
     (`dev_renamed`).
   - Validation renamed with training-pool names drops to 4–7%. These names are seen in every role during training,
     so the held-out names' rarity is not the cause.
   - The first error is mostly a wrong number. In most of those, the wrong number equals some other fact's value
     printed in the prompt. That is consistent with a binding error but does not prove where the number came from.
   - The probes on PR #9 measure it more directly: given the right prefix, `cpu_m1` predicts a fact-taken operand
     right 95–96% of the time with familiar names and 49–55% with pool names.
2. **Choosing a formula without reading the printed operator.**
   - A wrong formula is almost always one of the six trained ones (593 of 610).
   - Formulas never trained are solved **0** times: 163 `dev_unseen` and 166 `dev_transfer` solve items per run, in
     every run.
   - On PR #9, flipping a printed `plus` to `minus` (or back) never once made the model write the printed operator.

The tested capacity increase and prompt-width change (`REPORT.md`) did not resolve either one. That shows only that
those changes did not help, not that capacity is irrelevant.

## Method

`experiments/arm_m_capacity/diagnose.py` does the following:
- reloads a run (`core.pt` and the arm's checkpoint);
- decodes exactly as scoring does (`train.evaluate.generate`);
- stops unless every recorded split score it rescored reproduces exactly (all did);
- classifies each answerable solve and check item by its first error.

Each item is also tagged by whether all its formulas have the skeleton of one of the six training rules (**known
shape**: only new names or values are needed) or not (**new shape**: a formula never trained). A unary minus counts as
part of its number. Checked: the numeric skeleton of every val and dev item equals its symbolic formula's skeleton.

Three splits were added for this diagnosis; none is a recorded split:

- **`val_poolnames`:** validation with every name replaced by training-pool names (`gen.NAME_POOL`, the names that
  `build()` puts on half of the training items). It is graded in the original names, through the one-to-one mapping.
  Self-test: true answers grade grounded 1000 / 1000, and writing the original names on a renamed item grades grounded
  0 times.
- **`train_fixed` / `train_random`:** the first 500 answerable solve items of the training pool, with the professions'
  own names and with random pool names. The mapping is rebuilt from each item. Self-test: 500 / 500 and 0, on both
  scales.

Evidence: `results/diagnosis/{cpu_m1,cpu_m1_wide}-seed{0,1}.json` (counts, sub-kinds and examples, recomputed with the
fixed classifier). Command:
`python experiments/arm_m_capacity/diagnose.py --scale S --seed N --out runs --splits …`.

## Results: solve accuracy (grounded, single item)

Order in every cell: `cpu_m1` seed 0, seed 1, `cpu_m1_wide` seed 0, seed 1. Every row but the last two is training
formulas only.

| items | names | solved |
|---|---|---|
| training, fixed names (500) | professions' own | 93.0 / 94.8 / 88.6 / 86.6 % |
| training, random names (500) | random pool, as trained | 58.2 / 66.6 / 23.2 / 40.2 % |
| val (319) | professions' own | 226 / 233 / 243 / 239 (71–76%) |
| val renamed to pool names (319) | pool names, new roles | **20 / 22 / 14 / 21 (4–7%)** |
| dev_seen (329) | professions' own | 76.3 / 77.8 / 77.2 / 79.3 % |
| dev_renamed (326) | held out | **4.3 / 3.4 / 2.8 / 7.1 %** |
| dev_unseen, training-shaped (150) | other professions | 8 / 13 / 15 / 11 |
| dev_transfer, training-shaped (144) | rentals | 10 / 10 / 6 / 10 |
| dev_unseen, new shape (163) | other professions | **0 / 0 / 0 / 0** |
| dev_transfer, new shape (166) | rentals | **0 / 0 / 0 / 0** |

Check items follow the same pattern. They are graded one item at a time here; the recorded score pairs them, which can
only lower these numbers.

## How it fails (first error, held-out solve items, both seeds of each scale)

| | dev_renamed | dev_unseen | dev_transfer |
|---|---|---|---|
| wrong step name (a name printed in the prompt, in the wrong place) | 162 / 104 | 158 / 122 | 237 / 169 |
| wrong formula, a **training** formula shape | 44 / 84 | 82 / 112 | 119 / 152 |
| wrong formula, any other shape | 2 / 3 | 7 / 3 | 1 / 1 |
| wrong number, equal to a printed fact's value | 161 / 154 | 65 / 96 | 65 / 89 |
| wrong number, equal to one of the item's step values | 2 / 0 | 0 / 0 | 0 / 0 |
| wrong number, none of these (a sign flip: 0 everywhere) | 43 / 45 | 25 / 16 | 19 / 24 |
| wrong number of steps | 74 / 144 | 73 / 191 | 84 / 118 |

Each cell is `cpu_m1` / `cpu_m1_wide`, summed over both seeds.

- **Training shapes win.** When it writes the wrong formula, it is almost always one of the six it trained on: 593 of
  610 wrong-shape errors, over both scales and all three splits.
- **Names come from the prompt.** It never writes a name that the prompt does not contain as a first error. It writes
  a printed name in the wrong place.
- **Wrong numbers mostly equal another printed fact's value.** That is consistent with retrieving the wrong fact; a
  match of values cannot prove the source. The probes on PR #9 test it directly (swap two facts' values; teacher
  forcing).

Examples are in the JSON (`examples`, per kind).

## Why the training data allows this (inferred, from the generator)

- **Fixed names give a shortcut for values.** Half of all training items keep the professions' own names
  (`gen.RANDOM_NAME_SHARE = 0.5`). These are fitted at 93–95%, and familiar names bind correctly. Random-name items are
  fitted at 23–67%.
- **Only six formula shapes exist in training** (the bookkeeping and inventory rules). The model can pick among six
  patterns without reading the operator words. The flip probe shows it does exactly that, whatever the names.
- **New instances are much worse than training items with the same kind of names.** It solves 58–67% (`cpu_m1`) of its
  own random-name training items, against 4–7% of new instances with pool names. This is consistent with memorizing
  instances, but it is not proof of it.
- **Wider prompts made the random-name half harder to fit** (23–40% against 58–67%). Decoy lines add more names to
  misbind.

Held-out names appear in training only as irrelevant facts (3,880 fact appearances, never in a rule or an answer). That
was the first hypothesis. The `val_poolnames` probe **refutes** it as the cause: names seen in every role fail just as
badly.

## Limits

- Four runs, two scales, one task generator, one architecture, one training objective and one budget. Single-item
  grading for the extra splits; the recorded scores pair check items.
- **The score column on the training splits is not used.** The repo's pair check fails closed on decoy rule lines
  (`printed rule todo is not a known rule in its standard form`). So it marks every `cpu_m1_wide` training item
  invalid. Only training items carry decoys, so the recorded dev and val scores are unaffected. Per-item counts are
  reported instead.
- The guessing floors used in `REPORT.md` are a specific blind-strategy baseline, not a statistical chance level.

## Next experiment, as first proposed (run since as `cpu_m1_rn`, PR #9)

**`cpu_m1_rn` (all names random).** Train the `cpu_m1` architecture on the same budget and seeds with **every**
training item renamed with random pool names (`random_name_share` 1.0, config-gated). Its pre-registered plan, results
and the probes are in `experiments/arm_m_rn/` on PR #9.
