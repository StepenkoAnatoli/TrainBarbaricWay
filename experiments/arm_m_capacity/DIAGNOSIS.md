# Arm-M failure diagnosis: the model keys formulas to names; it does not read the rules

**Question.** Why does arm M fit its training distribution (val 66–68, seen 70–71) yet solve
only 2–7% of held-out solve items (`REPORT.md`)? Answered read-only, from the finished `cpu_m1`
and `cpu_m1_wide` checkpoints (seeds 0 and 1). No training, CPU only, $0.

**Answer.** The model has learned *which formula goes with which name*, not how to apply the rule
printed in the prompt. Change only the names, to any names, and it fails:

- **Held-out names, same rules.** On `dev_renamed`, which keeps the training formulas and changes
  only the names, solve accuracy drops from about 77% to 3–7%.
- **Familiar names, new roles.** On validation renamed with training-pool names, the same collapse
  happens: solve 4–7%, total score 15.1–17.5 against a floor of 16.1. These names appear in
  training in every role. So the held-out names' rarity is not the cause.
- **Training items themselves.** Even on its own training items, the model is far worse when
  they carry random names: 23–67% against 87–95% with fixed names.
- **New formula shapes.** On held-out solve items whose formula is not one of the six training
  formulas, it solves **0** of 349 per run (163 unseen, 166 transfer, 20 renamed), in every run.

This is a task-design and training-signal problem. Capacity and prompt width (REPORT.md) do not
change it.

## Method

`experiments/arm_m_capacity/diagnose.py` does the following:
- reloads a run (`core.pt` and the arm's checkpoint);
- decodes exactly as scoring does (`train.evaluate.generate`);
- stops unless every recorded split score reproduces exactly (all did, for all 4 runs and all
  4 dev splits used);
- classifies each answerable solve and check item by its first error.

Each item is also tagged by whether all its formulas have the skeleton of one of the six training
rules (**known shape**: only new names or values are needed) or not (**new shape**: a formula
never trained). Three splits were added for this diagnosis; none is a recorded split:

- **`val_poolnames`:** validation with every name replaced by training-pool names (`gen.NAME_POOL`,
  the names that `build()` puts on half of the training items). It is graded in the original
  names, through the one-to-one mapping. Self-test: true answers grade grounded 1000 / 1000, and
  writing the original names on a renamed item grades grounded 0 times.
- **`train_fixed` / `train_random`:** the first 500 answerable solve items of the training pool
  with the professions' own names, and with random pool names. The mapping is rebuilt from each
  item. Self-test: 500 / 500 and 0, on both scales.

Evidence: `results/diagnosis/{cpu_m1,cpu_m1_wide}-seed{0,1}.json` (counts, sub-kinds and
examples). Command:
`python experiments/arm_m_capacity/diagnose.py --scale S --seed N --out runs --splits …`.

## Results: solve accuracy (grounded, single item)

Order in every cell: `cpu_m1` seed 0, seed 1, `cpu_m1_wide` seed 0, seed 1.

| items | names | formulas | solved |
|---|---|---|---|
| training, fixed names (500) | professions' own | trained | 93.0 / 94.8 / 88.6 / 86.6 % |
| training, random names (500) | random pool, as trained | trained | 58.2 / 66.6 / 23.2 / 40.2 % |
| val, training-shaped (304) | professions' own | trained | 213 / 222 / 230 / 227 (70–76%) |
| val renamed to pool names, training-shaped (304) | pool names, new roles | trained | **20 / 22 / 14 / 21 (5–7%)** |
| dev_seen (329) | professions' own | trained | 76.3 / 77.8 / 77.2 / 79.3 % |
| dev_renamed (326) | held out | trained | **4.3 / 3.4 / 2.8 / 7.1 %** |
| dev_unseen, training-shaped (150) | other professions | trained shape | 8 / 13 / 15 / 11 |
| dev_unseen, new shape (163) | other professions | never trained | **0 / 0 / 0 / 0** |
| dev_transfer, training-shaped (144) | rentals | trained shape | 10 / 10 / 6 / 10 |
| dev_transfer, new shape (166) | rentals | never trained | **0 / 0 / 0 / 0** |

Check items follow the same pattern. On val renamed to pool names, check items are 5–7 of 220
training-shaped and 0 of 18 new-shape (graded one item at a time; the recorded score pairs them,
which can only lower these).

## How it fails (first error, held-out solve items, both seeds of each scale)

| | dev_renamed | dev_unseen | dev_transfer |
|---|---|---|---|
| wrong step name (a name from the prompt in the wrong role) | 162 / 104 | 158 / 122 | 237 / 169 |
| wrong formula, and it is a **training** formula shape | 44 / 84 | 82 / 112 | 119 / 152 |
| wrong formula, any other shape | 2 / 3 | 7 / 3 | 1 / 1 |
| wrong number, the value of another fact in the prompt | 136 / 132 | 54 / 87 | 56 / 81 |
| wrong number, not a fact value | 70 / 67 | 36 / 25 | 28 / 32 |
| wrong number of steps | 74 / 144 | 73 / 191 | 84 / 118 |

Each cell is `cpu_m1` / `cpu_m1_wide`, summed over both seeds.

- **Training shapes win.** When it writes the wrong formula, it is almost always one of the six
  it trained on: 593 of 610 wrong-shape errors, over both scales and all three splits.
- **Names come from the prompt, but bound wrongly.** It almost never writes a training name
  where it does not belong (0 cases as a first error). It copies names from the prompt and
  attaches them to the wrong roles.
- **Wrong numbers are mostly binding errors too.** Most of them are the value of a different
  fact in the prompt.

So the model reads *which names are present*, picks the formula it associates with them, and fills
in values by rough position. It does not read the printed rule. Examples are in the JSON
(`examples`, per kind).

## Why the training data allows this (inferred, from the generator)

- **Fixed names are a sufficient shortcut.** Half of all training items keep the professions' own
  names (`gen.RANDOM_NAME_SHARE = 0.5`). In those, each name always carries the same formula, so
  memorizing name → formula solves them (93–95% fit). Nothing in that half requires reading the
  rule.
- **The random-name half is fitted poorly and partly memorized.** The model gets 58–67% (`cpu_m1`)
  and 23–40% (`cpu_m1_wide`) on training items it saw. It gets 5–7% on new instances with the
  same names and shapes, so what it solves there is largely the instances themselves.
- **Only six formula shapes exist in training** (the bookkeeping and inventory rules). A new
  shape never needs to be read, and the model never manages one (0 of 1,396 new-shape held-out
  solve items over the four runs: 349 per run).
- **Wider prompts made the random-name half harder to fit** (23–40% vs 58–67%). Decoy lines add
  more names to misbind. That fits REPORT.md: width lifted plan items, not solves.

Held-out names appear in training only as irrelevant facts (3,880 fact appearances, never in a
rule or an answer). That was the first hypothesis, and the `val_poolnames` probe **refutes** it as the
cause: names seen in every role fail just as badly.

## Limits

- Four runs, two scales, one task generator. Single-item grading for the extra splits; the
  recorded scores pair check items.
- **The score column on the training splits is not used.** The repo's pair check fails closed on
  decoy rule lines (`printed rule todo is not a known rule in its standard form`), so it marks
  every `cpu_m1_wide` training item invalid. Only training items carry decoys, so the recorded
  dev and val scores are unaffected. Per-item counts are reported instead.
- "Keys formulas to names" is an interpretation of the error pattern and of the fit gap. A
  direct test is the experiment below.

## Proposed next experiment (needs the owner's approval; nothing is started)

**`cpu_m1_rn` (all names random).** Train the `cpu_m1` architecture on the same budget and seeds
with **every** training item renamed with random pool names: `RANDOM_NAME_SHARE` 0.5 → 1.0. This
needs one small, config-gated code change, so the existing scales keep their exact data and
hashes. With no fixed names, memorizing name → formula stops working, and reading the printed rule
is the only way to fit. For the first time, this tests whether this architecture can learn the
behaviour at all.

Pre-registered reading:
- **It works** if `val_poolnames` solve rises to within 10 points of plain val solve, and
  `dev_renamed` clears its floor + 10 (28.5).
- **Capacity matters only once the shortcut is gone** if the training fit stays low as well. The
  random-name share would then need a curriculum, or the architecture would need help binding
  names to values (the existing copy head, or a pointer over the facts).
- **Still unaddressed:** new formula shapes, since only six exist. If the step above works, step
  two is to generate rule formulas at random per training item, so that operators have to be
  read too.

Cost: 2 seeds × about 3.5 h CPU (`cpu_m1` took 1.0 h core + 1.8 h module training, then about
1.5 h scoring, per seed), $0, no GPU. It would be its own pre-registered PLAN and PR.
