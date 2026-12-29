# Arm M with all training names random (`cpu_m1_rn`): pre-registered plan

Written and committed on 2026-12-29, before any `cpu_m1_rn` run. The owner approved this run on 2026-12-29: 2 seeds,
CPU only, $0, no GPU.

## Why

`experiments/arm_m_capacity/DIAGNOSIS.md` found that arm M, at `cpu_m1` size, links each name to a formula. It does not
read the rule printed in the prompt:

- `dev_seen` solve is 76–79%, but only 3–7% once just the names change;
- validation renamed with training-pool names gets 4–7%.

Half of the training items keep the professions' own names (`gen.RANDOM_NAME_SHARE = 0.5`). In those items each name
always carries the same formula, so memorizing name → formula fits them without reading anything.

**Question.** With that shortcut removed, so that every training item carries random pool names, does the same model,
data and budget learn to apply the printed rule?

## Design

`cpu_m1_rn` is `cpu_m1` with one setting added: `random_name_share: 1.0`.

- **Data.** `gen.build` draws the rename coin for every training item whatever the share. So the training problems,
  their order, ids, pairs, tasks, forms and per-item token lengths are unchanged; only the names differ. These checks
  were run on the real configs before this commit:
  - vocabulary identical (V = 542);
  - every non-training split's data hash identical;
  - per-item training lengths identical (1,992,006 tokens in total);
  - share of renamed training items 1.0.

  `tests/test_tasks.py` has tests for these.
- **Budget.** Same `core_tokens` 10M and `arm_tokens` 30M. With identical lengths and the same per-step sampling
  streams, the prediction is *exactly* `cpu_m1`'s steps, examples and supervised answer tokens, seed by seed:
  - core steps 4938 / 4945;
  - module steps 14118 / 14107;
  - supervised tokens 8,344,670 / 8,348,078.

  Any difference is reported as a deviation.
- **Everything else** is the same as `cpu_m1`: architecture (core ~570K, module ~1M, copy head on), seeds 0 and 1,
  `--budget tokens`, scoring, floors and dev splits.
- **Known risk.** The professions' own names and the held-out names never occur in training at all now. Their
  embeddings stay at initialization, and they can be written only through the copy head. Plain `val` and every dev split
  use such names. So plain `val` may fall even if rule reading is learned. That is why the primary read below uses
  `val_poolnames`, whose names were trained.

## Measurements

Per run:

- the recorded scores (`val`, the eight dev splits, floors, validity gate);
- steps, examples, supervised tokens, total tokens and wall time;
- `experiments/arm_m_capacity/diagnose.py --splits val val_poolnames train_random dev_seen dev_renamed dev_unseen
  dev_transfer`.

The diagnosis gives solve accuracy split into training-shaped and new-shape items, and the first-error kinds.

## Pre-registered reading (both seeds must agree; otherwise "mixed", reported as such)

- **W1, reads the rule in names it trained on:** solve accuracy on training-shaped items of `val_poolnames` is
  ≥ 60% on both seeds.
  - `cpu_m1` got 5–7% here, and 70–73% on the same items with the professions' names.
  - So 60% is within about 10 points of what `cpu_m1` scores when the shortcut is available.
  - This replaces DIAGNOSIS.md's "within 10 points of plain val solve". Under `cpu_m1_rn`, plain val uses untrained
    names, so that comparison would be met trivially if both are low.
- **W2, carries over to held-out names:** `dev_renamed` grounded score ≥ 28.5 (floor 18.5 + 10, the target from
  `experiments/arm_m_capacity/PLAN.md`) on both seeds.
- **Secondary:** `dev_unseen` ≥ 19.3 and `dev_transfer` ≥ 21.4 (floor + 5). New formula shapes are not addressed by this
  run; 0% solve on them is the expectation, not a miss of this experiment.

| outcome | reading |
|---|---|
| W1 and W2 | The name shortcut was the cause; the model can read rules. Next: new formula shapes (formulas randomized per training item). |
| W1, not W2 | It reads rules in names it trained on, but cannot use untrained name tokens. Next: name-embedding handling (for example names drawn from a far larger pool, or shared embeddings for names), not capacity. |
| not W1, `train_random` fit ≥ 80% | It fits its training set by memorizing instances, not rules. Next: more distinct problems, not more steps. |
| not W1, `train_random` fit < 80% | Without the shortcut this model cannot fit the task in this budget. Next: binding help (a pointer over facts) or a curriculum; the owner decides. |

No further runs follow from this plan without the owner's decision.

## Not changed

No other scale's data, settings or fingerprint changes: `random_name_share` defaults to `gen.RANDOM_NAME_SHARE`, and
`tests/test_tasks.py` checks that the default gives byte-identical data.
