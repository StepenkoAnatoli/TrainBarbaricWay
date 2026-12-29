# Arm M with a bind head (`cpu_m1_bind`): pre-registered plan

Written and committed before any training. Approved by the owner on 2026-12-29: "Yes", in answer to "Should I write the
pre-registered plan and code for the binding head, and then train it?". CPU only, $0, no GPU.

## Why

The zero-training probes (`experiments/arm_m_rn/PROBES.md`) found two separate deficits in arm M:

- **Value binding.** With unfamiliar names the model takes the wrong fact's value. Under teacher forcing it gets a
  fact-taken operand right 49–69% of the time.
- **Rule reading.** With a printed `plus` ↔ `minus` flipped, it writes the trained formula, never the printed one.

Writing the right numbers in for it lifts `val_poolnames` solve on `cpu_m1_rn` from 47 / 28 to 208 / 180 of 319 (an
upper bound). This run tests whether a trained binding mechanism earns part of that. It is the first of the outside
review's ranked steps (GPT): explicit variable selection, then deterministic retrieval of the value.

## What changes, and nothing else

**`cpu_m1_bind` is `cpu_m1_rn` exactly, plus `"bind_head": true`.** Everything else is the same:
- data: every training name random, the same `data_seed` and splits;
- architecture and budgets;
- seeds 0 and 1;
- the optimizer and the sampling of every step.

**The bind head (`model/net.py`, `BindHead`).** It is one part of the module and has its own parameters.
- **Where it acts.** At each position whose next token starts a number inside `calc ( … )`, it scores:
  - the name of each fact in the prompt;
  - the name of each step already worked (`NAME = calc ( … ) = V ;`);
  - and none.
- **What it learns** (`train/common.py`, `bind_targets`; `train/run.py`, `bind_loss`). Its targets come from the
  item's own step formulas:
  - the name the operand refers to;
  - or none, for a literal of the rule.
  - Its cross-entropy is added to the module's loss at every operand of every worked training answer, about 86,000
    operands in the training pool.
- **What the decoder does** (`train/evaluate.py`, `generate`). When the module would start a number inside a calc
  expression, it asks the head.
  - If the head chooses a name, the decoder copies the value printed after that name, whole. The name is a fact's in
    the prompt, or a step's in the work so far.
  - The next free choice may not then extend that number.
  - If the head chooses none, the module writes the number itself.
  - The calc tool, the interpreter and everything else are unchanged.
- **Equal parameters.** The module's inner width is reduced to pay for the head: 1,000,124 trainable parameters against
  `cpu_m1_rn`'s 1,000,125.
- **Training cost.** The budget is still counted in tokens. The head's training cost is not in the operations
  estimate; it is one dot product per operand and slot.
- **The other arms and scales.** These are unchanged:
  - Arm M without `bind_head` starts from the same weights as before; this is tested.
  - Its decoding takes the old path, unchanged.
  - The probes give the same numbers on `cpu_m1` as before.

**The deterministic copy is a mechanism the model does not learn.** It is like the calc tool, which also writes tokens
the model did not write. What is learned is the choice of where the value comes from. This is a change to how arm M
decodes, and it is stated as such in every result.

**The frozen core.** A change to the training code changes the core's fingerprint, so the run trains its core again
(about 1 h per seed). Core training is deterministic and sees the same data as `cpu_m1_rn`. Before the module is
judged, the core's weights are checked against `cpu_m1_rn`'s `core.pt` for the same seed, by state hash. If they
differ, the comparison with `cpu_m1_rn` confounds core and module, and the report says so.

## Measures (as for `cpu_m1_rn`)

- `experiments/arm_m_capacity/diagnose.py`, splits `val val_poolnames train_random dev_seen dev_renamed dev_unseen
  dev_transfer`. It decodes with `train.evaluate.generate`, so with the bind head.
- `experiments/arm_m_rn/probes.py`:
  - **Run:** base, shuffle, swap, flip and teacher forcing.
  - **Not run on a bind arm:** the oracle conditions. The oracle decoder does not copy.
  - **Teacher forcing on a bind arm.** An operand counts as right if the number the head would copy, given the right
    prefix, is the right number. Where the head chooses none, the module's own tokens must be right.

Baseline, `cpu_m1_rn`, seed 0 / seed 1 (fixed classifier, `c102d32`):
- `val_poolnames` training-shaped solve: 47 / 28 of 319.
- Teacher-forced fact-operand accuracy on `val_poolnames`: 68.9 / 53.8%.

## Criteria, fixed now

| | criterion | seed 0 | seed 1 |
|---|---|---|---|
| **B1** (primary) | `val_poolnames` training-shaped solve ≥ `cpu_m1_rn` + 20 points | ≥ 111 of 319 | ≥ 92 of 319 |
| **B2** | teacher-forced fact-operand errors on `val_poolnames` at most half of `cpu_m1_rn`'s | accuracy ≥ 84.5% | accuracy ≥ 76.9% |
| **full success** | `PLAN.md` W1 of arm_m_rn: `val_poolnames` training-shaped solve ≥ 60% | ≥ 192 of 319 | ≥ 192 of 319 |

- Each criterion must hold on **both** seeds.
- **Also reported:** `dev_renamed` against arm_m_rn's W2 (≥ 28.5), `dev_unseen` ≥ 19.3, `dev_transfer` ≥ 21.4, the
  validity gate, the swap probe's `by_name` and `old_value` counts, and the bind head's teacher-forced fit on
  `train_random`.
- **Predictions, not criteria:**
  - Flip probe: the printed operator is still followed 0 times, since nothing here teaches operators.
  - New formula shapes are still solved 0 times.
  - Training steps, tokens and supervised tokens are identical to `cpu_m1_rn`, seed by seed, since the sampling is
    unchanged.

## Reading, fixed now

| outcome (both seeds) | reading | next |
|---|---|---|
| B1 and B2 | trained binding recovers a large part of the renamed collapse | fresh random names per exposure, then per-item operator variation (`PROBES.md`) |
| B2, not B1 | binding is learned, but solve is limited by other errors | the first-error table says which; likely the formula and steps (rule reading) |
| not B2 | the head did not learn to bind from this signal | its fit on `train_random` decides: low fit, the frozen core's states do not carry what is needed; high fit, it fits instances |
| the seeds disagree | inconclusive | reported as is; no third seed without the owner's approval |

## Cost and guards

- **Per seed:** core about 1 h, module about 2 h, scoring about 1.5 h, diagnosis and probes about 1.5 h. Both seeds
  run in parallel, one thread each. CPU only, $0, no GPU.
- **Clean tree.** Run on a clean tree at the commit that adds this plan. `train.run` records the commit and whether
  the tree was dirty.
- **Results** go in `experiments/arm_m_bind/REPORT.md` with `results/`. The draft PR is for the owner to merge after
  the merge gate.

## Addendum: loss composition (written 2026-12-29, after both seeds were trained and scored; not pre-registered)

The owner asked for the loss composition to be registered before training. Both seeds had already finished, so
everything in this section is recorded after the fact, and is labeled so. Nothing above it has been changed.

1. **The settings used,** as the code at `7e59ca9` has them:
   - **Total loss:** `train/run.py` `step_fn` adds the LM loss and `bind_loss` with weight 1.0: `loss = lm + bind`.
   - **No detach.** The bind loss's gradients flow into the module's own block and norm, which the LM head and the
     copy head share. The frozen core gets none.
   - **Rationale.** The head needs states that tell names apart. Letting its loss shape the shared block is the
     simplest way to get them, and weight 1.0 adds no tuned constant.
   - **What the intervention is.** It is therefore the head, the copy, and about 86,000 auxiliary labels that also
     reshape the shared block. It is not the head alone.
2. **Separate logging.** The LM loss and the bind loss were not logged apart during training. Each run keeps only its
   last checkpoint, so per-checkpoint values cannot be recovered. `losses.py` measures the final values (table in
   `REPORT.md`). Per-checkpoint logging, training and validation, is added for the next run and pre-registered there.
3. **Reading.**
   - B1 or B2 missed with the bind loss converged: the head or copy mechanism failed.
   - B1 or B2 missed with the bind loss not converged, or with the LM loss degraded against `cpu_m1_rn`: auxiliary-loss
     interference. The next test would be a sweep of the weight, or a detached head.
   - Applied after the fact: B1 and B2 were met on both seeds, so neither miss arises here.
4. **Unchanged and checked.** `cpu_m1_bind` is `cpu_m1_rn` plus `bind_head` only. These are equal or identical, seed
   by seed:
   - trainable parameters: 1,000,124 against 1,000,125;
   - core weights, by state hash;
   - module steps, examples per step, and tokens, supervised tokens and padded tokens.

   B1, B2 and W1 are as registered above.
