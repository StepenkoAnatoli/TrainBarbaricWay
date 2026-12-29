# Feed suggestions for TrainBarbaricWay (2026-12-30) — proposals, not implemented work

Source: owner's feed items, cited by title/date only. This document records
proposals for owner decision. It implements nothing, authorizes no training
and no spending, and the owner merges any follow-up work.

## Sellable filter and experiment discipline

- Commercial-use licence only; provenance recorded for every source.
- No copyleft, non-commercial, or restricted-flagship material.
- No GPT/Claude output as training data; no teacher model whose terms
  restrict training on its output.
- Every experiment pre-registered before training, with equal
  examples/steps fairness (budgets scaled by measured length ratio when an
  intervention lengthens only the prompt) and W1/W2-style readings fixed in
  advance. Report examples, steps, supervised tokens, total tokens and
  wall time per run.

## Suggestions

1. **RL only after format accuracy** (feed: "Tiny-model RL starts at
   30–40% accuracy", 2026-12-25). Supervised fine-tuning first; verifiable
   -reward RL only once format accuracy reaches roughly 30–40%.
2. **Executable-test RL, no teacher** (feed: "OpenFrogNano-4B releases its
   full Loop RL recipe", 2026-12-25). Reinforcement from executable tests
   and the existing dual checkers, with no teacher model.
3. **Angle-Scheduled Muon fair test** (feed: "Angle-Scheduled Muon
   improves language and vision training", 2026-12-29). Compare against
   Muon/AdamW on GPU only, equal examples/steps, held-out renamed/unseen
   reading; a CPU result does not transfer.
4. **Checkpoint averaging wired before the run** (feed: "GPT-2 hit 3.28
   loss in 2,265 steps on modded-nanogpt", 2026-12-21, Eigen-SWA). MIT
   pattern; the tracker must start before training, so decide in the plan,
   not after.
5. **Diagnose before training** (feed: "An 8B planner lifted actionable
   incidents to 60%", 2026-12-26). Paired diagnostic incidents before
   spending on another training round; hold problems fixed, change one
   surface factor.
6. **Grade-ordered curriculum test** (feed: "Grade-ordered synthetic data
   gained 3 to 6 points", 2026-12-21). Synthetic data trained in staged
   difficulty order vs uniform sampling, same total examples/steps.
7. **Pin tooling versions** (feed: "Four examples in a TRL skill fail on
   TRL 1.20", 2026-12-23). Pin and verify tool/library versions in every
   plan; stale examples waste a free run before the model learns anything.
