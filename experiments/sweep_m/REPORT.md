# Sweep M: how many tokens per parameter arm M wants

A compute-optimal sweep of arm M on CPU, in the style of the Chinchilla paper (Hoffmann et al. 2022). The question is how to split a fixed training budget between a bigger module and more training tokens for this task. A second question is whether more fresh data lets arm M beat its guessing floors at all. In the smoke runs it never did.

Cost: $0. Two CPU cores, no GPU. 16 runs. The module training loops took 1.8 hours in all (the sum of the recorded `train.seconds`). Building the data, training the cores and scoring are not in that figure. With them the sweep took about 4 hours of wall time.

## Setup

- Arm M exactly as in EXP-001 (`train.run.run_arm`, unchanged): a frozen core with the smoke shape (dim 64, 2 layers, 153,374 parameters, 1.5M tokens) and one trainable module with a copy head, trained on worked answers with the calc tool.
- Only the module's size changes: 80k, 160k, 320k and 640k trainable parameters. At dim 64 the smallest possible module is about 60k, because the output layer alone is 64 × 542 + 542 = 35k. So 80k is near the floor.
- Budget C = N × D (trainable parameters × training tokens). Three budgets: 2.4e11, 7.2e11 and 2.16e12 (the middle one is the smoke budget of 240k × 3M). At each budget every size gets D = C / N tokens.
- Fresh data: 400,000 generated training items instead of 6,000. The longest run (80k at the top budget, 27M tokens) sees the pool about once. Every other run sees part of it. The validation split has 300 items instead of 100.
- Everything else is the smoke config: AdamW, learning rate 3e-3 with cosine decay to the budget, batch 32. Warm-up is 20 steps instead of 30, because the shortest runs have about 85 steps.
- Seeds: seed 0 at all 12 points, and seed 1 at the 4 points of the top budget.
- Main measure: validation loss (cross-entropy on the answer tokens arm M writes). Scores are the grounded scores from the usual checkers, beside their guessing floors.

Config: `experiments/sweep_m/config.json`. Driver: `train/sweep.py`. Every run: `experiments/sweep_m/ledger.jsonl`. Table and fits: `experiments/sweep_m/results.json`.

## Results

| C | N | seed | tokens D | D/N | passes over pool | val loss | val / floor | seen / floor | renamed / floor | unseen / floor | transfer / floor | train seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.4e11 | 80,053 | 0 | 3,001,417 | 37.5 | 0.11 | **0.5098** | 20 / 13.3 | 21 / 12 | 4 / 15 | 5 / 13 | 3 / 12 | 112 |
| 2.4e11 | 160,033 | 0 | 1,500,493 | 9.4 | 0.06 | 0.5703 | 19.7 / 13.3 | 21 / 12 | 10 / 15 | 5 / 13 | 7 / 12 | 85 |
| 2.4e11 | 319,993 | 0 | 750,171 | 2.3 | 0.03 | 0.6748 | 14.3 / 13.3 | 14 / 12 | 6 / 15 | 6 / 13 | 7 / 12 | 53 |
| 2.4e11 | 640,042 | 0 | 375,661 | 0.6 | 0.01 | 0.8058 | 10 / 13.3 | 10 / 12 | 7 / 15 | 4 / 13 | 7 / 12 | 53 |
| 7.2e11 | 80,053 | 0 | 9,002,091 | 112.5 | 0.34 | **0.3268** | 29 / 13.3 | 31 / 12 | 4 / 15 | 4 / 13 | 3 / 12 | 341 |
| 7.2e11 | 160,033 | 0 | 4,502,216 | 28.1 | 0.17 | 0.3532 | 25.7 / 13.3 | 29 / 12 | 6 / 15 | 9 / 13 | 11 / 12 | 223 |
| 7.2e11 | 319,993 | 0 | 2,252,160 | 7.0 | 0.09 | 0.5029 | 22.3 / 13.3 | 22 / 12 | 5 / 15 | 9 / 13 | 9 / 12 | 153 |
| 7.2e11 | 640,042 | 0 | 1,125,584 | 1.8 | 0.04 | 0.5682 | 19.3 / 13.3 | 14 / 12 | 5 / 15 | 10 / 13 | 11 / 12 | 139 |
| 2.16e12 | 80,053 | 0 | 27,000,687 | 337.3 | 1.02 | 0.2611 | 38 / 13.3 | 40 / 12 | 7 / 15 | 4 / 13 | 4 / 12 | 1077 |
| 2.16e12 | 80,053 | 1 | 27,002,058 | 337.3 | 1.02 | 0.2369 | 40.3 / 13.3 | 43 / 12 | 4 / 15 | 9 / 13 | 10 / 12 | 1067 |
| 2.16e12 | 160,033 | 0 | 13,501,008 | 84.4 | 0.51 | 0.2625 | 35 / 13.3 | 39 / 12 | 6 / 15 | 5 / 13 | 11 / 12 | 681 |
| 2.16e12 | 160,033 | 1 | 13,500,545 | 84.4 | 0.51 | **0.2089** | 44.3 / 13.3 | 39 / 12 | 4 / 15 | 9 / 13 | 13 / 12 | 741 |
| 2.16e12 | 319,993 | 0 | 6,752,202 | 21.1 | 0.26 | 0.2931 | 33.7 / 13.3 | 34 / 12 | 6 / 15 | 9 / 13 | 9 / 12 | 514 |
| 2.16e12 | 319,993 | 1 | 6,752,219 | 21.1 | 0.26 | 0.3067 | 32.3 / 13.3 | 33 / 12 | 6 / 15 | 8 / 13 | 11 / 12 | 536 |
| 2.16e12 | 640,042 | 0 | 3,375,882 | 5.3 | 0.13 | 0.3831 | 24.3 / 13.3 | 29 / 12 | 10 / 15 | 7 / 13 | 9 / 12 | 429 |
| 2.16e12 | 640,042 | 1 | 3,377,129 | 5.3 | 0.13 | 0.3977 | 25 / 13.3 | 28 / 12 | 4 / 15 | 6 / 13 | 8 / 12 | 404 |

Bold: the lowest loss at each budget.

### The best split

Two fits, both computed by `python -m train.sweep --report`:

| Budget C | Lowest measured loss | Parabola in log N (Chinchilla approach 2) | Loss model (approach 3) |
|---|---|---|---|
| 2.4e11 | 80k, 37 tokens/param | minimum below the grid (no answer) | 70k, 49 tokens/param |
| 7.2e11 | 80k, 112 tokens/param | minimum below the grid (no answer) | 88k, 93 tokens/param |
| 2.16e12 (2 seeds) | 160k, 84 tokens/param (mean loss 0.2357 against 0.2490 for 80k) | 118k, 156 tokens/param | 110k, 178 tokens/param |

The loss model fitted to all 16 runs is L = 0.0017 + 738,600 / N^1.42 + 97.8 / D^0.37, with an RMS error of 0.026.

What this says:

1. **At these budgets arm M wants far more tokens per parameter than Chinchilla's 20.** At the top budget, the only one with two seeds and a minimum inside the grid, both fits put the best split at about 110k–120k parameters on about 18–20M tokens: roughly 150–180 tokens per parameter. That is 8–9 times Chinchilla's ratio. At the two lower budgets the smallest module tested is best, so their best ratio is at least the one measured (37 and 112).
2. **The best ratio grows with the budget in this fit** (N_opt ∝ C^0.21, D_opt ∝ C^0.79), unlike Chinchilla's equal growth. Do not extrapolate it. It rests on three budgets, only one with two seeds. The largest modules at the lowest budget trained for only 85–170 steps, which may say more about their optimiser than their size. And the learning rate was the same for every size (see the limits below).
3. **Seed noise is about as large as the gap between neighbouring sizes.** The 160k module at the top budget gave 0.2625 with seed 0 and 0.2089 with seed 1. 80k and 160k are not reliably told apart. 320k and 640k are worse than the smaller modules at every budget. At the two lower budgets that rests on seed 0 alone. At the top budget both seeds agree: every 320k or 640k run (best 0.2931) is worse than every 80k or 160k run (worst 0.2625).

### Floors

- **With fresh data arm M beats its floor on the validation split and on the seen exam, for the first time.** With the two smallest modules at the top budget: validation 35–44 against a floor of 13.3, and seen 39–43 against 12. Every run but one (640k at the lowest budget) is above both floors. In the smoke runs M was at or below the floor even on seen items.
- **It does not generalise to new rules or names.** Renamed 4–10 against 15, unseen 4–10 against 13, and transfer 3–13 against 12. Only one run is above a transfer floor, by one point, within noise. More data teaches the rules M has seen. It does not teach M to handle new names or new rules. That is still the job of the other arms.
- These floors are lower than in the smoke runs (seen 12 here against 31 there). The large pool uses up most of the instances of one-rule chains, which a blind guess gets right, so the exams drawn after it have fewer of them. Scores here are not directly comparable with smoke scores.

### The other three exams

The first version of this report left out three development exams. `results.json` now has them for every run:

- **harder**: chains of three training rules, with numbers up to 999.
- **combo**: held-out pairs of seen rules.
- **cross**: pairs that mix professions.

| C | N | seed | harder / floor | combo / floor | cross / floor |
|---|---|---|---|---|---|
| 2.4e11 | 80,053 | 0 | 1 / 4 | 4 / 6 | 6 / 4 |
| 2.4e11 | 160,033 | 0 | 0 / 4 | 1 / 6 | 7 / 4 |
| 2.4e11 | 319,993 | 0 | 1 / 4 | 1 / 6 | 5 / 4 |
| 2.4e11 | 640,042 | 0 | 0 / 4 | 0 / 6 | 2 / 4 |
| 7.2e11 | 80,053 | 0 | 0 / 4 | 6 / 6 | 12 / 4 |
| 7.2e11 | 160,033 | 0 | 0 / 4 | 6 / 6 | 12 / 4 |
| 7.2e11 | 319,993 | 0 | 0 / 4 | 2 / 6 | 13 / 4 |
| 7.2e11 | 640,042 | 0 | 0 / 4 | 3 / 6 | 6 / 4 |
| 2.16e12 | 80,053 | 0 | 0 / 4 | 4 / 6 | 9 / 4 |
| 2.16e12 | 80,053 | 1 | 0 / 4 | 13 / 6 | 9 / 4 |
| 2.16e12 | 160,033 | 0 | 2 / 4 | 1 / 6 | 12 / 4 |
| 2.16e12 | 160,033 | 1 | 0 / 4 | 21 / 6 | 18 / 4 |
| 2.16e12 | 319,993 | 0 | 0 / 4 | 5 / 6 | 10 / 4 |
| 2.16e12 | 319,993 | 1 | 0 / 4 | 14 / 6 | 12 / 4 |
| 2.16e12 | 640,042 | 0 | 0 / 4 | 4 / 6 | 12 / 4 |
| 2.16e12 | 640,042 | 1 | 0 / 4 | 17 / 6 | 16 / 4 |

- **Cross**: above the floor in 15 of 16 runs. Arm M can combine rules from different professions when it has seen each rule.
- **Combo**: depends on the seed. All four seed-1 runs at the top budget are well above the floor (13–21 against 6), and all four seed-0 runs are at or below it (1–5). Two seeds cannot say which is typical.
- **Harder**: at or below the floor in every run. A check on the smoke checkpoints and on two of these runs (scripts and outputs in `experiments/diagnostics/`) narrowed down why:
  - **Length:** not the cause. Harder items no longer than the longest training item fail as badly as longer ones (0 of 35 for both sweep models checked).
  - **A third rule line breaks reading before depth can be tested.**
    - **How it was tested:** `experiments/diagnostics/rule_lines.py` builds 300 answerable solve and plan problems at each depth (1 and 2, numbers up to 99, no training, validation or exam instance). It scores each problem twice: as generated, and with all three rules of its profession printed. Only the printed rule lines differ. The instance, task, facts, answer and rule form are the same.
    - **Training prompts** print one or two rule lines, never three. Every harder item prints three, because each profession has three rules.

    | Solve items, same problems | one rule: normal → three lines | two rules: normal → three lines |
    |---|---|---|
    | sweep M (160k, top budget, seed 1) | 68 → 1 of 153 | 58 → 1 of 158 |
    | smoke C (seed 0) | 137 → 6 of 151 | 153 → 25 of 160 |
    | smoke E (seed 0) | 86 → 1 of 151 | 55 → 4 of 160 |

    - **What it shows:** of the 137 one-rule problems smoke C solves normally, 132 turn wrong when the two unused rules are printed. Plan items fall too, less steeply: sweep M goes from 144 to 90 of 147 at one rule, and from 138 to 72 of 142 at two. Smoke M (left out of the table) solves only 3 of 151 even normally, so it says nothing here.
  - So depth itself is **not measured yet**. The harder exam fails first because the prompt is wider than anything in training. An earlier version of this section said harder fails on depth. That was wrong: the three-rule-chain set it rested on always prints three rule lines too. On that set (`deep`, numbers up to 99), every model checked, sweep M included, scores 0 on solve and plan items.
  - **Large numbers** (seen chains, numbers up to 999, solve items): sweep M solves 0 of 158 and smoke E 2 of 161, while smoke C, whose interpreter does the arithmetic, solves 146 of 161.
  - Totals on these sets hide that most task types score near zero even on seen items. On the seen exam, smoke arms M, C and E all score 0 on check items and 1–5 of 23 on unanswerable ones (seed 0). Smoke M scores 0 of 24 on solve items, so its seen score is almost all plan items. That is why the figures above are per task.
  - **Earlier version of this check:** it used separately generated normal and three-line sets, with different problems and task mixes (independent review of PR #5). The paired version replaces it, and its outputs are in `experiments/diagnostics/rule_lines.out.jsonl`.

## Limits

- One learning rate (3e-3) for every size. Larger modules often want a lower rate, so this may favour small ones. A real sweep tunes it per size.
- N counts only the trainable module. The frozen core (153k) is the same in every run. Counted with the core and its 1.5M tokens, the best split at the top budget is about 260k–270k parameters on about 20–21M tokens: 75–80 tokens per parameter.
- At dim 64 the module cannot be made smaller than about 60k, so the two lower budgets have no measured minimum.
- One task family, generated data, and models thousands of times smaller than the full scale. Ratios found at this size do not transfer directly.
- Three seed-1 runs record `git_dirty: true`. During those runs only `train/sweep.py` and `tests/test_sweep.py` had uncommitted edits (the fitting code and the `--budget` option). Neither file is in either fingerprint, and the processes had loaded the driver before the edits.

## What it means for the full-scale plan

The spec's full-scale module has 3M parameters. Chinchilla's ratio would give it about 60M tokens. This sweep says that ratio is too low for this task, so the GPU pilot sweep (Stage 0c) should start its grid around 100–200 tokens per parameter and measure from there, not assume 20. Generated data costs nothing, so the cheap direction is a smaller module on more tokens. A smaller model is also cheaper to run afterwards.

## Review fixes after the runs

The first review of PR #5 found three problems in the driver. None of them touched the 16 runs, and all of the runs still count as current under the new checks.

- The start-score cache key now covers the training and model code (the training fingerprint's files) as well as the evaluation code.
- A point counts as finished only if its result matches the current settings and code and its ledger line exists. A result whose ledger line was lost is planned again, and `run_arm` writes the line without retraining. A result made with other settings or code stops the plan and is left out of the report.
- `train.records.atomic_write_text` writes each call to its own temporary file, so two processes writing the same cache entry cannot break each other.

## How it was run

    python -m train.sweep --list
    python -m train.sweep --seed 0 --jobs 1
    python -m train.sweep --seed 1 --budget 2.16e12 --jobs 1
    python -m train.sweep --report --out runs/sweep_m

Each process needs about 3 GB at its peak. Two side by side were killed twice for lack of memory on this 8 GB machine, so most of the runs ran one at a time. Stopped points resumed from their checkpoints.

The driver calls `train.run.run_arm` unchanged and changes three things for its own process only. It reads the generated configs by scale name. It builds the data once per process. It keeps the untrained arm's scores on disk, because they are the same at every budget of a module size and slow to compute. `tests/test_sweep.py` checks that the cached scoring gives exactly what `train.evaluate.score_run` gives, and that the cache key changes with the module size, seed, core, data and evaluation code.
