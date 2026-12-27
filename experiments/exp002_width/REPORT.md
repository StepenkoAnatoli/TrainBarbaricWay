# EXP-002a result: wider training prompts help partly, and three-rule chains stay at zero

Plan, written before the runs: `PLAN.md`. Measurement: `probe.py`. One line per run: `results.jsonl`. Ledgers: `ledgers/` (copies of `runs/exp002/*/ledger.jsonl`).

12 runs, all at commit `d6da954` with clean trees, CPU only, $0. Each run took about 10–15 minutes with two running side by side, plus about 45 seconds each to score the control sets.

**Note on the plan's motivating figure:** PLAN.md cites arm C at depth 1 going from 47/55 to 2/42. That came from the first, unpaired version of the rule-line check. The paired version (PR #5, `experiments/diagnostics/rule_lines.py`) scores the same problems both ways and gives 137/151 → 6/151 for the same checkpoint. The plan is left as it was written before the runs.

## Verdict under the pre-registered rule

| Arm | Verdict | Why |
|---|---|---|
| C | **inconclusive** | Three-line solve rose in every seed (5–11% → 22–28%) but stayed below half of its own plain solve rate (84–86%), and seed 0's plain solve fell 11 points against its baseline (limit 10). |
| E | **negative** | Three-line solve stayed below 20% in every seed (9–13%). It did rise from 0–2%. |

Because the result is not positive, the plan does not read the deep set as a verdict on depth. It is reported below anyway.

## What changed in training

- **Baseline (`smoke`):** training prompts print 1 rule line (1,675 prompts) or 2 (4,325), never 3.
- **Wide (`smoke_wide`):** 580 prompts print 1, 1,941 print 2, 2,022 print 3 and 1,457 print 4.
- **Everything else is unchanged:** the same problems, answers, validation split and exams, at equal training tokens.
- **Baseline check:** the baseline C seed 0 run reproduces the EXP-001 smoke C seed 0 run exactly (validation 47, seen 55, combo 20).

## Results (control sets of 300 items, solve and plan scored apart, grounded %)

**Arm C**

| Measure | baseline, seeds 0 / 1 / 2 | wide, seeds 0 / 1 / 2 | mean change |
|---|---|---|---|
| plain solve | 95 / 94 / 90 | 84 / 86 / 85 | −8.0 |
| three-line solve | 11 / 5 / 6 | 28 / 28 / 22 | +18.5 |
|   one rule, three lines | 9 / 1 / 2 | 9 / 17 / 12 | +8.8 |
|   two rules, three lines | 13 / 9 / 11 | 45 / 39 / 32 | +27.9 |
| plain plan | 93 / 90 / 91 | 70 / 78 / 81 | −14.6 |
| three-line plan | 36 / 33 / 31 | 53 / 54 / 52 | +20.0 |
| deep (three rules) solve / plan | 0 / 0 / 0, 0 / 0 / 0 | 0 / 0 / 0, 0 / 0 / 0 | 0 |
| big (numbers to 999) solve | 89 / 83 / 87 | 78 / 86 / 79 | −5.6 |
| dev: validation | 47 / 43 / 46 | 41 / 45 / 39 | −3.7 |
| dev: seen | 55 / 52 / 52 | 46 / 43 / 47 | −7.7 |
| dev: combo | 20 / 12 / 31 | 3 / 15 / 17 | −9.3 |
| dev: cross | 13 / 13 / 14 | 14 / 15 / 22 | +3.7 |
| dev: harder | 1 / 0 / 0 | 0 / 0 / 0 | −0.3 |

**Arm E**

| Measure | baseline, seeds 0 / 1 / 2 | wide, seeds 0 / 1 / 2 | mean change |
|---|---|---|---|
| plain solve | 46 / 43 / 35 | 30 / 34 / 27 | −10.8 |
| three-line solve | 2 / 1 / 0 | 11 / 13 / 9 | +10.4 |
|   one rule, three lines | 0 / 1 / 0 | 14 / 12 / 11 | +11.9 |
|   two rules, three lines | 4 / 0 / 0 | 9 / 13 / 8 | +8.9 |
| plain plan | 93 / 93 / 89 | 79 / 86 / 85 | −8.2 |
| three-line plan | 26 / 12 / 12 | 37 / 39 / 34 | +20.0 |
| deep solve / plan | 0 / 0 / 0, 0 / 0 / 0 | 0 / 0 / 0, 0 / 0 / 0 | 0 |
| big solve | 0 / 0 / 0 | 0 / 1 / 1 | +0.4 |
| dev: validation | 34 / 28 / 27 | 29 / 32 / 26 | −0.7 |
| dev: seen | 46 / 39 / 37 | 30 / 45 / 33 | −4.7 |
| dev: combo | 13 / 13 / 8 | 20 / 9 / 22 | +5.7 |
| dev: cross | 16 / 11 / 14 | 15 / 19 / 20 | +4.3 |
| dev: harder | 1 / 0 / 1 | 1 / 1 / 0 | 0 |

## What this says

1. **Decoys help both arms read wider prompts.**
   - Three-line solve rose in all 6 seed pairs and three-line plan in all 6.
   - The rise is real but not enough. Arm C still solves only about a quarter of three-line problems, against about 85% of ordinary ones.
2. **The gain costs ordinary accuracy.**
   - Plain solve fell 8–11 points on average, plain plan 8–15, and the seen development exam 5–8.
   - At equal training tokens the wider prompts mean fewer problems per token. This experiment cannot tell whether the cost comes from the decoys or from seeing fewer problems.
3. **Three-rule chains stay at 0 of 300 in every run, solve and plan alike.**
   - Arm C on wide training now solves 32–45% of two-rule problems printed with three lines, so reading three lines is no longer the whole story.
   - This points to depth as a separate barrier, but the rule did not license that conclusion, so it stays a working hypothesis.
   - Training has no three-rule problem. Every in-profession triple is a harder-exam chain or contains a reserved pair, so adding triples to training would contaminate the harder or combo exam. A training-only profession with its own triples would avoid that, but it is a spec change.
4. **Large numbers:** arm C, whose interpreter does the arithmetic, keeps 78–89% on big. Arm E stays at 0–1% with or without decoys.
5. **Combo moved in opposite directions** (C −9, E +6), with seed spreads of 10–20 points. No conclusion.

## Limits

- **Decoy names:** decoys use training-pool names, while the three-line sets print real rule names. A model could treat a known rule name differently from a pool name, so the two are not the same test.
- **Size:** smoke scale only, two arms, three seeds, 137–163 items per cell.
- **Unconfirmed explanation:** the one-rule, three-line case improved less for C (+9) than the two-rule case (+28). Why is not known.

## Next steps (not started; each needs your go-ahead)

- **Separate the two costs:** rerun wide C with more tokens, so it sees as many problems as the baseline. That shows whether the plain-solve cost is the decoys or the fewer problems. About 1 CPU hour.
- **Test depth directly:** this needs three-rule training problems that cannot leak into the harder exam, for example a training-only profession. That is a spec decision for you.
- **Position encoding (old step 3):** still not useful for the harder exam, since three-rule chains fail even inside the training length. Worth running only once depth gives a non-zero score.
