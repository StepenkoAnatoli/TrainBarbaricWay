# Arm M learning from the checkers (`cpu_m1_rl`): plan only

A plan, not a run. The owner approved "a plan for learning from the checkers" as a draft PR on 2026-12-30. No code is
written and nothing is trained until the owner approves this plan. CPU only, $0, no GPU.

## Why, and why now

PR #12 (`docs/feed-suggestions-2026-12-30.md`, branch `feed-suggestions-2026-12-30`) proposes, from two feed items:
RL "only once format accuracy reaches roughly 30–40%", and "reinforcement from executable tests and the existing dual
checkers, with no teacher model". **Those items' own claims are not verified here.** Nothing below relies on them.

Arm M now passes that starting point on renamed items. `experiments/arm_m_bind/REPORT.md` (branch `exp-arm-m-bind`,
PR #10), seed 0 / seed 1:
- `val_poolnames` training-shaped solve: **163 / 123 of 319** (51.1 / 38.6%);
- the validity gate fails (val 28.4 / 16.9 against 60);
- the printed operator is written 0 times on the 136 flip items; never-trained shapes are solved 0 of 329.

**"Format accuracy" does not map onto this repo.** Here a well-formed answer earns nothing unless it is grounded
(SPEC section 6). The nearest measure of "the model can already earn reward" is grounded solve. So the entry condition
uses grounded solve, plus a direct measure of reward signal (E3).

**Hypothesis.** Supervised training is teacher-forced. Arm M's remaining first errors on `val_poolnames` are spread out
(REPORT.md, seed 0 / seed 1): wrong number 46 / 68, step name 28 / 36, formula 26 / 38, step count 36 / 36. Rewarding whole answers
the model samples itself, prefixes and bind choices included, may fix errors that teacher forcing never shows it.

**What it cannot do.** Every training item prints exactly its template's rules. No reward from these checkers can
favour a flipped operator or a new shape, because no training prompt has one. Those two stay predictions of 0.

## Start, fixed in advance

- **Checkpoint.** Whichever arm M run the owner picks after #11 (`cpu_m1_fresh`) reports: expected `cpu_m1_bind` or
  `cpu_m1_fresh`. It is identified by its ledger `checkpoint_sha`, checked by state hash on load, with its core.
- **E1.** The pick is written into the config before any RL code runs.
- **E2.** `val_poolnames` training-shaped solve ≥ 30% (≥ 96 of 319) on both seeds, by `diagnose.py`. `cpu_m1_bind`
  meets it.
- **E3, signal check, no training.** With the settings below, sample the first 64 steps' prompts (512). Required:
  - at least 20% of prompt groups hold both a rewarded and an unrewarded sample;
  - zero checker disagreements;
  - **gradient-norm ratio (added 2026-12-31, before any run):** log the global gradient norm of `L_sup` and of
    `w_pg · L_pg` separately (trainable parameters, before clipping) on the E3 sample and on every training step.
    The median over steps of `‖∇(w_pg · L_pg)‖ / ‖∇L_sup‖` must be at least **0.10**. Below that the run is
    declared **uninformative** (reward signal drowned by normalisation), not a dead end, and the `R − S < 10`
    reading below does not apply.

  If E3 fails on mixed groups or disagreements, no RL run starts. That is reported as a dead end of this design.
  If E3 fails only on the gradient-norm ratio, no run starts either, but the reading is uninformative, above.

## Reward: the repo's checkers only

- Each sampled output is back-translated to the item's original names (`diagnose.py` `recover_mapping` and
  `back_translate`, composed with the fresh-name mapping). `tasks/check2.py` looks rules up by original name.
- `check1.grade` and `check2.grade` are run on **every** sample, not 5%.
- **Reward 1** if both return the same five-tuple with grounded true; **0** if both agree it is not grounded.
- **A disagreement** earns 0, is saved with its output, and stops the run at the next checkpoint (SPEC section 6: any
  disagreement stops the experiment until it is explained).
- **Check pairs** are drawn whole. Sample j of one twin is paired with sample j of the other. Both earn 1 only if both
  are grounded, as pair scoring does.
- No teacher model, no outside model output, no data from outside the repo. The sampled text is the arm's own, on
  prompts from `tasks/gen.py`, graded by the calc tool, the interpreter and the two checkers.

## Data and leakage

- **Prompts:** from `data.train` only, the module's own training pool, in its natural task mix. Every draw gets fresh
  training-pool names (`common.freshly_named`, own stream), in every arm. A memorised name set gives near-constant
  reward and says nothing about reading rules (`train_random` fit is 385 / 378 of 500, REPORT.md).
- **Never sampled:** `val`, `val_poolnames`, every `dev_*` split. Validation is used only for loss logs and final
  scoring, never for choosing a checkpoint or a setting.
- **Never built:** the final exams. Every `cpu_m1*` config has `final_commitment: null`, and no RL code calls
  `gen.build_final`.
- **The leakage tests in `tests/test_tasks.py` still hold,** unchanged, because the splits are unchanged. New tests
  below cover what RL adds.

## Method, every setting fixed now

- **Per step:** P = 8 prompts drawn by `random.Random(f"{seed}/rl/{step}")`. A check pair enters whole; a pair that
  would exceed 8 is skipped.
- **Sampling:** k = 8 samples per prompt, temperature 1.0, no top-k.
  - The bind head's choice is sampled from its softmax and counts as an action.
  - Copied values and tool replies carry no log-probability.
  - Torch generator seeded from `{seed}/rl/{step}/sample`.
  - `max_new` 110, as scoring. An output without `<eos>` earns 0.
- **Advantage:** r minus the mean r of that prompt's k samples. No division by the spread.
- **Loss:** L = L_sup + w_pg · L_pg, with the normalisation and weight registered here before any run
  (amended 2026-12-31; audit arithmetic below).
  - **L_sup:** the supervised loss on the gold answers of the same 8 prompts, with the bind loss at weight 1.0, exactly
    as the start was trained. As coded (`train/run.py`), that is mean LM loss per supervised token plus mean bind
    loss per operand.
  - **Why the original L_pg was drowned:** as first written, `L_pg` was `−Σ A·log π` divided by all choices in the
    step (8 prompts × 8 samples × T_c choices), weight 1.0. Per-token coefficient ratio against the supervised LM
    term is `|A| / k = |A| / 8` (supervised denominator 8 × T_sup; `cpu_m1_bind` seed 0: 8,344,670 supervised
    tokens / (14,118 × 32) = 18.47 per example, so 147.8 supervised tokens per step against about 1,182 sampled
    choices). Mean `|A|` in a mixed group is `2p(1−p) ≤ 0.5`. Unmixed groups (A = 0) still counted in the
    denominator, so at the E3 floor of 20% mixed groups the aggregate PG scale was about 1/40 of supervised
    before `|A|`, at most 1/80 with it. Adam rescales the total, not the ratio. A dead-end reading under that
    weighting could mean drowned signal, not no signal.
  - **L_pg, registered form:** normalised per sample and over signal-bearing samples only:
    `L_pg = −(1/N_sig) Σ_{samples in mixed groups} (1/T_c,sample) Σ_choices A·log π`, where `N_sig` is the number
    of samples in mixed groups that step. Unmixed groups contribute neither numerator nor denominator. A step with
    no mixed group has `L_pg = 0` and is logged as such.
  - **Weight:** `w_pg = k = 8`, cancelling the sample-count factor: a signal-bearing PG token's coefficient is
    `8·|A| / (64·T_c) = |A| / (8·T_c)`, equal to a supervised token's `1 / (8·T_sup)` before `|A|` when
    `T_c = T_sup`. Excluding unmixed groups makes aggregate PG scale roughly invariant to mixed-group prevalence;
    the cost is higher variance when few groups are mixed, made visible by the E3 gradient-norm log.
  - **Logging:** `L_sup`, `L_pg`, `‖∇L_sup‖` and `‖∇(w_pg · L_pg)‖` are logged separately every step, never as
    one combined number.
  - So **R is S plus the reward term, nothing else.** The supervised term is the anchor; no KL term.
- **Optimiser:** the start's AdamW state, continued. Constant LR 1e-4, the LR the start ended at (`lr` 1e-3 ×
  `min_lr_frac` 0.1). Clip 1.0 and weight decay 0.01, as configured.
- **Length:** 1,500 steps, i.e. 12,000 prompt draws and 96,000 samples. The final weights are scored; nothing is
  selected.
- Seeds 0 and 1, one thread each, `torch.use_deterministic_algorithms(True)`.
- No other setting (k, temperature, LR, weights, steps) is tried after results are seen.

## Arms

| arm | what | budget |
|---|---|---|
| **R** | L_sup + w_pg · L_pg (w_pg = 8) | 1,500 steps |
| **S** (primary control) | L_sup only, same prompts, names, order and optimiser | 1,500 steps: equal examples and steps |
| **S_wall** (exploratory) | as S | R's measured training seconds on that seed |
| Base | the start, unchanged | none |

Each arm reports: examples, steps, supervised tokens, sampled tokens, policy-gradient tokens, total tokens processed,
wall time, and checker disagreements.

## Criteria, fixed now (each on both seeds)

| | measure (tool) | criterion |
|---|---|---|
| **R1** (primary) | `val_poolnames` training-shaped solve, of 319 (`diagnose.py`) | R ≥ S + 32 (10 points) |
| **R2** | `dev_renamed` training-shaped solve, of 326 (`diagnose.py`) | R ≥ S + 33 (10 points) |
| **R3** | fact-operand accuracy, teacher-forced, `val_poolnames` (`probes.py`) | R ≥ S − 2.0 points |
| prediction | flip probe, printed operator written (`probes.py`, 136 items) | 0 |
| prediction | never-trained shapes solved, of 329 (`diagnose.py`) | 0 |
| reported | validity gate, val recorded score ≥ 60 | expected to fail |

**Guards.** R counts as a win only if all of these hold:
- val recorded score ≥ S − 3.0 (SPEC section 9, condition 3);
- val confident-error rate ≤ S + 2.0 (condition 4);
- mean tokens per answer on val within ±20% of S;
- malformed and wrong-format outputs on `val_poolnames` ≤ S + 16 (5 points);
- zero checker disagreements.

A flip or new-shape count of 5 or more is examined, output by output, before it is believed.

## Reading, fixed now

| outcome (both seeds) | reading | next (owner's decision) |
|---|---|---|
| R1, R2, R3, guards hold | checker reward adds what more supervised examples do not | R against S_wall decides whether it is worth its CPU cost |
| R1, R2, not R3 | solve rose while binding fell | first-error table examined before any reading |
| R1, not R2 | sharper on pool names, does not carry to held-out names | name-embedding work, not more RL |
| R1, a guard fails | suspected reward hacking or drift | outputs inspected; not counted as a win |
| R − S from 10 to 31 items on `val_poolnames` | a gain below the bar | reported; not a win |
| R − S < 10 items on `val_poolnames` | **dead end:** RL from these checkers on this pool adds nothing at this scale | negative result recorded |
| E3 fails | **dead end** before training: the pool gives no signal | as above |
| gradient-norm ratio < 0.10 (E3) | **uninformative:** reward signal drowned by normalisation; not a dead end | weighting revisited in a new plan; `R − S < 10` reading does not apply |
| seeds disagree | inconclusive | no third seed without approval |

After a dead end, no other RL variant is tried without a new written hypothesis.

**R against S_wall** is exploratory. If R beats S but not S_wall, RL helps per example but not per CPU-second. That is
not enough to move it to Aidal.

## Cost: my estimate, not measured

From `cpu_m1_bind` seed 0's result file: greedy decoding 84.8 ms per val answer; module training 6,415.9 s for 14,118
steps, 0.45 s per step of 32.

| item | estimate |
|---|---|
| one R step (64 samples about 5.4 s, gradient pass about 0.9 s, L_sup about 0.2 s) | about 6.5 s |
| R | 1,500 steps, about 2.7 h per seed |
| S | under 0.2 h |
| S_wall | about 2.7 h |
| E3 | about 0.1 h |
| scoring | about 1.5 h per arm (`arm_m_bind/PLAN.md`) |
| diagnosis and probes | about 1.5 h per arm |
| total | about 29 core-hours for both seeds |
| wall time | about 8 h with six single-thread jobs in parallel |

No GPU, $0. **No run starts until the owner approves this plan.**

## Code that would change (not written)

- **`train/rl.py`** (new): a sampling decoder; `reward`, `group_advantages` and the pair reward; the R, S and S_wall
  step functions; `run_rl`, through `run.train_loop` for checkpoints, resume and the ledger. The decoder copies
  `evaluate.generate`'s tool and bind-copy logic rather than editing it, so `EVAL_FILES` and every recorded evaluation
  fingerprint stay unchanged.
- **`train/names.py`** (new): `recover_mapping` and `back_translate`, moved from `diagnose.py`, which imports them.
- **`train/common.py`**: untouched, so `TRAIN_FILES` and every earlier training fingerprint are too. The RL
  fingerprint is built in `rl.py` from the RL files, the RL settings and the start's `checkpoint_sha`.
- **`experiments/exp001/config.json`**: `cpu_m1_rl` and `tiny_rl`, one line each.
- **`diagnose.py` and `probes.py`**: a `--checkpoint` option. They load arm M by `run_tag` today, and #10 showed that
  a loader gap stops them.

## Tests that would guard it

- **Leakage:** every RL prompt's `canonical` instance is a training instance and in no other split; `gen.build_final`
  raises if called during an RL run; no validation or dev item reaches the sampler.
- **Checker agreement:**
  - every gold answer of every training style, freshly renamed, earns reward 1 from both checkers;
  - every output in `tests/test_tasks.py`'s damaged, shortcut and constant sets earns 0 from both;
  - back-translation round-trips.
- **Decoder:** at temperature 0 it equals `evaluate.generate` token for token on smoke splits; recomputed
  log-probabilities match those at sampling time within 1e-5.
- **Fairness:** R with the L_pg weight set to 0 ends with the same weights as S, by state hash.
- **Reproducibility:** two `tiny_rl` runs with one seed give the same state hash.
- **Resume:** a run killed mid-way and resumed equals an uninterrupted one, by state hash.

## Risks

- **Checker gaps.**
  - Grounding accepts any input written as its digits. A value copied from another fact that happens to be equal
    passes; it is still correct arithmetic.
  - `check1` grounds against template formulas, `check2` against printed rules. On training items these coincide, so
    RL rewards the template form only.
  - Sampling hunts for any output both checkers wrongly accept. Hence both checkers on every sample, and the stop on
    disagreement.
- **Collapse.** If greedy fit is already high on fresh-named training items, most groups give zero advantage. E3
  measures this before any training.
- **Mode and length drift:** held by the length, malformed and val guards and the supervised anchor.
- **Not verified:**
  - the feed items' claims;
  - whether the README rule "data generated by code in this repository" covers the arm's own sampled outputs. This
    plan reads it as covered; the owner decides.
