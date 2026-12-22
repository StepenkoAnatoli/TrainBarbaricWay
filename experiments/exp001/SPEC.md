# EXP-001: Which architecture gains the most verified capability per GPU-hour?

Status: specification only. Nothing in this document has been built or run.
Written: 22 December 2026.
Owner decisions this spec follows: Aidal's own neural parameters trained from scratch, no Kaggle, commercially usable, no full-scale training until an architecture shows a measured advantage.

## 1. The question

At a small, fixed training budget, does any of three proposed architectures solve problems from a profession it never trained on better than one plain model does?

The experiment does not assume a winner. "No architecture helps" is a valid result, and section 9 says what happens then.

## 2. What is compared

Four arms. Three were proposed; the fourth is a control added by this spec.

| Arm | Name | What is trained |
|---|---|---|
| M | Plain model (control) | One module, trained on all worked examples mixed together |
| A | Profession specialists | One module per profession, plus a router that picks a profession |
| B | Ability modules | One module per ability (plan, check, solve), plus a router that picks an ability |
| C | Rules and programs | One module, trained to write a short program that states the rule; an interpreter runs it |

Why the control exists: without M, the experiment can rank A, B and C against each other but cannot show that any of them beats doing nothing special. Every claim of advantage in this spec is measured against M.

What "learning by compression" means here, concretely: arms M, A and B are trained to write out the working step by step. Arm C is trained to write the underlying rule as a small program and let the interpreter apply it. Same problems, different target.

### Held equal across all arms

- The same frozen core model per seed (section 4).
- The same pool of training problems. Only the form of the target answer and the way problems are split between modules differ.
- The same number of trainable parameters outside the core: 3.0M in total per arm (M: 1 × 3.0M, A: 2 × 1.5M, B: 3 × 1.0M, C: 1 × 3.0M). Routers count inside this total.
- The same GPU budget per run, measured in GPU-seconds on one fixed GPU model, within 2%.
- The same tools. Every arm may call `calc(expression)`. Arm C's program language is limited to arithmetic, named values and simple conditions, so it can compute nothing that a sequence of `calc` calls cannot.
- The same briefing text at test time for an unseen profession (section 5).

## 3. Scope

In scope: a go/no-go filter at small scale, in templated English, on generated business tasks.

Out of scope for EXP-001, and deferred to a later stage: Hebrew, natural-language text from the knowledge library, a continuously trainable core, modules that talk through structured interfaces, competitive learning between modules, and volunteer or distributed training.

A win here authorises only the next, larger stage (section 9). It does not authorise full-scale training.

## 4. Models

- Core: a decoder-only transformer of about 8M parameters, trained from random weights. No pretrained checkpoint, tokenizer or embedding from any outside model is loaded. The exact layer sizes are fixed in a config file before Stage 1.
- Tokenizer: word-level with single-digit number tokens, vocabulary built only from this experiment's own generated text.
- Core training data: generated task text and briefings from the two training professions only.
- The core is frozen after its own training. All four arms attach their modules to the same frozen core for a given seed.
- Module form: identical across arms and fixed in the config before Stage 1.

For scale: the existing model in the Aidal repo (`own/`) is a two-layer recurrent network of 1,228,402 parameters that scored 0/30 on multi-digit sums and products outside its practice range (Aidal `own/README.md`, read 22 December 2026). EXP-001 is roughly ten times that size, and gives every arm a calculator so that arithmetic is not what is being tested.

## 5. Tasks and data

All training and exam text is produced by a generator written in this repository. No third-party dataset is used and no outside model writes any training text. That keeps the data commercially clean and the parameters independent.

The Aidal repo's existing `world/` simulator covers public indicators (hunger, health services, water, electricity) rather than business tasks, going by its README. So a small business task generator is new work for this experiment and is Stage 0's main cost in time.

Professions:

| Role | Profession | Example problem |
|---|---|---|
| Training | Bookkeeping | Post transactions and report a closing balance |
| Training | Inventory and delivery | Decide reorder quantities and a delivery order |
| Unseen, exam only | Payroll and staffing | Compute pay and cover shifts under constraints |
| Unseen, exam only | Pricing and quotes | Build a quote that meets a margin |

Each profession has three task types, which are also arm B's abilities:

- Plan: produce ordered steps. The checker executes them.
- Check: given a worked solution, say whether it is right, and if not, which step is wrong.
- Solve: produce a numeric answer.

One in five exam items is unanswerable because a needed value is missing. The correct response is to say so and name what is missing.

Unseen professions:

- At test time every arm receives the same short briefing that states the new profession's rules in text.
- At least 95% of the tokens in unseen-profession items must already appear in training text. A generator test enforces this, so the exam measures applying new rules and not guessing unknown words.

Pool size: fixed after the Stage 0 pilot so that a full-data run makes between one and three passes. A low-data condition uses 10% of that pool.

## 6. Independent evaluation

- Answers are verified by a checker program that computes the exact result. No model grades any answer.
- A second checker, written separately, re-verifies a 5% sample to catch checker bugs. Any disagreement stops the experiment until it is explained.
- Exam items come from random seeds and templates that training never uses.
- Exam files are generated and their hashes written to the ledger before any training starts.
- Settings are tuned only on a validation split of the training professions. Unseen-profession exams are run once per finished model and are never used for tuning.

## 7. Seeds and runs

Five seeds. A seed fixes the core's starting weights, the data order and the modules' starting weights. Arms are compared within a seed, on the same core.

| Block | Runs | Planned GPU-hours each | Planned GPU-hours |
|---|---:|---:|---:|
| Stage 0 pilot and resume test | | | 3.0 |
| Core training | 5 | 2.0 | 10.0 |
| Main comparison: 4 arms × 5 seeds | 20 | 0.5 | 10.0 |
| Low-data condition: 4 arms × 3 seeds | 12 | 0.5 | 6.0 |
| Retention continuation | 20 | 0.05 | 1.0 |
| Evaluation allowance | | | 4.0 |
| Total planned | | | 34.0 |

Hard cap: 40 GPU-hours. These hours are planning figures chosen for this spec, not measurements. The pilot measures real throughput on the chosen GPU, and the run lengths may be recalibrated once, before any arm is compared (section 9, validity gate).

## 8. What is measured

Primary metric, verified capability gained per GPU-hour:

    (score on the unseen-profession exam, averaged over the two unseen professions)
    divided by
    (GPU-hours the arm spent on module and router training)

A frozen core with untrained modules scores about zero, so the score is the gain. Because budgets are equal, the arm with the highest score at the end also has the highest gain per GPU-hour. The metric is also reported at 25%, 50%, 75% and 100% of the budget, to show which arm learns fastest. Core training cost is shared by all arms and reported separately.

Secondary measures, reported for every arm:

| Measure | How |
|---|---|
| Accuracy on training professions | Exact-match score on the seen-profession exam |
| Unfamiliar problems | Seen professions with longer chains and larger values than training |
| Recognising uncertainty | Share of unanswerable items correctly declined; share of answerable items wrongly declined; confident-error rate (wrong answers given without declining) |
| Knowledge retention | After the main run, train 10% longer on inventory only, then re-test bookkeeping. The drop is the forgetting. |
| Training cost | GPU-seconds, from the ledger |
| Inference cost | Tokens generated, parameters active, tool calls and milliseconds per answer, on the same GPU |
| Data efficiency | Score in the 10% low-data condition |

## 9. Success and failure criteria

Fixed here, before any run.

Validity gate, checked first: arm M must score at least 60% on the seen-profession exam in at least 4 of 5 seeds. If it does not, the setup is too hard or too small to show anything, and no arm comparison is read. One recalibration is allowed (model size, pool size, task difficulty, run length), using seen-profession validation data only.

An arm wins against M only if all of these hold:

1. Its unseen-profession score is at least 5.0 points higher than M's on average.
2. It is higher than M in 5 of 5 seeds.
3. Its seen-profession score is no more than 3.0 points below M's.
4. Its confident-error rate is no more than 2.0 points above M's.

If an arm meets 1, 3 and 4 but is higher in only 4 of 5 seeds, the comparison of that arm against M is extended to 10 seeds, and the arm must then be higher in at least 9 of 10. The extension is planned at 16 GPU-hours, making the worst-case total 56.

Honest limit of this rule: five seeds cannot give strong statistical proof. If two arms were truly equal, one would beat the other in 5 of 5 seeds by chance about 3% of the time, and in 9 of 10 or more about 1% of the time. The 5-point margin is there so that a win is also large enough to matter.

Other pre-declared readings:

- Abilities against professions: B is compared with A by the same rule, with A in M's place.
- Compression at this scale: counted as supported only if arm C trained on 10% of the pool scores within 3.0 points of arm M trained on the full pool, on the unseen exam, in 3 of 3 seeds.
- Arm A on an unseen profession has no matching specialist. Its fixed policy is an equal-weight combination of its two specialists. The score of its best single specialist is reported as a diagnostic and does not count toward any decision.

Decisions:

| Result | Action |
|---|---|
| One arm wins | Adopt it for Stage 2: about ten times larger, with natural-language text. Stage 2 needs its own spec and its own budget cap. |
| Several arms win | Take the highest unseen-profession score. If within 2.0 points, take the lower inference cost, then the simpler design. |
| No arm wins | Keep one plain model plus coded tools. Record the negative result. Spend nothing more on architecture until a new written hypothesis exists. |
| Validity gate fails twice | Stop. Report that this task design cannot answer the question at this scale. |

No extra runs are added after results are seen, apart from the 10-seed extension above.

## 10. Checkpointing and resumable training

Rented GPUs can be taken away mid-run, so every run must survive that.

- Save every 10 minutes and on a termination signal.
- A checkpoint holds: module weights, optimiser and schedule state, step count, position in the data, all random-number states, and GPU-seconds used so far.
- Write to a temporary file, then rename, so a kill during saving cannot leave a broken file. Keep the last two.
- Copy checkpoints off the rented machine as they are written.
- GPU-seconds count only time actually spent training, so an interrupted run is not penalised or favoured.
- Resume test, in Stage 0: one run trained for 20 minutes without interruption, and one killed at 10 minutes and resumed. Their final validation losses must agree within 1%. Exact equality is not required, because GPU arithmetic is not guaranteed to repeat bit for bit.

## 11. Run ledger

One line per run in `experiments/exp001/ledger.jsonl`: run id, arm, seed, git commit, config hash, data hash, exam hashes, GPU model, provider, the provider terms URL and the date they were read, GPU-seconds, checkpoint location, and every score.

Every number in the results write-up must cite a run id from this ledger. Anything inferred and not measured is marked as inferred.

## 12. Compute

Kaggle is excluded by owner decision. Figures below were gathered on 22 December 2026 and change often.

| Option | What was found | Fit for EXP-001 |
|---|---|---|
| Rent one RTX 4090 on demand | Median $0.47 per GPU-hour across 19 providers on 4 December 2026; cheapest verified in-stock listing $0.33; listings run up to about $0.89 [1][2] | Recommended. The 40-hour cap costs about $19 at the median and about $36 at the high end. |
| Modal Starter plan | $0 base fee with $30 of compute credit per month [3]. One third-party guide says a payment method is needed to reach $30 [4]. A T4 is reported at $0.59 per hour, so about 50 T4-hours a month [5]. | Possible at no cash cost over one or two months. A T4 is much slower than a 4090, so the run lengths would need recalibrating. |
| Lightning AI free tier | Changed in September 2026 from monthly credits to a one-time grant of up to 30 credits; the advertised free GPU hours were cut again in November; Lightning states it may change grants at any time [6][7][8] | Backup only. Too unstable to plan on. |
| Google Cloud $300 trial | Trial accounts cannot add GPUs to virtual machines [9] | Not usable. |
| Startup credit programmes | Large headline amounts, but they generally need a registered company, and reported grants are often far below the headline | Not needed at this scale. Relevant from Stage 2. |
| A CPU | The existing 1.2M-parameter model needs no GPU | Suitable for building and testing the generator, checker and resume logic before any GPU is rented. This is an inference, not a measurement. |

Commercial use: paid on-demand rental is an ordinary commercial service. For free credits, the terms were not read in full from the providers' own pages for this spec, and this is not legal advice. Before the first run, the owner reads the chosen provider's current terms and records the URL and date in the ledger.

Cash cap for EXP-001, including storage: $50.

All runs that are compared with each other must use the same GPU model.

Sources:

1. https://getdeploying.com/gpus/nvidia-rtx-4090
2. https://www.beam.cloud/blog/rtx-4090-price
3. https://modal.com/pricing
4. https://www.mintlify.com/cheahjs/free-llm-api-resources/providers/trial/modal
5. https://www.morphllm.com/modal-pricing
6. https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-09-21-gpu-rate-card-reprice
7. https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-11-16-free-plan-gpu-hours-storage-cut
8. https://lightning.ai/docs/platform/overview/faq/billing.md
9. https://cloud.google.com/free/docs/free-cloud-features

## 13. Threats to validity

- Scale. A result at 8M parameters may not hold at 1B. This is a filter, not proof.
- Templated English. Real language is far messier. An arm that wins here may lose on natural text.
- The generator defines the truth. Arms learn the generator's rules, not real business. Real-world data is a later stage.
- Hidden leakage. The same person writes training and unseen professions, so shared structure can leak in. The 95% token rule and the separate checker reduce this and do not remove it.
- Five seeds. See section 9.
- Arm A's unseen-profession policy is a design choice. A different policy could change A's score.
- Arm C's program language was designed by hand. If it is too convenient for these tasks, C wins for the wrong reason. The language is fixed before the unseen professions are written.

## 14. Work order

Each step has a check, and the next step starts only when the check passes.

| Stage | Work | Check |
|---|---|---|
| 0a | Task generator and both checkers, on CPU | The two checkers agree on 10,000 generated items; the 95% token test passes |
| 0b | Core and module code, checkpointing, ledger | Resume test in section 10 passes; a ledger line is written for every run |
| 0c | Pilot on the chosen GPU | Throughput measured; run lengths and pool size fixed; exam hashes recorded |
| 1 | Train the five cores | Validation loss recorded per seed in the ledger |
| 2 | Main comparison | Validity gate, then the criteria in section 9 |
| 3 | Low-data and retention runs | Reported with run ids |
| 4 | Results write-up | Every number cites a run id; the decision table in section 9 is applied as written |

## 15. Proposed layout

    experiments/exp001/SPEC.md        this file
    experiments/exp001/config.json    frozen before Stage 1
    experiments/exp001/ledger.jsonl   one line per run
    experiments/exp001/RESULTS.md     written in Stage 4
    tasks/                            generator and checkers
    model/                            core, modules, routers, interpreter
    train/                            training loop, checkpointing
    tests/                            generator, checker and resume tests

## 16. Open decisions for the owner

1. Which compute option in section 12 to use.
2. Whether the two unseen professions are the right ones, or whether others matter more to Aidal's business use.
3. Whether tools written by people or by coding agents count as part of Aidal under the "own model" rule. EXP-001 assumes they do, since only the neural parameters must be independently trained.
