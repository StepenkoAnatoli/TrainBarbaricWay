# EXP-001: Which architecture gains the most verified capability per GPU-hour?

Status: CPU prototype built and run at smoke scale (see `SMOKE.md`, report v10). No GPU run has been made or approved. Sections 1–16 are the original specification; section 20 changes it, and where they differ, section 20 is current.
Written: 22 December 2026. Revision 15, 23 December 2026 (changes listed in section 17; the redesign is section 20).
Owner decisions this spec follows: Aidal's own neural parameters trained from scratch, no Kaggle, commercially usable, no full-scale training until an architecture shows a measured advantage. TrainBarbaricWay is the experimental repository; only methods proven here move into Aidal.

## 1. The question

At a small, fixed training budget, does any of three proposed architectures solve problems from a profession it never trained on better than one plain model does?

The experiment does not assume a winner. "No architecture helps" is a valid result, and section 9 says what happens then.

## 2. What is compared

Five arms. Three were proposed; two are controls. Revision 14 adds a sixth, arm E, a plain end-to-end model trained from scratch (section 20.5).

| Arm | Name | What is trained |
|---|---|---|
| M | Plain model (control) | One module, trained on all worked examples mixed together |
| T | Plain model with the interpreter (tool-matched control) | One module, trained to write each problem's own calculation, with its actual numbers, as interpreter statements. No general rule is written. |
| A | Profession specialists | One module per profession, plus a router that picks a profession |
| B | Ability modules | One module per ability (plan, check, solve), plus a router that picks an ability |
| C | Rules and programs | One module, trained to write the general rule as a short program with named values; the interpreter runs it |

Why M exists: without it, the experiment can rank the proposals against each other but cannot show that any of them beats doing nothing special.

Why T exists: arm C differs from M in two ways at once. It writes rules, and it has an interpreter. T has the same interpreter but writes no rules. So C against T measures rule-writing alone, and T against M measures what the interpreter alone is worth.

What "learning by compression" means here, concretely: arms M, A and B write out the working step by step. Arm T writes this one problem's calculation for the interpreter. Arm C writes the underlying rule once, in a form that would work for any problem of that kind.

### Held equal across all arms

- The same frozen core model per seed (section 4).
- The same pool of training problems. Only the form of the target answer and the way problems are split between modules differ.
- The same number of trainable parameters outside the core: 3.0M in total per arm (M, T and C: 1 × 3.0M; A: 2 × 1.5M; B: 3 × 1.0M). Routers count inside this total.
- The same compute budget per run, measured in estimated training operations on the padded batches actually processed, including attention and the router, within 2% (formula stored with each run). Arms A and B run one module per example, so at equal compute they process more training tokens than M, T and C. A second set of runs at equal training tokens is reported beside it as exploratory (section 9). GPU-seconds are recorded for every run on one fixed GPU model, and the primary metric divides by them. The estimate is an approximation: in the GPU pilot, if measured seconds per run differ by more than 10% between arms at equal estimated operations, the budgets are recalibrated on measured time before any comparison.
- Every arm may call `calc(expression)`. Arms T and C use the same interpreter, limited to arithmetic, named values and simple conditions. It can compute nothing that a sequence of `calc` calls cannot.
- The same briefing text at test time for an unseen profession (section 5).

## 3. Scope

In scope: a go/no-go filter at small scale, in templated English, on generated business tasks.

Out of scope for EXP-001, and deferred to a later stage: Hebrew, natural-language text from the knowledge library, a continuously trainable core, modules that talk through structured interfaces, competitive learning between modules, and volunteer or distributed training.

A win here authorises only the next, larger stage (section 9). It does not authorise full-scale training.

## 4. Models

- Core: a decoder-only transformer of about 8M parameters, trained from random weights. No pretrained checkpoint, tokenizer or embedding from any outside model is loaded. The exact layer sizes are fixed in a config file before Stage 1.
- Tokenizer: word-level with single-digit number tokens, vocabulary built only from this experiment's own generated text.
- Core training data: generated task text and briefings from the two training professions only.
- The core is frozen after its own training. All arms attach their modules to the same frozen core for a given seed.
- Module form: identical across arms and fixed in the config before Stage 1.

For scale: the existing model in the Aidal repo (`own/`) is a two-layer recurrent network of 1,228,402 parameters that scored 0/30 on multi-digit sums and products outside its practice range (Aidal `own/README.md`, read 22 December 2026). EXP-001 is roughly ten times that size, and gives every arm a calculator so that arithmetic is not what is being tested.

## 5. Tasks and data

All training and exam text is produced by a generator written in this repository. No third-party dataset is used and no outside model writes any training text. That keeps the data commercially clean and the parameters independent. Tools and generator code may be written by people or by coding agents (owner decision, section 16).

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

Exams, all held out from training:

| Exam | What is new to the model |
|---|---|
| Seen professions | New problems only |
| Harder problems | Longer chains and larger values than training |
| New rule combinations | Each rule was trained, but this ordered composition never appeared in training |
| Cross-profession challenges | One problem needs bookkeeping and inventory rules together |
| Unseen professions | The whole profession, introduced only by a briefing |

The generator holds a list of ordered rule pairs (A, B) reserved for the combination exam. Reserved means:

- No training prompt composes A into B, either as the chain to solve or as rule text in which B's formula reads A.
- No distractor rule ever brings A and B into the same training prompt.
- The reverse composition, B into A, is allowed in training. So A and B can appear in one training prompt that way, and the combination exam tests a new order of known rules, not rules never seen together. Banning both orders would leave no three-rule chains for the harder exam.

Tests check all three against the full prompt text, not only the chain.

Two items are the same problem instance if they apply the same rules to the same input values. Task type, the proposed value of a check item, which input is withheld, fact order, rule order and irrelevant facts do not count. So a solve item and a check item on the same rules and values are one instance. No instance is shared between training, validation and any exam.

Four of the six unseen-profession rules compute exactly what a training rule computes, under new names (payroll pay and pricing order match inventory cost, payroll crew matches inventory trips, pricing rebate matches bookkeeping vat). Two (overtime and quote) have structures no training rule has. Every unseen item is tagged renamed or novel by its rules, and the two groups are reported separately. A test proves the four twins compute the same thing.

Unseen professions:

- At test time every arm receives the same short briefing that states the new profession's rules in text.
- At least 95% of the tokens in unseen-profession items must already appear in training text. A generator test enforces this, so the exam measures applying new rules and not guessing unknown words.

Pool size: fixed after the Stage 0 pilot so that a full-data run makes between one and three passes. A low-data condition uses 10% of that pool for module training only. The vocabulary and the core are built from the full pool in both conditions, so the low-data condition measures module-level data efficiency, not whole-model data efficiency.

## 6. Independent evaluation

- Answers are verified by a checker program that computes the exact result. No model grades any answer.
- Three scores per item, each including the one before:
  - Answer correct: the final answer matches.
  - Consistent: the arithmetic shown checks out. Every calculation in a worked answer equals its expression and the answer is the last result; for a check item the last step is a comparison whose result is 0 or 1. A program must run.
  - Grounded: the reasoning follows the problem's own rules. There is exactly one step per rule to apply, in order, named after the rule, and each step's expression is that rule's formula with every input written either as its name or as its value. For a check item, the comparison is the last result against the proposed value. A decline or a plan has no reasoning to check, so for those grounded means correct.
- Grounded is the score used everywhere in this spec ("verified" in earlier revisions); the other two are reported beside it. A correct constant such as `run : out 4 2 end`, or a calculation that reaches the answer without using the rules, is correct but not grounded.
- Grounded is strict on purpose: an equivalent but rearranged formula (inputs in another order, say) is not grounded. The training targets use the stated form, so every arm is taught the form it is graded on.
- Outputs must follow a declared grammar exactly (`missing NAME`, `plan : NAME then NAME`, `run : PROGRAM end`, `work : STEPS ; answer VALUE`) and end with the end-of-output token. An output that never ends, or any malformed step, scores zero.
- One list of reserved words (`if else out end run calc missing plan then work answer is ok wrong`) that can never be names. A name is lowercase letters only. Both checkers hold this list separately, and a test checks they match.
- One arithmetic range for both checkers and the tools: every number, written or computed, lies within plus or minus 10^12, or the expression is an error.
- A second checker, written separately, re-verifies a 5% sample to catch checker bugs. Any disagreement stops the experiment until it is explained.
- Exam items come from random seeds and templates that training never uses.
- The development exams are generated with the training data, and their hashes are in every run's ledger record. The final exams are not generated at all until the validity gate has passed, and they cannot be generated without a secret that only the owner holds, outside the repository. They are drawn from a random stream keyed by that secret, so without it no code, person or agent can produce them, and a wrong secret gives unrelated exams. Before any training, the owner creates the secret (`python -m train.exam --make-secret PATH`) and puts only its SHA-256 hash in the config as `final_commitment`. The config is part of every run's fingerprint, so the final exams are fixed before training without being revealed. Their content hashes are recorded in the exam ledger when they are first generated. The generator function itself (`build_final` in `tasks/gen.py`) is not a permission check: anyone can call it with a secret of their own and get a set of final-style exams, but never the committed ones. The committed final exams are only those drawn from the secret whose hash is in the config, and only the exam command checks that.
- Every exam exists twice: a development copy and a final copy, drawn separately and sharing no problem instance. Training, diagnosis and the GPU pilot use only the validation split and the development copies. The final copies are sealed: the training data loader never builds them, and only a separate command builds and opens them, after the validity gate (section 9) has passed. Their starting scores are measured at that point by rebuilding each arm's untrained starting weights.
- Settings are tuned only on the validation split. The development exams are for checking that the pipeline works and are never used to choose between arms. The final exams are run once per finished model and are never used for tuning or redesign.

## 7. Seeds, runs and budget

Ten seeds for the main comparison. A seed fixes the core's starting weights, the data order and the modules' starting weights. Arms are compared within a seed, on the same core.

| Block | Runs | Planned GPU-hours each | Planned GPU-hours |
|---|---:|---:|---:|
| Stage 0 pilot and resume test | | | 3.0 |
| Core training | 10 | 1.5 | 15.0 |
| Main comparison: 5 arms × 10 seeds | 50 | 0.4 | 20.0 |
| Low-data condition: 5 arms × 3 seeds | 15 | 0.4 | 6.0 |
| Retention continuation | 50 | 0.04 | 2.0 |
| Evaluation allowance | | | 5.0 |
| Total planned | | | 51.0 |

One hard cap: 60 GPU-hours on the pilot GPU, covering everything in EXP-001. There is no extension beyond it. If the cap is reached, the experiment stops and reports what it has.

These hours are planning figures chosen for this spec, not measurements. The pilot measures real throughput on the chosen GPU and fixes the run lengths once, before any arm is compared. If the chosen GPU cannot reach the validity gate (section 9) inside these run lengths, the model is made smaller. The cap is not raised.

## 8. What is measured

Primary metric, verified capability gained per GPU-hour, using the grounded score (section 6) on the final exams:

    (final score on the unseen-profession exam − starting score on the same exam)
    divided by
    (GPU-hours the arm spent on module and router training)

The unseen-profession score is the average over the two unseen professions. The starting score is measured, not assumed: before any module training, each arm's untrained modules are attached to the frozen core and run through every exam. It will not be zero. A model that declines every question already gets the unanswerable fifth right.

Two numbers are reported for every arm and seed, and they are not the same thing:

- Gain per GPU-hour, as defined above. This decides the winner (section 9).
- Final score on each exam. This is what a user of the model would experience. It is always reported beside the gain, and it is used for the two guard conditions in section 9, but it does not decide the winner.

They can disagree, because arms can start from different scores. If the arm with the best gain is not the arm with the best final score, the write-up must say so in its first paragraph.

The metric is reported at 25%, 50%, 75% and 100% of the budget, to show which arm learns fastest. Core training cost is shared by all arms and reported separately.

Secondary measures, reported for every arm with a confidence interval:

| Measure | How |
|---|---|
| Accuracy on training professions | Exact-match score on the seen-profession exam |
| Harder problems | Score on the harder-problems exam |
| New rule combinations | Score on the combination exam |
| Cross-profession challenges | Score on the cross-profession exam |
| Recognising uncertainty | Share of unanswerable items correctly declined; share of answerable items wrongly declined; confident-error rate (wrong answers given without declining) |
| Knowledge retention | After the main run, train 10% longer on inventory only, then re-test bookkeeping. The drop is the forgetting. |
| Renamed against novel rules | Unseen-exam score separately for items whose rules are renamed training rules and items with a structure no training rule has |
| By task type | Every exam scored separately for solve, check, plan and unanswerable items. Plan targets are identical across arms, so plan items cannot show an advantage for rule-writing. |
| Answer-only score | Final answer correct, without verifying the reasoning |
| Inference cost | Tokens generated, parameters active, tool calls and milliseconds per answer, on the same GPU |
| Data efficiency | Score in the 10% low-data condition |

Training efficiency, recorded for every run:

- Training tokens processed, padded tokens processed, and supervised tokens (the tokens the loss is computed on). Supervised tokens differ between answer styles, so this shows how much supervision each arm receives. Tool replies are never supervised, but a later token that repeats a tool result (the next step's input, or the final answer) is: the model is taught to copy tool results.
- Estimated floating-point operations, computed from the model config and the token count. This is an estimate, and the formula used is stored with the results.
- GPU-seconds and GPU model.
- Actual money: the provider's billed amount for the run, split into free credit used and cash paid, plus storage.

## 9. Success and failure criteria

Fixed here, before any run.

Validity gate, checked first, on validation data only, over exactly the seeds listed in the config (`seeds`, fixed before training), and decided on scores measured again from the saved models rather than on any recorded number. Before measuring, the run folder is inventoried: anything not produced by the training command for a listed seed, such as a copied seed folder, an unfinished run or a stray file, stops the gate, every listed seed must have all five arms, and every checkpoint's weights must hash to the value recorded in its result: arm M must score at least 60% on the seen-profession validation split in at least 8 of 10 seeds. The validation split is separate from every exam. No exam is run for any arm until the gate has passed, so a failed gate cannot leak exam results into a recalibration. If the gate fails, the setup is too hard or too small to show anything. One recalibration is allowed (model size, pool size, task difficulty, run length), judged on the same validation split, and all runs are then repeated from the start.

### The six pre-declared comparisons

All on the unseen-profession exam, in the equal-compute runs, as the difference in gain per GPU-hour within each seed. For the 5-point margin, each arm's gain per GPU-hour is multiplied by the nominal budget of one run, which gives its gain in points at equal budget:

1. A against M
2. B against M
3. C against M
4. B against A (abilities against professions)
5. C against T (rule-writing against the interpreter alone)
6. T against M (the interpreter alone against the plain model)

Because six comparisons are made, each uses a 99.17% confidence interval (0.05 divided by six on the error side), which keeps the chance of any false win across the family at no more than about 5%. The interval is computed over the ten per-seed differences, with a bootstrap interval reported beside it as a check. Plain 95% intervals and the count of seeds won are reported too, for reading only.

One arm beats another only if all of these hold:

1. The average difference is at least 5.0 points.
2. The lower end of the 99.17% interval is above zero.
3. Its seen-profession score is no more than 3.0 points lower on average.
4. Its confident-error rate is no more than 2.0 points higher on average.

Honest limits: ten seeds is still a small sample, and the interval assumes the per-seed differences are roughly bell-shaped. The 5-point margin is there so that a win is also large enough to matter. Everything outside these six comparisons, including the equal-token runs, every secondary measure and the low-data condition, is exploratory: it is reported with intervals and can suggest the next experiment, but it cannot declare a winner.

Other fixed rules:

- Arms A and B combine their modules at test time by the router's weights, computed from the prompt alone. The same policy is used on every exam. The exam's name, the profession and the task type are never given to the router, because a user would not supply them. An unfamiliar profession therefore gets whatever mixture the router produces for it; nothing tells the arm the profession is new.
- Compression at low data: arm C at 10% of the pool is compared with arm M at the full pool on three seeds. This is exploratory and is reported as a difference with its range.

Decisions:

| Result | Action |
|---|---|
| C beats M and C beats T | Rule-writing is supported. Adopt C for Stage 2. |
| C beats M but does not beat T, and T beats M | The interpreter helps; rule-writing is not shown to. Adopt the plain model with the interpreter (T) for Stage 2. |
| C beats M but does not beat T, and T does not beat M | Adopt C for Stage 2, and state that the experiment could not separate rule-writing from the interpreter. T is never adopted without beating M. |
| T beats M and C does not | Adopt T for Stage 2. |
| A or B beats M | Adopt it for Stage 2. If both do, comparison 4 decides; if that is not a win either way, take the lower inference cost. |
| Several of the above | Take the highest unseen-profession score. If within 2.0 points, take the lower inference cost, then the simpler design. |
| Nothing beats M | Keep one plain model plus coded tools. Record the negative result. Spend nothing more on architecture until a new written hypothesis exists. |
| Validity gate fails twice | Stop. Report that this task design cannot answer the question at this scale. |

Stage 2 means about ten times larger, with natural-language text. It needs its own spec and its own budget cap.

No runs are added after results are seen.

## 10. Checkpointing and resumable training

Rented GPUs can be taken away mid-run, so every run must survive that.

- Save every 10 minutes and on a termination signal.
- A checkpoint holds: module weights, optimiser and schedule state, step count, position in the data, all random-number states, and GPU-seconds used so far.
- Every checkpoint, finished core, starting-score file and result file carries a fingerprint of the configuration, the data and vocabulary hashes, the seed, the arm and a hash of the contents of every source file that can change training or grading. A file whose fingerprint does not match the current run is refused, never resumed. An uncommitted edit changes the hash, so it is refused too. The git commit and whether the tree was clean are recorded beside it.
- Write to a temporary file, then rename, so a kill during saving cannot leave a broken file. This applies to checkpoints, the finished core and every result file. Keep the last two checkpoints; if the newest cannot be read, resume from the previous one.
- Copy checkpoints off the rented machine as they are written.
- GPU-seconds count only time actually spent training, so an interrupted run is not penalised or favoured.
- Resume test, in Stage 0: one run trained for 20 minutes without interruption, and one killed at 10 minutes and resumed. Their final validation losses must agree within 1%. Exact equality is not required, because GPU arithmetic is not guaranteed to repeat bit for bit.

## 11. Run ledger

One line per run in `experiments/exp001/ledger.jsonl`, written once per run id and fingerprint. If a run is killed after its result is saved but before its ledger line is written, running the same command again adds the missing line, and never a second copy. Final-exam results go to a separate exam ledger the same way. Ledger writes are locked between processes on one machine, on a local filesystem (Linux or macOS). This is not a guarantee across machines sharing a network filesystem, so each experiment's ledger stays on the machine that runs it. A record counts once its line ends; a last line that lost only its newline is kept, and a half-written one is set aside in a separate file and rebuilt from its run's result file. Each line holds: run id, arm, seed, git commit, config hash, data hash, exam hashes, GPU model, provider, the provider terms URL and the date they were read, training tokens, estimated operations, GPU-seconds, billed amount (free credit and cash separately), checkpoint location, starting scores and final scores on every exam.

Every number in the results write-up must cite a run id from this ledger. Anything inferred and not measured is marked as inferred.

## 12. Compute

Owner decisions: CPU for development. Modal first for GPU runs, subject to its terms. Paid GPUs only with the owner's approval. No Kaggle.

Figures below were gathered on 22 December 2026 and change often.

| Option | What was found | Role in EXP-001 |
|---|---|---|
| A CPU | The existing 1.2M-parameter Aidal model needs no GPU | All of Stage 0a and 0b: generator, checkers, model code, resume logic. This is an inference, not a measurement. |
| Modal Starter plan | $0 base fee with $30 of compute credit per month [3]. One third-party guide says the credit is $5 a month until a payment method is added [4]. A T4 is reported at $0.59 per hour [5]. | First choice for GPU runs. At that T4 price the 60-hour cap is about $35, so the experiment spans two calendar months of credit unless the owner approves a few dollars of paid use. |
| Rent one RTX 4090 on demand | Median $0.47 per GPU-hour across 19 providers on 4 December 2026; cheapest verified in-stock listing $0.33; listings run up to about $0.89 [1][2] | Only with owner approval. The 60-hour cap would cost about $28 at the median. |
| Lightning AI free tier | Changed in September 2026 from monthly credits to a one-time grant of up to 30 credits; the advertised free GPU hours were cut again in November; Lightning states it may change grants at any time [6][7][8] | Backup only. Too unstable to plan on. |
| Google Cloud $300 trial | Trial accounts cannot add GPUs to virtual machines [9] | Not usable. |
| Startup credit programmes | Large headline amounts, but they generally need a registered company, and reported grants are often far below the headline | Not needed at this scale. Relevant from Stage 2. |

Modal's terms, as far as read for this spec: its agreement says use of the service is solely for the customer's internal business, and that use on a no-fee basis may carry additional restrictions and is provided as-is, without support or warranty [10]. Training one's own model reads as internal business use, but the no-fee limitations themselves were not read here, and this is not legal advice. Before the first GPU run, the owner reads Modal's current terms and no-fee limitations and records the URL and date in the ledger. If they do not permit this use, the experiment waits for an owner decision on paid compute.

Cash cap for EXP-001: $0 beyond free credits unless the owner approves an amount.

All runs that are compared with each other must use the same GPU model. A T4 is far slower than a 4090, so the pilot on the chosen GPU sets the run lengths (section 7).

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
10. https://modal.com/legal/terms

## 13. Threats to validity

- Scale. A result at 8M parameters may not hold at 1B. This is a filter, not proof.
- Templated English. Real language is far messier. An arm that wins here may lose on natural text.
- The generator defines the truth. Arms learn the generator's rules, not real business. Real-world data is a later stage.
- Hidden leakage. The same author writes training and unseen professions, so shared structure can leak in. The 95% token rule, the reserved rule pairs and the separate checker reduce this and do not remove it.
- Ten seeds. See section 9.
- The router's mixing policy is a design choice. A different policy could change A's and B's scores.
- Renamed rules. Four of the six unseen rules are training rules under new names. A high unseen score can come from recognising renamed structure; the novel-rule subscore is the stronger evidence.
- The interpreter's language was designed by hand. If it is too convenient for these tasks, T and C both gain for the wrong reason. The language is fixed before the unseen professions are written, and the T control shows how much of any gain is the tool.

## 14. Work order

Each step has a check, and the next step starts only when the check passes.

| Stage | Work | Where | Check |
|---|---|---|---|
| 0a | Task generator, exams and both checkers | CPU | The two checkers agree on 10,000 generated items; the 95% token test and the reserved-pair tests pass |
| 0a+ | The changes in section 18 | CPU | Each has a test, and the CPU smoke runs are repeated |
| 0b | Core and module code, interpreter, checkpointing, ledger | CPU | Resume test in section 10 passes at tiny size; a ledger line is written for every run |
| 0c | Pilot on the chosen GPU | GPU | Terms recorded; throughput measured; run lengths and pool size fixed; exam hashes recorded |
| 1 | Train the ten cores | GPU | Validation loss recorded per seed in the ledger |
| 2 | Starting scores, then the main comparison | GPU | Validity gate, then the criteria in section 9 |
| 3 | Low-data and retention runs | GPU | Reported with run ids |
| 4 | Results write-up | | Every number cites a run id; the decision table in section 9 is applied as written |

## 15. Proposed layout

    experiments/exp001/SPEC.md        this file
    experiments/exp001/config.json    frozen before Stage 1
    experiments/exp001/ledger.jsonl   one line per run
    experiments/exp001/RESULTS.md     written in Stage 4
    tasks/                            generator, exams and checkers
    model/                            core, modules, routers, interpreter
    train/                            training loop, checkpointing
    tests/                            generator, checker and resume tests

## 16. Owner decisions

Recorded 22 December 2026:

1. Compute: Modal first, subject to its terms. CPU for development. Paid GPUs only with the owner's approval. No Kaggle.
2. Professions: payroll and pricing stay as the unseen professions, and cross-profession challenges are added.
3. Independence: tools written by people or by coding agents are permitted. Aidal's neural parameters must remain independently trained.

Still open: the owner's reading of Modal's no-fee limitations before the first GPU run (section 12).

## 17. Changes

Revision 2, made after an independent review of revision 1.

| Issue raised | Change |
|---|---|
| Arm C had an interpreter that no other arm had | Added arm T, a plain model with the same interpreter, and comparison 5 (C against T) |
| A 40-hour hard cap alongside a possible 56-hour extension | One hard cap of 60 GPU-hours covering everything; the conditional extension is removed and the main comparison uses ten seeds from the start |
| Several comparisons with no correction, and no intervals | Five comparisons declared in advance, each with a 99% interval; under revision 1's rule the chance of at least one false win across five comparisons was about 15% |
| Starting score assumed to be zero | Starting score measured for every arm, seed and exam |
| Only unseen professions tested generalisation | Added new-rule-combination and cross-profession exams |
| Efficiency recorded only as GPU-seconds | Tokens, estimated operations, GPU-seconds and billed money recorded per run |

Revision 3, made after an independent review of revision 2.

| Issue raised | Change |
|---|---|
| Arm T could be adopted without being shown to beat M | T against M added as a sixth comparison; T is adopted only if it beats M; intervals widened from 99% to 99.17% for six comparisons |
| The validity gate read exam results, so a recalibration could be shaped by them | The gate now uses a separate validation split, and no exam is run until it passes |
| The primary metric was gain, but the win rule used final score | Gain per GPU-hour decides the winner; final score is reported beside it and used only for the guard conditions |
| Arm A's policy on cross-profession problems was not stated | Equal-weight combination, as on unseen professions |

Revision 4, made after an independent review of the CPU prototype.

| Issue raised | Change |
|---|---|
| Arm A switched policy when an exam was labelled unseen or cross-profession | A and B mix modules by router weights from the prompt alone, on every exam |
| Equal tokens is not equal compute for single-module-per-example arms | Main comparison at equal estimated operations; equal-token runs exploratory; padded and supervised tokens recorded |
| "Calculator output is never trained on" was too broad | Section 8 states which tool-derived tokens are supervised |
| Reserved rules could appear together through distractor rules | Reserved pairs defined in section 5; distractors can no longer bring them together; tests check the full prompt |
| Deduplication compared prompt text, so reordered copies counted as new | Deduplication on the canonical problem |
| Four unseen rules are renamed training rules | Renamed and novel subscores reported separately |
| Both checkers credited a correct final answer after fabricated working | Verified score, which checks every calculation shown, is the score used throughout |
| The checkers had different arithmetic limits | One range for both, implemented separately, with boundary tests |
| Both checkers accepted malformed output | Exact grammar in both checkers, with tests on a fixed list of malformed outputs |
| A run could resume after its settings or data changed | Fingerprints on every saved file; a mismatch is refused |
| A damaged newest checkpoint stopped recovery | Falls back to the previous checkpoint |
| The finished core was not written atomically | Atomic write; a damaged core file is retrained |
| The low-data condition still built the core on the full pool | Stated as module-level data efficiency |
| The smoke report overstated why unseen scores were zero | Corrected in the smoke report |

Revision 5, made after a second independent review of the CPU prototype.

| Issue raised | Change |
|---|---|
| A correct constant, or arithmetic that ignored the rules, still verified | Three scores: answer, consistent, grounded. Grounded requires one step per rule, in order, following each rule's formula. Both checkers implement it differently. |
| A check item verified with a "comparison" that compared nothing | Grounded requires comparing the last result with the proposed value; consistent requires a 0 or 1 result |
| The fingerprint missed uncommitted source edits | Fingerprint from the contents of every source file and the config |
| A crash after the result file could drop the ledger line for good | Ledger written once per run id and fingerprint, repaired on rerun |
| Final exams were evaluated during training, before the gate | Development and final copies of every exam; final copies sealed until the gate passes, enforced in code |
| The checkers disagreed on reserved words | One reserved-word list, held separately by both checkers, with a test |
| Outputs without an end were accepted | The end-of-output token is required |
| The operation estimate ignored padding, attention and the router | Estimate on padded batches with attention and router terms; GPU-time recalibration rule in section 2 |
| A solve item and an exam check item could share rules and values | Instances are defined without task type |
| The smoke report overstated what verified credit shows | Corrected in the smoke report |

Revision 6, made after a third independent review of the CPU prototype.

| Issue raised | Change |
|---|---|
| The validity gate's threshold could be overridden by a code caller | The override is removed. The threshold comes only from the config file, which is part of every fingerprint. Tests use a test-only substitute for the config. |
| Two processes could register the same run twice, and a half-written line broke the ledger | Ledger writes are serialised under a file lock. A half-written last line is cut off and kept aside in a separate file. Damage anywhere else stops the run. |
| Grounding needed adversarial tests | Tests for an unrelated fact with the same value as the required input, repeated inputs and intermediate results |
| Section 18 was not a complete list of what must happen before a GPU run | Section 18 is now the single checklist and points to the requirements elsewhere |

Revision 7, made after a fourth independent review of the CPU prototype.

| Issue raised | Change |
|---|---|
| The gate trusted recorded scores, so editing the ledger could open it | The gate finds every run on disk, requires one identical ledger record for each, and decides on validation scores measured again from the saved models. Any disagreement stops it. |
| The training data loader built the final exams | It no longer does. Only the exam command builds them, after the gate. |
| Ledger locking was described as safer than it is | Scope stated: processes on one machine, local filesystem, Linux or macOS |
| A complete last record without its newline was thrown away; the set-aside copy was not made durable first | Such a record is kept. A half-written one is copied durably before it is cut from the ledger. |
| Reading the ledger hid an unfinished last line | Reads report it. The exam command repairs the ledger under the lock before using it. |
| Grounding tests only showed that the two checkers agree | A mutation test whose expected answer comes from how each change was made, not from either checker |
| The checklist missed the Stage 0b ledger check, the 60-hour cap and same-GPU runs | Items 14 to 16 |

Revision 8, made after a fifth independent review of the CPU prototype.

| Issue raised | Change |
|---|---|
| Final exams could be generated by calling the generator directly | Final exams are drawn from a stream keyed by an owner-held secret outside the repository; only its hash is in the config. Without the secret they cannot be produced. |
| A copied seed folder (`seed00`) counted as another seed | The gate uses the config's fixed seed list. The run folder is inventoried, and anything unexpected stops the gate. |
| The disk scan was not a complete inventory | Every entry must be a ledger, a listed seed folder, a core or a correctly named finished run. Every listed seed needs all five arms. Ledger records without a run on disk stop the gate. |
| Checkpoint weights were not bound to their result | Each result records a hash of the final weights, checked before measuring |
| The smoke report's comparison with an earlier ledger was ambiguous | It names the commit that holds that ledger |
| Mutation tests used only training items | Half the items now come from the three-rule development exam |
| The checklist lacked the seed list, isolation tests, inventory tests and the owner's authorisation | Items 17 to 20 |

Revision 9: checklist items 1 to 3 built as designed in section 19, on the owner's instruction, before review of the design.

| Change | Where |
|---|---|
| Check items show a full proposed solution and are answered `ok` or `wrong NAME VALUE` | 19.1 |
| Renaming diagnostic `dev_renamed`: the training rules under made-up names | 19.2 |
| Development-transfer profession (rentals), exam `dev_transfer`, and a second gate before the final exams | 19.3 |
| Guessing floors measured for every split and reported beside every score | 19.3 |

Revision 10: the answer to question 1 of section 19.4, built on the owner's instruction.

| Issue found | Change |
|---|---|
| The smoke runs at `15cfa9d` showed arm C scoring on check items by always answering `wrong` and naming a step, without comparing anything | Check items are scored in pairs: the same problem with an entirely right proposal and with one error, credited only if both are answered correctly, on all three scores. Every fixed answer scores zero in every answer style (19.1). |
| The share of correct proposals set the always-ok floor (question 2) | Fixed at one in two by construction, since each pair holds one of each. Question 2 is withdrawn. |

Revision 11, made after an independent review of revision 10's build (`c04778b`).

| Issue raised | Change |
|---|---|
| Unanswerable check items were paired, and both copies had the same answer, `missing NAME`, so a model could score the pair without reading either proposal | Unanswerable check items are single items, scored with the other unanswerable items. Only answerable check items are paired (19.1). |
| Pair scoring kept credit for a check item with no pair id, and checked only that two items shared an id, not that they were twins | Pair scoring fails closed. Every answerable check item must be in exactly one valid pair: same split, same problem, identical prompts apart from the proposal, one entirely right proposal answered `ok`, and one whose recorded wrong step is its first difference from the right one and is named in its answer. No other item may carry a pair id. Anything else gets no credit, and evaluation stops if any exam contains it. |
| The claim that pair scoring removes proposal-blind scoring was too broad | Stated for answerable check items only. Declining an unanswerable check item is measured as declining, not as comparing. |

Revision 12, made after an independent review of revision 11's build (`0ecaf9e`).

| Issue raised | Change |
|---|---|
| Pair validation trusted the "right" proposal: a pair whose two proposals were both wrong passed if its answers were edited to match | Each member's answer is recomputed by checker 2 from its own prompt, and each member's stored proposal and facts must be the ones its prompt shows |
| An empty pair id was treated as no pair | A pair id must be absent (None) or a non-empty string; anything else gets no credit |
| No test covered these, or evaluation stopping on an invalid pair | Tests for both, and evaluation checks pairs before any model work |

Revision 13, made after an independent review of revision 12's build (`ba821f2`).

| Issue raised | Change |
|---|---|
| Checker 2 recomputes answers from the stored chain, so a rule changed identically in both twins' prompts went unnoticed | Every evaluated item, paired or not, must print exactly its chain's rules as the generator instantiates them, plus at most one other known rule in its standard form. Anything else gets no credit and stops evaluation. |

Revision 14: a redesign, on the owner's instruction, after an independent review of the whole repository at `80a3c92` (SMOKE.md 4.5). Section 20 is the design.

| Issue found | Change |
|---|---|
| The unseen, renamed and transfer exams need output tokens that training never supervises, so no arm can score on them | Every module gets a copy head, so it can write any word in its context; half the training items have their names replaced by random names, so copying is practised; the vocabulary holds every name (20.1) |
| Program arms wrote check verdicts before any value was computed | A check program ends `show`; the interpreter prints every step's value; the model then writes `answer ok` or `answer wrong NAME VALUE`, as the worked-answer arms do (20.2) |
| Arm C's program was a copy of the prompt's rule line | Rules are written in words, in one of two forms chosen per item: the same order as the program, or a reordered form that must be untangled. The primary metric uses the reordered form; the gap between the forms is reported (20.3) |
| The frozen core never saw answer tokens | The core is trained on prompts with answers, in all three answer styles (20.4) |
| No plain end-to-end baseline | Arm E: one model of the same total size, trained from scratch at the same total compute as core plus module (20.5) |
| Optimiser settings were library defaults, not recorded | Set in the config: AdamW, weight decay on weight matrices only, gradient clipping, cosine decay after warmup (20.6) |
| Changing report or checker code invalidated every run | The fingerprint is split: training code and settings fix the checkpoint; evaluation code fixes the scores, and finished runs can be scored again without retraining (20.7) |

Revision 15, made after an independent review of the redesign's build (`8a5c5d8`).

| Issue raised | Change |
|---|---|
| Arms A and B mixed their modules' log-probabilities linearly, a geometric mixture, so the chosen word could differ from the stated mixture | Modules' probabilities are mixed by the router's weights (log of the weighted sum, computed stably), in the evaluation code |
| The copy head's floor made its probabilities sum to slightly more than one | The floor's total is divided out, so the output is exactly normalised |
| The exam command, with both gates and final-exam scoring, was in neither fingerprint | It is in the evaluation fingerprint, with rescoring |
| A rescore interrupted between a run's result file and its ledger line left the ledger without the current record | A run found already current is registered again, which repairs the ledger |
| Scoring code sat in the training file, so changing it forced retraining | Scoring is in the evaluation code (`train/evaluate.py`), rescoring in `train/rescore.py`; the training file only trains |

## 18. Checklist before the first GPU run

No GPU run starts until every item below is done and recorded. Items 1 to 6 are accepted changes from the reviews that are not built yet. Items 7 to 20 are requirements stated elsewhere in this spec or added by the reviews, listed here so that this one checklist is complete.

Changes to what the exams measure, to be built and tested on CPU first:

1. Check items name the wrong step and its correct value, instead of answering only ok or wrong, and answerable ones are scored in pairs that are validated and fail closed (section 19.1). Built; awaiting review.
2. A renaming diagnostic that separates failing to copy unfamiliar names from failing to apply a rule (section 19.2). Built as a development exam; awaiting review.
3. A development-transfer exam and a second gate: a fifth profession used only to check, before any final exam is opened, that the plain model beats the guessing floor on an unfamiliar profession (section 19.3). Built; awaiting review. The final unseen exam is never used to redesign anything.

Building work that does not change what is measured:

4. Retention runs and the cross-seed statistics of section 9 (intervals, the six comparisons).
5. Time-based checkpoints on the GPU machine, copied off it as they are written, with the resume test of section 10 repeated on the GPU.
6. A reproducibility check on the chosen GPU, since GPU arithmetic may not repeat bit for bit.

Requirements from elsewhere in this spec:

7. Stage 0a passed again after items 1 to 3: the two checkers agree on 10,000 generated items, and the token and reserved-pair tests pass (section 14).
8. The owner has read the chosen provider's current terms, including Modal's no-fee limitations, and the URL and date are recorded in the ledger (section 12).
9. The cash limit stays at $0 beyond free credits unless the owner approves an amount in writing (section 12).
10. Stage 0c pilot on the chosen GPU: throughput measured, run lengths and pool size fixed, exam hashes recorded (section 14).
11. The `full` configuration has its token budget, operation budget and pool size frozen from the pilot, replacing today's placeholders, before the first comparison run. Freezing changes every fingerprint, which is intended.
12. Equal compute checked on measured time: if GPU-seconds differ by more than 10% between arms at equal estimated operations, the budgets are recalibrated on measured time before any comparison (section 2). This rule stays even if the estimate improves.
13. Every checkpoint holds what section 10 lists, and the resume test passes.
14. Stage 0b ledger check: every finished CPU test run has exactly one matching ledger record, and the duplicate, interrupted-write and forged-record tests pass (section 14).
15. The 60 GPU-hour hard cap (section 7) is tracked across everything: pilot, core training, comparison runs, evaluation, final exams and retention. Free credits count against it just as paid hours do. Work stops when the cap is reached.
16. The GPU model is recorded in every run's ledger record, and a run made on any model other than the frozen pilot GPU is left out of every comparison (section 12).
17. The config's seed list for the `full` scale is fixed, and the tests that a copied or unlisted seed folder stops the gate pass.
18. The owner has created the final-exam secret outside the repository and put its commitment in the `full` config before any training. Nobody else has seen the secret. The tests that the final exams cannot be produced without it pass.
19. The run-folder inventory tests pass: stray files and folders, unfinished runs, missing arms, ledger records without runs, and swapped weights all stop the gate.
20. The owner has given written approval for the GPU pilot, naming the exact commit to run, and that commit is recorded in the ledger.

## 19. Design of checklist items 1 to 3 (built, awaiting review)

Written after the sixth review, which found no blocker to starting this work, and built as written on the owner's instruction. The three questions in 19.4 are still open for review.

### 19.1 Check items that cannot be guessed (item 1)

Today a check item asks "is profit 37?" and the answer is ok or wrong, so a coin is right half the time.

Proposed:

- The prompt shows a full proposed solution, one value per step: `proposed : vat 1 2 . profit 3 7 .`
- Answerable check items come in pairs: the same problem (rules, values, facts and question) twice, once with every value right and once with exactly one step's value wrong by a small amount. In the wrong copy the later steps are recomputed from the wrong value, the way a real bookkeeping error carries forward. The two copies are one problem for deduplication, so they always land in the same split.
- A check item is credited only if its twin is answered correctly too, separately for each of the three scores. This is applied after both checkers have graded each item, so the two checkers still grade single outputs and are compared on single outputs.
- Pair scoring fails closed. An answerable check item gets no credit unless it is in exactly one valid pair: two items sharing a pair id, in the same split, the same problem, with identical prompts apart from the proposal, one with an entirely right proposal answered `ok`, the other with its recorded wrong step at its first difference from the right proposal and named, with the right value, in its answer. Each member's answer must equal the one checker 2 recomputes from its own prompt, and its stored proposal and facts must be the ones the prompt shows. Every item, paired or not, must print exactly its chain's rules (and at most one other known rule in its standard form). A pair id is either absent or a non-empty string. No other item may carry a pair id. An exam containing any invalid pair stops evaluation before any model is run.
- Unanswerable check items are single items. Their answer names the missing input whatever the proposal says, so a twin would show nothing about comparing. They are scored with the other unanswerable items. So that the shares stay as before, a third of check draws are unanswerable (each gives one item, against two for an answerable draw), which keeps unanswerable items at one in five of check items and of all items, and check items at about three in ten.
- The correct answer is `ok`, or `wrong NAME VALUE`: the first wrong step and its correct value.
- Guessing floor: every fixed answer scores zero on answerable check items, because it fails one copy of every pair. Always `ok` fails the wrong copy; always `wrong` with any step fails the right copy. A verdict that varies at random between `ok` and `wrong` can still get a pair right by chance, at most a quarter of pairs, so reports should give a chance baseline from each run's own verdict rates beside its pair score (not built yet).
- Worked answers: compute each step with calc as today, then write `answer ok` or `answer wrong NAME VALUE`. Grounded means the steps follow the rules and the verdict matches the computed values against the proposal.
- Programs: compute each step as today, then end with `out ok end` or `out wrong NAME end`. The interpreter supplies NAME's computed value. The model still has to decide which step is wrong; the interpreter only reports a value the program already computed. This was meant to keep the decision with the model in every arm. It does not: the verdict is written before the interpreter has computed any step, so a program arm must do each step's arithmetic in its head, while a worked-answer arm sees each calculator result before its verdict. Check items therefore test mental arithmetic for arms C and T and comparison for M, A and B. Found by the whole-repository review of `80a3c92` (SMOKE.md 4.5); not fixed, pending the owner's decision. Candidate fix: the interpreter prints each step's value before the verdict, for every arm.

### 19.2 Renaming diagnostic (item 2)

It separates two reasons a model can fail an unseen profession: it cannot write names it has not been trained to write, or it cannot apply a rule it is shown.

Proposed:

- A held-out list of made-up names (such as `brell`, `dask`, `quon`), generated once and fixed in the code.
- A development exam, `dev_renamed`: the training professions' own rules and structures, with every rule and input name replaced consistently by held-out names. Only the names are new.
- The held-out names appear in training prompts only as irrelevant facts, exactly as unseen-profession words do today. So the diagnostic matches the unseen exam's exposure to new words, without new rules.
- Reading: an arm that fails `dev_renamed` cannot copy new names, and the unseen exam cannot show anything for it. An arm that passes `dev_renamed` but fails the unseen exam can copy names but cannot apply new rules.
- Proposed as exploratory, not a gate: one more training condition (a share of training items renamed from a separate training name list, so that copying unfamiliar names is practised) is listed as a candidate for EXP-002, not added here, because it changes training for every arm.

### 19.3 Development-transfer profession (item 3)

Proposed:

- A fifth profession, used only as a development exam (`dev_transfer`), never for any comparison and never in the final exams. Candidate: rentals, with three rules: two that are training rules under new names, and one with a structure no training rule has, mirroring the unseen professions' mix.
- Its words appear in training prompts only as irrelevant facts, as the unseen professions' words do.
- A second validity gate, checked after the first and before any final exam is opened: arm M's grounded score on `dev_transfer` must beat its guessing floor by at least 5 points in at least 80% of the listed seeds. If it does not, the unseen exam cannot separate the arms at this scale, and the task design must change before any comparison.
- The guessing floor of every exam is computed, not assumed (`tasks/floors.py`): the score of fixed strategies that compute nothing (plan the asked-for rule alone; answer `ok` on check items; decline naming the asked-for rule's first input), measured with checker 1. Every run records the floor of every split it is scored on, and every report shows it.
- Measured floors (grounded) on the smoke data, with answerable check items paired (revision 11): 15 on validation, 30 on the development seen exam, 14 on development unseen, 12 on the renaming diagnostic, 11 on the transfer exam. They are far from zero, so every score in this experiment is read against its floor.

### 19.4 Questions for review

1. Is the program arms' `out wrong NAME` form fair to the worked-answer arms, or should every arm write the correct value itself? Answered by the smoke runs at `15cfa9d`: it is not fair. Arm C scored on check items by always answering `wrong` with a step's name, which is right 75% of the time on one-step problems without comparing anything, and the grounding check could not see this (SMOKE.md section 4.3). Built in revision 10: check items are scored in pairs (19.1). Every fixed answer now scores zero in every answer style, which a test checks for always-ok and for the copy-the-rules-and-blame-a-step shortcut.
2. Withdrawn: pairs fix the share of correct proposals at one in two.
3. Should the second gate (19.3) block final exams, as proposed, or only be reported?

## 20. Redesign after the whole-repository review (revision 14)

The review of `80a3c92` found that, as designed, the primary metric could not move for any arm, and that the comparisons of arm C with M and T were confounded. This section replaces the parts of sections 2, 4, 5, 6, 10 and 19.1 that it names.

### 20.1 New names can be written (copy head and random training names)

- Every module ends in a copy head as well as its output layer. At each position it attends over the tokens so far (prompt and answer) and mixes "copy that token" with the output layer's distribution, through a learned gate. So a module can write any word it has been shown, including one it never wrote in training. Every module, in every arm, has the same copy head, and module parameter counts stay equal.
- Half the training items, chosen at random, have every name in them (rules, inputs, distracting rules and facts) replaced by names drawn from a pool of 400 made-up names, consistently within the item and its twin. The pool shares no name with any profession, any held-out name or the output grammar. Validation and every exam keep their real names.
- The vocabulary holds every name of every profession and the pool, whether or not training happens to show it.
- Expected effect: arm M should beat its guessing floor on `dev_renamed`. If it does not, the redesign has failed at its first step.

### 20.2 Check items are the same task in every arm

- A check program ends with `show`: `run : cost = units * price ; show end`. The interpreter then prints each step's value (`= cost 6 8 7 3 ;`), and the model writes its verdict, `answer ok` or `answer wrong NAME VALUE`, as the worked-answer arms do after their calc results.
- The old program verdicts `out ok` and `out wrong NAME` are removed. A check item answered by a program that does not end `show` is an error; a solve item answered by one that does is an error.
- Consistent means the printed values are the program's real values (the checkers run the program again) and the verdict is what comparing them with the proposal gives. Grounded adds that the program has one step per rule, in order, each the rule's formula.

### 20.3 Rules are written in words, in two forms

- Each item, at random, states its rules in one of two forms. Both use `NAME is ...`.
  - Same order: the program's words in the program's order (`reorder is goal minus stock if stock below goal else 0`).
  - Reordered: each operation named before its inputs, which must be untangled to write the program (`vat is quotient of product of sales and rate and 100`; `reorder is if stock below goal then difference of goal and stock otherwise 0`).
- Every arm still answers in the usual symbols (`vat = sales * rate / 1 0 0`), so every arm must translate.
- Twins share their form. The two forms are scored separately on every exam. The primary metric (section 8) uses the reordered form only; the same-order score is reported beside it, and the gap between the forms, by arm, shows how much an arm gains when its answer is close to a copy of the prompt.
- Both checkers read the rules from the prompt independently: checker 2 parses both forms with its own parser; item validation requires the prompt to print each rule exactly as the generator renders it.

### 20.4 The core learns from prompts with answers

- The frozen core is trained as before but on full examples: each training prompt appears once with each of the three answer styles, and the core samples its training batches from that pool of up to three examples per prompt, with tool replies not trained on. An example longer than max_len is left out (at smoke scale none is: 18,000 of 18,000 examples fit in 256 tokens). (Revision 15 said one style chosen at random per prompt; the code, `train/run.py` `lm_examples`, has always built all three, and the smoke runs used it. The text is corrected to match rather than the code, which would change every run's training fingerprint.) So the core has seen every answer word and every position an answer reaches. It is shared by every arm, as before.

### 20.5 Arm E: a plain model trained end to end

- Arm E is one model with the core's layers plus one module block and a copy head, about the size of core plus one module, trained from random weights on worked answers. It uses no frozen core.
- It learns from prompts and answers (tool replies excepted), as the core and a module do between them.
- Budget: at equal compute, the core's measured training operations for that seed plus arm_ops; at equal tokens, core_tokens plus arm_tokens.
- It enters the comparisons as a second baseline: does any of A, B, C, T beat E, and does M (frozen core plus module) lose to E? Every seed needs all six arms.

### 20.6 Optimiser settings

- AdamW for the core, every module and arm E, with betas, epsilon, weight decay, gradient clipping and the schedule written in the config. Weight decay applies to weight matrices only, not to biases, layer norms or embeddings. The learning rate warms up linearly, then follows a cosine down to a tenth of its peak at the end of the budget.

### 20.7 Fingerprints: training and evaluation apart

- A run's checkpoint is fixed by the training fingerprint: the training settings, the data, and the files that can change training (the generator, the expression evaluator, the model, the training code).
- Its scores are fixed by the evaluation fingerprint: the evaluation settings and the files that grade or decide on the evidence (both checkers, the floors, the evaluation and scoring code, rescoring, and the exam command with its gates and final-exam scoring).
- After a change to evaluation code only, `python -m train.run --rescore` scores every finished run again from its saved checkpoint, without retraining. The exam command accepts only runs scored under the current evaluation fingerprint. The quarter-budget curve cannot be rescored, because only the last checkpoints are kept, so it stays as recorded with the evaluation fingerprint it was made under.
- Report and inspection code is in neither fingerprint.

