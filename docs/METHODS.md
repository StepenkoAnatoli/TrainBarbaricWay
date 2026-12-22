# Unconventional training methods: leads for later experiments

Gathered by web search on 22 December 2026 while EXP-001 was being built. These are leads, not findings. The papers were not read in full and nothing here has been reproduced in this repository. Every claim below is the authors' own.

Each lead ends with the cheapest test that would tell us whether it matters for Aidal.

## Most relevant to a from-scratch model on a small budget

### 1. Train only on instruction and response pairs (HRM-Text)

- Claim: a 1B-parameter model trained from scratch on 40 billion tokens for about $1,500 reaches 60.7% on MMLU. It skips raw-text pretraining and trains only on instruction-response pairs, with a recurrent architecture.
- Why it matters: this is the closest published thing to Aidal's goal, a from-scratch model at a four-figure cost.
- Caution: one paper, from the group that built the architecture. Treat the numbers as unverified until someone independent repeats them.
- Cheapest test: in EXP-001's setting the core is trained on task text only. Add a core trained on prompt-and-answer pairs and compare, at the same token budget.
- Source: https://arxiv.org/pdf/2605.20613

### 2. A tuned recipe of known techniques (IMU-1)

- Claim: a 430M-parameter model trained on 72 billion tokens approaches models trained on 56 times more data, by combining existing architecture and optimiser choices. Code, weights and configs are released, and the ablations were run on a 70M proxy model.
- Why it matters: it is an independent researcher's result, built the way this repository works: small proxy first, then scale.
- Cheapest test: read the released configs and list which of the choices apply to an 8M model. Licence must be checked before any code is reused.
- Source: https://arxiv.org/abs/2602.02522

### 3. Build copying into the architecture

- Claim: giving a small language model a fixed copy mechanism, instead of making it learn to copy, makes it learn markedly faster than a parameter-matched baseline on 10 million words (BabyLM 2026 workshop).
- Why it matters: in EXP-001 the rules arm mostly has to copy rules from the prompt into a program, and the numeric arm has to copy numbers. A built-in copy mechanism is a direct, cheap candidate for EXP-002.
- Cheapest test: add a pointer or copy head to the module and rerun the smoke comparison.
- Source: https://aclanthology.org/events/babylm-2026/

### 4. Many small models from one budget (hyper-epoch pretraining, q0)

- Claim: when data is limited and a single model stops improving after a few passes, spending the remaining compute on a population of diverse models gives a lower validation loss than refining one model.
- Why it matters: Aidal's data is limited by the free-to-reuse rule, so the data-limited case is Aidal's case. It also fits training in many short, independent jobs.
- Cheapest test: at smoke scale, train four modules with a quarter of the budget each and average them, against one module with the full budget.
- Source: https://arxiv.org/html/2606.03938v2

## Relevant later

### 5. Training across scattered GPUs (SPES)

- Claim: a 2B-parameter mixture-of-experts model was trained on 16 separate 48 GB GPUs connected only over the internet, with results competitive with central training at a similar budget.
- Why it matters: it is the technical basis for volunteer or multi-provider training, if Aidal ever outgrows one GPU.
- Not now: EXP-001 fits on one GPU.
- Source: https://arxiv.org/abs/2602.11543

### 6. Rules the model invents for itself (library learning)

- Claim: systems such as DreamCoder and LILO solve tasks by writing programs and then folding repeated program fragments into a growing library of named abstractions.
- Why it matters: it is the natural next step for the rules arm. In EXP-001 the rules are given in the prompt. Library learning is about the model keeping its own.
- Caution: the LILO paper reports that DreamCoder's search needed more than two CPU-months for a single domain. Search cost is the known weakness.
- Sources: https://arxiv.org/html/2310.19791v2 and https://arxiv.org/html/2405.17514v3

## Checked and set aside as a way to cut training cost

### 7. One-bit and ternary weights (BitNet)

- What it is: weights limited to -1, 0 and +1, trained that way from the start.
- Finding: this cuts the cost of running a model, not of training it. Training keeps full-precision "shadow" weights, and one paper states that it initially needs more memory and compute than ordinary pretraining. Microsoft's 2B model was trained on 4 trillion tokens.
- Still worth knowing: Aidal has an Android app, and ternary weights are a route to running a larger model on a phone.
- Sources: https://arxiv.org/html/2504.12285v1 and https://preview.aclanthology.org/display_plenaries/2025.findings-acl.694.pdf

## A general finding to keep in mind

The 2025 BabyLM challenge findings report no complete correlation between training operations and performance among entries trained on the same small data. More compute did not reliably buy a better model there, which supports testing method before buying hardware.

Source: https://preview.aclanthology.org/ingest-emnlp/2025.babylm-main.28.pdf
