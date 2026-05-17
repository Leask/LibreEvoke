# SAE Milestone 26 SoftSAE Adaptive Sparsity Review

Date: 2026-05-17
Branch checkpoint: `sae` at `e7c4925`

## Scope

This milestone records the post-M24 project state and reviews
`arXiv:2605.06610`, `SoftSAE: Dynamic Top-K Selection for Adaptive Sparse
Autoencoders`, against the current BM25+SAE unified sparse retrieval direction.

The goal is not to restart broad training immediately. The goal is to decide
whether the paper changes our next step, and to preserve the current milestone
state before moving forward.

## Current Project State

M24 closed the high-value larger-teacher text-to-atoms check:

```text
shared_sae_16384_64 student: cost-only, not promoted
shared_sae_12288_64 student: cost-only, not promoted
shared_sae_16384_64 h384 retry: cost-only, not promoted
```

The strongest larger-teacher students reduced candidate and posting cost, but
lost too much ranking quality versus the current text-student baseline:

```text
best M24 Recall@100 delta ~= -0.048
best M24 MAP@100 delta    ~= -0.069
```

The training conclusion remains:

```text
freeze 12288/16384 direct text-student loss tuning
do not claim dense-removal readiness
move the mainline back to read-only engineering
```

The active engineering direction remains:

```text
BM25 token atoms
+ SAE latent atoms
  -> one evidence-atom namespace
  -> impact-head candidate generation
  -> exact doc-row rerank
```

The next implementation target is still M21 runtime-query evidence-atom SQL:
accept external query atom ids and weights, preserve Python/C/PostgreSQL
parity, and keep the SQL surface experimental. `EATMH001/EATMH002` is the
mainline source-blind payload family; `UBMXM001` remains a source-aware
embedded-query research/control payload.

## Paper Summary

SoftSAE replaces a fixed TopK SAE budget with an input-dependent active feature
budget. A Dynamic Sparsity MLP predicts `k_hat`, and training uses a
differentiable Soft Top-K operator so gradients can flow through the selection
mechanism. Late training and inference use hard TopK again, so the final
representation is still exactly sparse.

The most relevant mechanism is:

```text
x -> encoder activations z
x -> Dynamic Sparsity MLP -> k_hat
training:  soft_topk(z, k_hat, alpha) * z
inference: hard_topk(z, round(k_hat))
```

The objective combines:

- reconstruction loss;
- a Softplus-style mean sparsity budget penalty;
- an auxiliary dead-feature loss;
- annealing for target sparsity and Soft Top-K sharpness;
- a final hard-TopK phase to close the soft-to-hard mismatch.

The paper evaluates CLIP embeddings and Gemma-2-2B activations. It reports
competitive reconstruction/sparsity tradeoffs and better feature-quality
diagnostics such as absorption, splitting, SCR, and TPP. It is important that
this is not a retrieval paper: it does not optimize Recall/MRR/NDCG/MAP and
does not validate sparse inverted-index behavior.

The paper also documents a relevant cost warning: Soft Top-K increases training
cost and becomes a bottleneck for large dictionaries. That makes it suitable as
a training-time tool, not as a PostgreSQL query-time operator.

Primary references:

- Paper: <https://arxiv.org/abs/2605.06610>
- Official code: <https://github.com/St0pien/SoftSAE>

## Relevance To Our Direction

SoftSAE is relevant because our current system still uses fixed deployment
budgets:

```text
query active budget: fixed
document active budget: doc80/doc88/doc96/doc128 style clipping
impact-head width: fixed per run
rerank doc-row width: fixed per payload profile
```

The paper gives a stronger reason to avoid one global budget. Retrieval inputs
also have different local complexity:

- entity-like short queries often need few atoms and should avoid noisy
  semantic expansion;
- multi-concept RAG questions may need more atoms to avoid semantic coverage
  loss;
- simple documents can be represented compactly;
- dense scientific abstracts or policy documents may need larger doc budgets.

This maps directly to our current failure modes:

- `doc80/doc88/doc96` are cost knobs, but they are global and post-hoc;
- text-student distillation lost candidate coverage because it learned a cheap
  representation, not an adaptive one;
- larger teachers were strong, but fixed student export budgets did not keep
  enough semantic detail where needed;
- impact-head traversal wants a query-dependent fanout control, not a universal
  candidate window.

The key idea to absorb is therefore not SoftSAE as-is. The useful idea is:

```text
learn or estimate per-query and per-document sparse capacity,
then feed that capacity into the unified evidence-atom engine.
```

## What Is Not Suitable For This Project

SoftSAE should not be imported directly into the query path:

- Soft Top-K is a training-time differentiable approximation and is too heavy
  for PostgreSQL query execution.
- The paper optimizes reconstruction and interpretability metrics, not
  retrieval quality.
- Its Dynamic Sparsity MLP consumes dense activations, so it does not by itself
  remove the need for an upstream dense encoder.
- The reported experiments are CLIP/Gemma interpretability workloads, not BEIR
  retrieval or our arxiv/pubmed/commons RAG workloads.

The paper should influence model and budget design, not replace the current
read-only engineering plan.

## Proposed Absorption Plan

### M26a: Post-Hoc Dynamic Budget Simulation

Run this before heavy training.

Implementation entrypoint:

```text
scripts/research_sae_m26_dynamic_budget_sim.py
```

Use existing full15 artifacts and simulate dynamic budgets without changing the
SAE dictionary:

```text
query budget candidates: 32/48/64/80/96/128
doc budget candidates: 64/80/88/96/128/160
head candidates: 8/12/16/24
```

Candidate budget signals:

- query length and token entropy;
- BM25 score concentration;
- SAE atom activation entropy;
- top atom score mass ratio;
- teacher top-k coverage slope;
- predicted candidate fanout from atom DF/posting statistics.

Report the same full15 metrics as before:

```text
Recall@20
Recall@100
MRR@20
NDCG@10
MAP@100
candidate docs
SAE postings
rerank terms
payload MB
```

Promotion gate:

```text
match or beat doc128 quality
reduce average postings or rerank terms
no per-dataset collapse
```

### M26b: Retrieval-Aware Budget Predictor

If M26a shows a Pareto signal, train only the budget predictor first. Do not
train a new dictionary.

Possible targets:

- oracle cheapest budget preserving teacher top-k coverage;
- qrel-positive coverage at top-k;
- dense-teacher neighborhood coverage;
- rerank quality under a candidate/posting penalty.

This can use Snowflake+SAE teacher atoms as fixed features. The predictor may
consume text features, dense embeddings, or precomputed atom statistics during
research. Productization can later decide whether the dense input is acceptable.

### M26c: Retrieval-Aware SoftSAE Teacher

Only run this if M26a/M26b are positive.

Train an adaptive-k SAE over Snowflake activations, but change the objective
from pure reconstruction to retrieval-aware utility:

```text
reconstruction
+ teacher-neighborhood coverage
+ qrel-positive coverage where available
- posting fanout / active atom cost
- low-utility exposure
```

Inference must export hard sparse atoms. The query path must never require
Soft Top-K.

### M26d: Runtime Budget In SQL Diagnostics

Even before training, M21 runtime-query evidence-atom SQL should reserve
diagnostics for adaptive budgets:

```text
query_active_atoms
query_budget
doc_budget
head_budget
candidate_docs
posting_reads
rerank_terms
budget_source
```

This keeps the engineering path compatible with adaptive capacity if M26a/M26b
work.

## Updated Direction

The immediate mainline remains engineering:

```text
M21 runtime-query evidence-atom SQL
M20 real-corpus efficiency artifacts
M20b qrels/proxy-qrels for quality validation
```

SoftSAE opens a model-side side track:

```text
M26 adaptive sparse capacity
```

This side track should start with cheap simulation, not another expensive
end-to-end student training run. If dynamic budgets fail to form a quality/cost
frontier, stay on the current read-only teacher/payload engineering route. If
dynamic budgets work, they become a principled replacement for fixed
doc80/doc88/doc96/doc128 deployment knobs.

The first simulation runner is implemented and has passed a small `scifact`
smoke. Full15 results are still required before promoting any adaptive budget
policy.

## Bottom Line

SoftSAE does not overturn the current decision to stop direct larger-teacher
text-student tuning. It does add one useful next research question:

```text
Can adaptive per-query/per-document active atom budgets preserve semantic
coverage while reducing posting fanout and rerank cost?
```

That question is directly aligned with the unified sparse index goal and should
be explored after, or alongside, the M21 read-only runtime-query SQL path.
