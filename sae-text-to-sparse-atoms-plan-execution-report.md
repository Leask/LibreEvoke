# SAE Text-To-Sparse-Atoms Plan Execution Report

Date: 2026-05-14

## Executive Summary

The text-to-sparse-atoms plan has now been executed through the first complete
research loop:

```text
T1 teacher dataset artifacts
T2 distillation baseline
T3 retrieval-aware training
T4 first index-aware fanout penalty
T5 leave-one-dataset-out generalization check
T6 product gate assessment
```

The strongest in-dataset result is promising:

```text
BM25 + text-student atoms
Recall@100 = 0.7735
MRR@20     = 0.6483
```

Compared with:

```text
BM25 baseline
Recall@100 = 0.7035
MRR@20     = 0.5904

Snowflake-SAE teacher
Recall@100 = 0.7947
MRR@20     = 0.6835
```

This means the serving-side abstraction is viable: the student uses no dense
vector index and no query-time Snowflake embedding model in evaluation.

However, the plan is not product-complete. The leave-one-dataset-out check
failed:

```text
holdout BM25 + text-student atoms
Recall@100 = 0.6457
MRR@20     = 0.5245
```

This is below pure BM25. The current student can learn a useful in-domain sparse
semantic channel, but it does not yet generalize enough to replace the
Snowflake+SAE teacher for production.

## T1: Teacher Dataset Builder

Implemented:

```text
scripts/research_sae_text_atom_dataset_builder.py
```

Generated artifacts:

```text
results/sae/text-atoms/teacher-dataset/
```

The builder exports:

- dense teacher top-k rankings;
- BM25 top-k rankings;
- BM25 hard negatives;
- teacher atom DF/fanout statistics;
- per-dataset manifests.

Dataset artifact summary:

| Dataset | Docs | Queries | Qrels |
| --- | ---: | ---: | ---: |
| `scifact` | 2000 | 100 | 116 |
| `scidocs` | 2000 | 100 | 492 |
| `nfcorpus` | 2063 | 100 | 3818 |
| `arguana` | 2000 | 100 | 100 |
| `fiqa` | 2000 | 100 | 267 |

Status:

```text
T1 passed for sampled BEIR.
T1 is not complete for full BEIR or product corpora.
```

## T2: Distillation Baseline

Baseline model:

```text
token text
  -> learned token embeddings
  -> masked mean pooling
  -> asymmetric query/doc atom heads
```

Run:

```text
results/sae/text-atoms/t2-baseline-calibrated/
```

Mean matrix:

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.7035 | 0.5904 | 0.5031 | 0.4134 |
| `bm25_teacher_sae` | 0.7947 | 0.6835 | 0.6036 | 0.5052 |
| `bm25_student_atoms` | 0.7347 | 0.6101 | 0.5288 | 0.4352 |

Status:

```text
T2 passed as a baseline.
```

The student beats pure BM25, proving the direct text-to-atoms route is not
empty. It remains far below the teacher.

## T3: Retrieval-Aware Training

Added to:

```text
scripts/research_sae_text_atom_train.py
```

New training controls:

```text
--retrieval-loss-weight
--retrieval-margin
--retrieval-batch-size
--max-retrieval-pairs
--hard-negative-k
```

The retrieval loss trains query text, positive document text, and BM25 hard
negative document text with a pairwise margin objective.

Run:

```text
results/sae/text-atoms/t3-retrieval-aware/
```

Mean matrix with token features and student weight 0.25:

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.7035 | 0.5904 | 0.5031 | 0.4134 |
| `bm25_teacher_sae` | 0.7947 | 0.6835 | 0.6036 | 0.5052 |
| `bm25_student_atoms` | 0.7513 | 0.6329 | 0.5439 | 0.4465 |

Student weight sweep on this model:

| Student Weight | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| ---: | ---: | ---: | ---: | ---: |
| 0.125 | 0.7322 | 0.6187 | 0.5299 | 0.4347 |
| 0.250 | 0.7513 | 0.6329 | 0.5439 | 0.4465 |
| 0.500 | 0.7612 | 0.6434 | 0.5551 | 0.4570 |
| 0.750 | 0.7705 | 0.6476 | 0.5536 | 0.4571 |
| 1.000 | 0.7640 | 0.6406 | 0.5440 | 0.4478 |

Status:

```text
T3 passed in-domain.
```

Retrieval-aware loss improves every mean quality metric over distillation-only.

## T4: Index-Aware First Pass

Added controls:

```text
--fanout-loss-weight
--support-loss-mode dense|sampled
--negative-dims
```

The implemented fanout loss penalizes support probability on high document-DF
teacher atoms. This is a first-pass index-aware regularizer, not the final
candidate-budget loss.

Status:

```text
T4 partially passed as infrastructure.
T4 did not yet prove a better quality/cost frontier.
```

The current best quality run used:

```text
fanout_loss_weight = 0.01
```

but the current report does not yet show a clean isolated fanout ablation. The
next pass should compare:

```text
retrieval-aware without fanout
retrieval-aware with fanout
retrieval-aware with candidate-budget loss
```

## Token + Character N-Gram Features

To reduce OOV/domain drift, the trainer now supports:

```text
--feature-mode token
--feature-mode token_char
```

The `token_char` mode adds character 3/4/5-gram features for each lexical
token.

Run:

```text
results/sae/text-atoms/t3-retrieval-aware-token-char/
```

Mean in-dataset matrix:

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.7035 | 0.5904 | 0.5031 | 0.4134 |
| `bm25_teacher_sae` | 0.7947 | 0.6835 | 0.6036 | 0.5052 |
| `bm25_student_atoms` | 0.7735 | 0.6483 | 0.5549 | 0.4539 |

This is the strongest current student result. It is close to the teacher on
Recall@100, but still meaningfully behind on MRR/NDCG/MAP.

## T5: Cross-Dataset Holdout

Two leave-one-dataset-out matrices were run.

Token-only holdout:

```text
results/sae/text-atoms/t5-holdout/
```

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.7035 | 0.5904 | 0.5031 | 0.4134 |
| `bm25_teacher_sae` | 0.7947 | 0.6835 | 0.6036 | 0.5052 |
| `bm25_student_atoms` | 0.6457 | 0.5245 | 0.4336 | 0.3473 |

Token+char holdout:

```text
results/sae/text-atoms/t5-holdout-token-char/
```

| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |
| --- | ---: | ---: | ---: | ---: |
| `bm25` | 0.7035 | 0.5904 | 0.5031 | 0.4134 |
| `bm25_teacher_sae` | 0.7947 | 0.6835 | 0.6036 | 0.5052 |
| `bm25_student_atoms` | 0.6256 | 0.5248 | 0.4334 | 0.3472 |

Status:

```text
T5 failed.
```

The current model is not cross-dataset robust. Character n-grams improve
in-domain quality, but do not solve held-out generalization.

Interpretation:

- The student can imitate useful atoms within the same distribution.
- The document-side atom mapping remains brittle across corpora.
- Query-side support imitation alone is insufficient.
- A production model needs broader teacher data and stronger text encoder
  capacity.

## T6: Product Workload Gate

Status:

```text
T6 not passed.
```

The arxiv/pubmed data can be pulled from elm, but product recall cannot be
claimed without qrels or defensible proxy qrels. Running the student on
arxiv/pubmed without relevance labels would only measure:

- export viability;
- encoder latency;
- atom density;
- index fanout;
- qualitative examples.

It would not prove retrieval quality.

Recommended next product-gate data:

```text
arxiv query set + qrels/proxy qrels
pubmed query set + qrels/proxy qrels
dense/Snowflake teacher top-k for the same snapshots
BM25 hard negatives for the same snapshots
```

## Current Decision

Do not productize the text-student path yet.

Continue using Snowflake+SAE teacher as the quality reference. The text-student
path is now validated as a promising direction, but the current version is a
research prototype.

## Next Optimization Priorities

### 1. Stronger Document Encoder

The current masked-mean bag encoder is too weak for cross-domain document atom
prediction. The next model should test:

- mini-transformer encoder;
- SPLADE-style MLM backbone initialized from a retrieval model;
- late interaction over document chunks;
- title/body separate pooling.

### 2. Listwise Dense-Teacher Distillation

The pairwise qrel/BM25-negative loss improved in-domain metrics, but it does
not transfer enough dense-neighborhood structure. Next loss:

```text
query student atoms
  should reproduce dense teacher top-k distribution
```

This should use the T1 `dense_teacher_topk.jsonl` artifacts.

### 3. Larger Cross-Domain Teacher Dataset

Five sampled BEIR datasets are too small. The next training corpus should mix:

- more BEIR datasets;
- larger sampled document pools;
- pseudo queries;
- arxiv/pubmed/policy snapshots if qrels/proxy labels exist.

### 4. Real Candidate-Budget Loss

The current fanout loss is a proxy. The next version should directly penalize:

```text
expected candidate docs
expected postings touched
high-DF query atoms
```

### 5. Product Gate Before API Work

Do not integrate this as a product API until T5 and T6 pass. The target remains:

```text
BM25 + text-student atoms
  Recall@100 within 0.02 of BM25 + Snowflake-SAE teacher
  MRR/NDCG/MAP above pure BM25
  cross-dataset holdout above pure BM25
```

