# SAE Retrieval-Aware Training Report

Date: 2026-05-11

## Objective

This phase tests whether retrieval-aware training can improve the SAE path
beyond pure dense-embedding reconstruction.

The target is not only quality. The real target is:

```text
dense-level semantic recall with sparse-impact selectivity
```

If retrieval-aware training improves recall but makes almost every document a
candidate, it is useful evidence but not yet a database-index breakthrough.

## Prototype

New script:

```text
scripts/research_sae_retrieval_train.py
```

The script trains a top-k SAE with:

- query-positive contrastive loss;
- optional dense-teacher document-neighbor pairs;
- reconstruction loss over documents and train queries;
- activation L1;
- soft activation-mass load balancing;
- train/test query split.

The split is important. The first all-query result reached perfect recall, but
that was memorization. All meaningful numbers below use a `70/30` query split.

Dataset:

```text
dataset: sampled BEIR SciDocs
documents: 2000
queries: 100
positive qrel pairs: 492
embedding dims: 768
base model: Snowflake/snowflake-arctic-embed-m-v2.0
```

## Baseline

From the existing quality matrix:

| Source | Recall@20 | Recall@100 | MRR@20 |
| --- | ---: | ---: | ---: |
| dense | `0.5280` | `0.6920` | `0.7120` |
| SAE autoencoder | `0.5135` | `0.7025` | `0.5973` |
| BM25+SAE autoencoder | `0.5175` | `0.7040` | `0.6624` |

The existing autoencoder SAE already has good Recall@100, but weaker MRR.

## Qrels-Only Retrieval Training

Command shape:

```bash
python3 scripts/research_sae_retrieval_train.py \
  --documents /tmp/psql_bm25s_sae_quality_matrix/scidocs/documents.jsonl \
  --queries /tmp/psql_bm25s_sae_quality_matrix/scidocs/queries.jsonl \
  --output-dir /tmp/psql_bm25s_sae_retrieval_train_scidocs_768_a64_split \
  --latent-dims 8192 \
  --active-dims 64 \
  --epochs 20 \
  --batch-size 64 \
  --train-fraction 0.7 \
  --device mps
```

Result:

| Split | Source | Recall@20 | Recall@100 | MRR@20 |
| --- | --- | ---: | ---: | ---: |
| test | dense | `0.5300` | `0.6933` | `0.7014` |
| test | retrieval SAE | `0.3817` | `0.5850` | `0.3998` |
| train | retrieval SAE | `1.0000` | `1.0000` | `0.9714` |

Conclusion:

Qrels-only contrastive training overfits. With only `70` train queries and
`346` train qrel pairs, the model learns the training queries but generalizes
poorly.

This route is not sufficient.

## Dense-Teacher Training

To avoid only memorizing qrels, I added dense-teacher document-neighbor pairs:

```text
teacher-doc-neighbors: 5
qrel pairs: 346
teacher pairs: 10000
```

Command shape:

```bash
python3 scripts/research_sae_retrieval_train.py \
  --documents /tmp/psql_bm25s_sae_quality_matrix/scidocs/documents.jsonl \
  --queries /tmp/psql_bm25s_sae_quality_matrix/scidocs/queries.jsonl \
  --output-dir /tmp/psql_bm25s_sae_retrieval_train_scidocs_768_a64_teacher5 \
  --latent-dims 8192 \
  --active-dims 64 \
  --teacher-doc-neighbors 5 \
  --epochs 20 \
  --batch-size 128 \
  --train-fraction 0.7 \
  --device mps
```

Result:

| Split | Source | Recall@20 | Recall@100 | MRR@20 |
| --- | --- | ---: | ---: | ---: |
| test | dense | `0.5300` | `0.6933` | `0.7014` |
| test | retrieval SAE | `0.5183` | `0.7400` | `0.4315` |
| train | retrieval SAE | `0.9829` | `1.0000` | `0.9571` |
| all | retrieval SAE | `0.8435` | `0.9220` | `0.7994` |

This is the first useful positive signal:

```text
held-out Recall@100 improves over dense: 0.7400 vs 0.6933
```

But it also exposes the main systems problem:

```text
unique latent dims: 664
max_df_ratio: 1.0
mean_df_ratio: 0.0937
```

The model collapses into broad high-DF semantic dimensions. That is good for
recall, but bad for an impact-ordered sparse index.

## Soft Load-Balance Attempt

The first load-balance implementation used a hard `(sparse > 0)` mask, which
does not provide useful gradient through top-k selection. I replaced it with a
soft activation-mass load penalty.

Command shape:

```bash
python3 scripts/research_sae_retrieval_train.py \
  --documents /tmp/psql_bm25s_sae_quality_matrix/scidocs/documents.jsonl \
  --queries /tmp/psql_bm25s_sae_quality_matrix/scidocs/queries.jsonl \
  --output-dir /tmp/psql_bm25s_sae_retrieval_train_scidocs_768_a64_teacher5_softlb20 \
  --latent-dims 8192 \
  --active-dims 64 \
  --teacher-doc-neighbors 5 \
  --load-balance-weight 0.2 \
  --epochs 20 \
  --batch-size 128 \
  --train-fraction 0.7 \
  --device mps
```

Result:

| Split | Source | Recall@20 | Recall@100 | MRR@20 |
| --- | --- | ---: | ---: | ---: |
| test | dense | `0.5300` | `0.6933` | `0.7014` |
| test | retrieval SAE | `0.5300` | `0.7267` | `0.4822` |
| train | retrieval SAE | `0.9829` | `1.0000` | `0.9690` |
| all | retrieval SAE | `0.8470` | `0.9180` | `0.8230` |

This improves MRR over the first dense-teacher version, but still has broad
latent usage:

```text
unique latent dims: 714
max_df_ratio: 1.0
mean_df_ratio: 0.0875
```

Soft activation-mass balance is not strong enough to make the selected top-k
dimensions selective.

## BM25+SAE and Bound Simulation

Using the soft load-balanced dense-teacher latents:

```bash
python3 scripts/research_sae_dense_replacement_eval.py \
  --work-dir /tmp/psql_bm25s_sae_retrieval_matrix_scidocs_a64_softlb20 \
  --output-dir /tmp/psql_bm25s_sae_dense_replacement_scidocs_retrieval_softlb20 \
  --datasets scidocs \
  --latent-dims 8192 \
  --active-dims 64 \
  --score-mode normalized_idf_dot \
  --bm25-mode plain \
  --top-k 100
```

All-query result, which includes train queries and should be treated as an
upper-bound quality check:

| Source | Recall@100 | MRR@20 | Mean candidates | Mean postings touched |
| --- | ---: | ---: | ---: | ---: |
| dense | `0.6920` | baseline | n/a | n/a |
| best fixed BM25+SAE | `0.9140` | `0.7881` | `2000.0` | `36821.6` |

The quality is high, but the fanout is maximal.

Block-bound simulation at top-20:

```text
best layout: sae_pair
block size: 16
exact matches: 100/100
opened docs: 0.864
candidate docs: 1.000
Recall@20: 0.6505
MRR@20: 0.7853
```

So retrieval-aware training improves quality, but it still does not create a
fast index. The physical scan still opens most of the corpus.

## Current Interpretation

This phase gives a clearer split:

```text
dense-teacher retrieval training helps recall generalization.
top-k SAE still learns broad semantic dimensions.
broad dimensions break sparse-index selectivity.
```

The next improvement should not be another fusion-weight sweep.

The next improvement should target selected-latent selectivity directly.

## Concrete Next Ideas

1. Differentiable DF-aware top-k training

The current load-balance penalty sees activation mass, but it does not directly
penalize hard dimension selection frequency. A better route is to add a
straight-through or soft-top-k surrogate where each latent gets a running
document-frequency estimate and high-DF dimensions are penalized before top-k
selection.

Target:

```text
held-out Recall@100 >= dense
max_df_ratio << 1.0
mean candidate coverage below 0.3
```

2. Query/document asymmetric encoder

Use different encoders or different top-k gates:

```text
document encoder: 64 or 128 dims for recall storage
query encoder: 8, 16, or 32 dims selected by expected postings cost
```

The query-side gate should optimize:

```text
semantic hit score - lambda * expected_postings_fanout
```

This directly addresses the failure of naive query top-k and naive DF stoplist.

3. Dense-teacher listwise distillation

Current dense-teacher training uses nearest-neighbor positives with in-batch
negatives. It improves recall but not ranking. A better target is to distill a
small dense top-k distribution per anchor:

```text
KL(sparse scores over teacher top-k || dense teacher distribution)
```

This should improve MRR without needing qrels for every query.

4. Impact-ordered WAND simulator

The current bound simulator uses row blocks. A native sparse index will be
closer to impact-ordered postings with MaxScore/WAND. Implementing that
simulator is the next systems gate. If WAND still touches most postings, the
representation is the bottleneck. If WAND succeeds, the physical index design
becomes much more concrete.
