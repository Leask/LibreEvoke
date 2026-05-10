# Unified Sparse Larger Validation Report

Date: 2026-05-10

## Objective

Validate the unified `BM25 + SAE` sparse impact index on a larger and harder
dataset than the initial SciFact 400-document slice.

This run uses BEIR SciDocs with Snowflake embeddings and the same SAE
configuration:

```text
embedding model: Snowflake/snowflake-arctic-embed-m-v2.0
input dimensions: 256
SAE latent dimensions: 8192
SAE active dimensions: 32
SAE score mode: normalized_idf_dot
training device: mps
```

## Dataset

```text
dataset: BEIR SciDocs
documents: 2000
queries: 100
seed: 37
```

The data was prepared with:

```bash
python3 scripts/research_sae_prepare_beir.py \
  --dataset scidocs \
  --cache-dir /tmp/beir \
  --output-dir /tmp/psql_bm25s_sae_scidocs_2k/data \
  --max-docs 2000 \
  --max-queries 100 \
  --batch-size 16 \
  --seed 37
```

## SAE Training

```bash
python3 scripts/research_sae_sweep.py \
  --documents /tmp/psql_bm25s_sae_scidocs_2k/data/documents.jsonl \
  --queries /tmp/psql_bm25s_sae_scidocs_2k/data/queries.jsonl \
  --output-dir /tmp/psql_bm25s_sae_scidocs_2k/sweep_8192_active32 \
  --latent-dims 8192 \
  --active-dims 32 \
  --score-modes normalized_idf_dot \
  --epochs 20 \
  --batch-size 256 \
  --top-k 100 \
  --seed 37 \
  --device mps
```

## Single-Source Metrics

| source | Recall@20 | Recall@100 | MRR@20 | MRR@100 |
| --- | ---: | ---: | ---: | ---: |
| dense vector | `0.5195` | `0.6740` | `0.6544` | `0.6560` |
| BM25 | `0.4315` | `0.5720` | `0.5455` | `0.5474` |
| SAE `8192/32` | `0.4440` | `0.6400` | `0.5664` | `0.5697` |

SciDocs is a better stress test than the first SciFact slice. Dense vector
retrieval is clearly stronger than BM25, and SAE sits between BM25 and dense.
That means this corpus is useful for judging whether SAE can recover semantic
recall that BM25 misses.

SAE overlap:

```text
SAE vs dense top20 overlap: 0.4750
SAE vs BM25 top20 overlap: 0.3005
```

The low BM25 overlap is useful: SAE is not merely duplicating lexical ranking.

## Unified Sparse Index Size

| source | dimensions | postings |
| --- | ---: | ---: |
| BM25 | `19471` | `207188` |
| SAE | `1461` | `64000` |
| total | `20932` | `271188` |

The SAE side adds exactly:

```text
documents * active_dims = 2000 * 32 = 64000 postings
```

## Unified BM25 + SAE Weight Sweep

| SAE weight | Recall@20 | Recall@100 | MRR@20 | MRR@100 |
| ---: | ---: | ---: | ---: | ---: |
| `0.10` | `0.4510` | `0.5905` | `0.5553` | `0.5569` |
| `0.25` | `0.4610` | `0.6050` | `0.5838` | `0.5857` |
| `0.50` | `0.4710` | `0.6190` | `0.6101` | `0.6120` |
| `0.75` | `0.4875` | `0.6450` | `0.6276` | `0.6289` |
| `1.00` | `0.4885` | `0.6470` | `0.6280` | `0.6293` |
| `1.25` | `0.4905` | `0.6510` | `0.6212` | `0.6223` |
| `1.50` | `0.4945` | `0.6510` | `0.6234` | `0.6246` |
| `2.00` | `0.4920` | `0.6490` | `0.6207` | `0.6229` |

Best MRR balance:

```text
bm25_weight = 1.0
sae_weight = 1.0
```

Best Recall@20 in this sweep:

```text
bm25_weight = 1.0
sae_weight = 1.5
```

For the current prototype, `sae_weight=1.0` remains the best default because it
has the strongest MRR and nearly the same recall as higher SAE weights.

## SQL Sidecar Parity

The unified SQL sidecar loaded the same single postings table and matched the
Python scorer exactly:

```text
queries: 100
ranking diffs: 0
Recall@20: 0.4885
Recall@100: 0.6470
MRR@20: 0.6280
MRR@100: 0.6293
```

This confirms that the unified sparse query shape can be expressed as one SQL
request over a single postings table.

## Interpretation

The larger validation is positive but more grounded than the SciFact result:

- `BM25 + SAE` improves BM25 substantially on SciDocs.
- `BM25 + SAE` does not yet fully replace dense vector retrieval.
- SAE adds semantically useful signal because it has low overlap with BM25.
- `sae_weight=1.0` is a stable vectorless default across both SciFact and
  SciDocs.

The conclusion is not "drop vector now." The conclusion is:

> The single sparse engine is promising enough to move from research scripts to
> a more realistic SQL/database prototype, but it needs field-aware BM25 and
> larger arxiv-style evaluation before native C index work.

## Next Step

Add field-aware lexical dimensions:

```text
bm25:title:<term>
bm25:abstract:<term>
sae:<latent_id>
```

Then rerun SciDocs and arxiv. Field-aware BM25 should improve the lexical side
without changing the unified physical index idea.
