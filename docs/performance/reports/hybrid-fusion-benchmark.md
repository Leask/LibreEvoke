# Hybrid Fusion Benchmark

This benchmark validates the first hybrid BM25/vector late-fusion layer on a
local PostgreSQL 18 instance. The vector side uses synthetic vector-like
distance candidates so the benchmark does not require `pgvector` or
VectorChord.

Raw data:

- [Hybrid fusion diagnostics](../data/diagnostics/hybrid-fusion-current.json)
- [BM25 field-helper branch check](../data/diagnostics/sql-field-helpers-hybrid-branch-check.json)

## Setup

- documents: 20,000 for hybrid fusion
- BM25-only branch check: 4,000 documents
- queries: `bird`, `cat`, `bird OR cat`, `policy`
- returned top-k: 10
- repeats: 10 per query and variant
- candidate counts: 100, 500, 1000
- PostgreSQL: local Homebrew PostgreSQL 18
- CPU path: scalar fallback on this machine

## Hybrid Fusion Results

| candidate_k | variant | mean ms | p50 ms |
|---:|---|---:|---:|
| 100 | BM25 weighted queries | 0.635 | 0.545 |
| 100 | Hybrid RRF, two BM25 sources | 4.231 | 4.217 |
| 100 | Hybrid RRF, BM25 + synthetic vector | 10.694 | 10.675 |
| 100 | Hybrid score minmax, BM25 + synthetic vector | 10.700 | 10.713 |
| 500 | BM25 weighted queries | 1.446 | 1.380 |
| 500 | Hybrid RRF, two BM25 sources | 14.112 | 13.945 |
| 500 | Hybrid RRF, BM25 + synthetic vector | 25.069 | 24.807 |
| 500 | Hybrid score minmax, BM25 + synthetic vector | 24.460 | 24.411 |
| 1000 | BM25 weighted queries | 2.477 | 2.354 |
| 1000 | Hybrid RRF, two BM25 sources | 27.058 | 25.871 |
| 1000 | Hybrid RRF, BM25 + synthetic vector | 41.498 | 41.581 |
| 1000 | Hybrid score minmax, BM25 + synthetic vector | 43.050 | 42.803 |

## BM25-Only Branch Check

The existing BM25 field-helper benchmark still returns equivalent results
across all variants. This confirms the hybrid feature is additive and does not
rewrite the existing BM25-only fusion path.

| variant | mean ms | p50 ms | equivalent |
|---|---:|---:|---|
| baseline fused | 0.400 | 0.372 | true |
| weighted queries | 0.355 | 0.300 | true |
| field queries | 0.241 | 0.210 | true |
| search fields named | 0.225 | 0.212 | true |
| search fields short | 0.244 | 0.225 | true |

## Interpretation

The first hybrid implementation is correct and explicit, but it is a
SQL-level fusion layer. It materializes candidates as composite values and
keeps debug metadata for each source. That makes the path suitable for
candidate pools in the hundreds to low thousands, which is appropriate for
RAG reranking and database-internal weighted top-k.

The existing BM25 weighted-query path remains much faster for BM25-only
retrieval. Applications that do not need vector candidates should keep using
the existing BM25 helpers.

If hybrid search becomes a high-QPS primary path, the next optimization should
be a C-level fusion fast path that avoids composite-array materialization while
preserving the same public semantics.
