# BM25v Phase 7 Report

Generated at: `2026-05-13T03:27:05+00:00`

## Scope

This checkpoint closes the current pre-SQL exploration phase around three
questions:

1. Whether the BM25v quality contract should standardize on Snowflake Arctic
   Embed v2.0 with `query: ` query prefixes and 256-dimensional normalized
   vectors.
2. Whether `rabitq8(256)` and VectorChord `vchordrq` candidates preserve the
   exact normalized-float oracle closely enough for the current hybrid rerank.
3. Whether the source-aware source-union path still returns exact top-k results
   on smoke and medium fixtures while exposing the remaining materialization
   bottlenecks.

## Phase 1: Embedding And Quantization Contract

Balanced 2k BEIR fixtures, qrels-aware, `recall@100` mean across FiQA, Quora,
SciDocs, and SciFact:

| Model | Float hybrid recall@100 | rabitq8 hybrid recall@100 | rabitq8 delta | Hybrid vs lexical delta |
| --- | --- | --- | --- | --- |
| bge-m3-256 | 0.874349 | 0.875349 | 0.001000 | 0.058083 |
| snowflake-256 | 0.897063 | 0.897063 | 0.000000 | 0.080798 |

Conclusion: Snowflake remains the preferred primary fixture for this branch.
The `rabitq8(256)` full-scan oracle is effectively recall-neutral here, so the
next useful test is no longer quantization correctness; it is ANN candidate
recall and candidate materialization pressure.

## Phase 2: VectorChord ANN Candidate Guard

Balanced 2k fixtures, `vchordrq`, `probes=128`, `candidate_k=300`, measured
against the `rabitq8(256)` full-scan hybrid oracle:

| Model | Vector candidate recall | Hybrid top100 overlap | Hybrid NDCG | Qrels recall@100 | ANN mean ms |
| --- | --- | --- | --- | --- | --- |
| bge-m3-256 | 0.938133 | 0.996950 | 0.999915 | 0.875349 | 1.853 |
| snowflake-256 | 0.929083 | 0.997450 | 0.999924 | 0.894563 | 1.788 |

Conclusion: `candidate_k=300` is the first stable guard window for this setup.
The earlier `candidate_k=100` window is not reliable enough, so the engine
direction should reduce candidate materialization rather than relying on a
smaller ANN shortlist alone.

## Phase 3: Source-Aware Medium Guard

The smoke guard passed `3` cases with exact and full-oracle
exact results. The medium guard below ran four 5k BEIR/BGE-M3 fixtures,
queries q0-q4, three timing repeats per query:

| Case | Docs | Exact | Full oracle exact | Mean query ms | Exact score evals | Source prefix sum | Batch SQL ms | Metadata ms | Segment write ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa5k | 5000 | True | True | 4.871 | 16.80 | 24.00 | 10675.9 | 2677.3 | 1139.2 |
| quora5k | 5000 | True | True | 2.714 | 15.20 | 22.00 | 3476.1 | 931.5 | 226.9 |
| scidocs5k | 5000 | True | True | 4.476 | 11.20 | 20.00 | 13954.7 | 3709.4 | 1696.7 |
| scifact5k | 5000 | True | True | 5.171 | 12.00 | 20.00 | 18153.5 | 4192.9 | 1968.4 |

Conclusion: the source-aware path is currently correct on this medium guard.
The remaining performance problem is not the final source-aware top-k kernel:
it is per-query full fused materialization and PostgreSQL/segment setup. The
next implementation phase should therefore target a source-owned candidate
materialization path and reusable segment/query metadata before SQL API
integration.

## Current Decision

BM25v should continue with:

- Snowflake Arctic Embed v2.0, asymmetric query prefix, 256-dimensional
  normalized vectors as the primary quality fixture.
- `rabitq8(256)` as the quantized exact-oracle proxy.
- VectorChord ANN candidate recall guard at `probes=128`, `candidate_k=300`
  until a smaller candidate source can prove equivalent hybrid top-k overlap.
- Source-aware source union as the correctness baseline.

The current branch is ready to move from broad algorithm search into a narrower
engineering phase focused on reducing full fused score/materialization work.
