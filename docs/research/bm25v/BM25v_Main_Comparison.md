# BM25s main vs BM25v qrels comparison

Status: superseded for model-choice decisions by
`BM25v_Embedding_Model_Comparison.md`.

This file is retained as a record of the first corrected BGE-M3-only probe. It
does not represent the Commons production embedding path. BM25v development now
uses Snowflake Arctic Embed v2.0 with the Commons 256-dimensional
truncate-and-renormalize path as the primary baseline, and BGE-M3 256 only as a
sensitivity control.

This replaces the earlier no-op SQL quality matrix. The earlier matrix compared unchanged BM25s SQL paths on both refs, so zero deltas were expected but not the comparison we wanted.

## Method

- Goal: correctness and retrieval quality first; speed is intentionally not part of the core matrix in this stage.
- Baseline: main-style BM25s lexical ranking over title/body tokens.
- Candidate: BM25v exact fused ranking over BM25s lexical score plus BGE-M3 vector score.
- Metrics: same BEIR qrels formulas used by `scripts/benchmark_pg18_quality_matrix.py`: `ndcg@10`, `map@100`, `recall@100`, `precision@10`.
- Selected fixture: `bm25v_standard_5k/beir-scidocs-bge-m3`, with 5,000 docs and 100 BGE-M3 queries.
- Primary metrics filter qrels to relevant documents present in the fixture. Full-qrels recall is shown separately because this is still a subset of BEIR, not the full corpus.

## Dataset Screening

| Dataset | Docs | Queries | Evaluable queries with relevant docs present | Present relevant docs | Decision |
| --- | --- | --- | --- | --- | --- |
| fiqa | 5000 | 100 | 0 | 0 | not usable for this matrix |
| scidocs | 5000 | 100 | 100 | 492 | used |
| quora | 5000 | 100 | 0 | 0 | not usable for this matrix |
| scifact | 5000 | 100 | 0 | 0 | not usable for this matrix |

## Correctness Matrix

| Dataset | Docs | Queries | Variant | recall@100 present | ndcg@10 present | map@100 present | precision@10 present | recall@100 full-qrels reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scidocs | 5000 | 100 | BM25s main lexical | 0.465500 | 0.228797 | 0.159069 | 0.119000 | 0.465500 |
| scidocs | 5000 | 100 | BM25v exact fused | 0.544000 | 0.272679 | 0.193909 | 0.145000 | 0.544000 |

## Delta

| Metric | BM25v - BM25s |
| --- | --- |
| recall@100 present | 0.078500 |
| ndcg@10 present | 0.043882 |
| map@100 present | 0.034840 |
| precision@10 present | 0.026000 |
| recall@100 full-qrels reference | 0.078500 |

## Interpretation

- The corrected comparison is no longer zero-delta: on the valid SciDocs5k+BGE-M3 fixture, BM25v improves `recall@100` by `+0.078500` over BM25s lexical baseline under present-qrels evaluation.
- `fiqa`, `quora`, and `scifact` are excluded from this matrix because the existing 5k fixtures have no relevant qrels present for their prepared query sets. They need qrels-aware fixture regeneration before they can be used for a fair correctness matrix.
- This is a correctness matrix, not a SQL index performance matrix.

## Artifacts

- Raw JSON: `/tmp/psql_bm25s-bm25s-vs-bm25v-qrels.json`
