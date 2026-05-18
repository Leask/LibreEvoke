# BM25v PostgreSQL Readiness Gate Report

Generated at: `2026-05-18T19:04:32+00:00`

## Scope

This report is the integration-readiness gate before BM25v public SQL/API
productization. It reads qrels-aware query/document windows directly from the
local PostgreSQL full store instead of relying on a persistent exported
fixture as the benchmark boundary.

This is still not the final PostgreSQL AM benchmark. Large datasets use a
bounded qrels-aware document window, while datasets whose stored corpus is at
or below `full_corpus_max_docs` are evaluated as true full-corpus windows.

## Run Configuration

| Field | Value |
| --- | --- |
| DSN | `dbname=bm25v_snowflake_full` |
| Schema | `bm25v` |
| Model | `snowflake-256` |
| Datasets | `arguana, climate-fever, cqadupstack, dbpedia-entity, fever, fiqa, hotpotqa, msmarco, nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020` |
| Docs limit | `5000` |
| Query limit | `300` |
| Full-corpus max docs | `5000` |
| Source-union initial multiplier | `1.0` |
| Source-union max multiplier | `64.0` |
| Source-union growth | `2.0` |
| Field/term shards | `256` |
| Field/term cell target size | `64` |
| Field/term cell max per shard | `8` |
| Field/term cell refinement iterations | `3` |
| Field/term microballs per cell | `n/a` |
| Field/term sparse lexical top N | `n/a` |
| Field/term density train fraction | `n/a` |
| Tail ratios | `0.0, 0.1, 0.2` |

## Gate Decision

Status: `pass`

Reason: quality improves over lexical and the source-union exact gate matches exact fused output.

Field/term frontier status: `hold`

Field/term frontier reason: BM25v field/term stored-cell frontier is the strongest correct field/term diagnostic, but it does not yet reduce materialization enough to replace source-union.

The gate is intentionally strict. A `partial` result is enough to keep
engineering the PostgreSQL-owned path, but it is not enough to start public API
productization.

## Macro Summary

| Variant | Datasets | Recall@100 | NDCG@10 | MAP@100 | P@10 | Overlap vs exact |
| --- | --- | --- | --- | --- | --- | --- |
| BM25v exact fused oracle | 15 | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| BM25v field/term fused-frontier diagnostic | 15 | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| BM25v field/term stored-bound frontier | 15 | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| BM25v field/term stored-cell frontier | 15 | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| BM25v integrated tail 0.00 | 15 | 0.833388 | 0.659513 | 0.614061 | 0.325012 | 0.994294 |
| BM25v integrated tail 0.10 | 15 | 0.833388 | 0.659513 | 0.614061 | 0.325012 | 0.994170 |
| BM25v integrated tail 0.20 | 15 | 0.833333 | 0.659513 | 0.614059 | 0.325012 | 0.994121 |
| BM25v source-union exact gate | 15 | 0.833146 | 0.659506 | 0.614033 | 0.325012 | 1.000000 |
| PG window lexical baseline | 15 | 0.754110 | 0.575710 | 0.526971 | 0.285587 | 0.603772 |

## Runtime Summary

| Variant | Candidates | Scored rows | Elapsed ms | Traversal ms | Opened shards | Skipped shards | Opened cells | Skipped cells | Upper rows | BM25 upper bytes | Lexical bytes | Vector bound work | Opened microballs | Skipped microballs | Widen steps | Miss before widen | Expansions | Final multiplier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25v field/term fused-frontier diagnostic | 2160.490951 | 2160.490951 | 1.038477 | n/a | 66.918065 | 189.081935 | n/a | n/a | 4908.866667 | 7208.733333 | n/a | 4908.866667 | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v field/term stored-bound frontier | 4875.612791 | 4875.612791 | 7.624702 | n/a | 247.997976 | 8.002024 | n/a | n/a | 0.000000 | 5303830.600000 | n/a | 256.000000 | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v field/term stored-cell frontier | 4875.612791 | 4875.612791 | 7.397196 | n/a | 247.997976 | 8.002024 | 248.064643 | 8.002024 | 0.000000 | 5306061.133333 | n/a | 256.066667 | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v integrated tail 0.00 | 500.000000 | n/a | n/a | 0.559534 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v integrated tail 0.10 | 500.000000 | n/a | n/a | 0.541219 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v integrated tail 0.20 | 500.000000 | n/a | n/a | 0.534831 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v source-union exact gate | 363.451972 | n/a | 3.567077 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 2.016542 | 2.121985 |

## Dataset Breakdown

| Dataset | Mode | Stored docs | Eval docs | Eval queries | Lexical recall | Exact recall | Source-union recall | Source-union overlap | Field/term recall | Field/term overlap | Stored-bound recall | Stored-bound overlap | Stored-cell recall | Stored-cell overlap | Integrated recall | Integrated overlap | Recall delta | NDCG delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | qrels_window | 8674 | 5000 | 300 | 0.953177 | 0.996656 | 0.996656 | 1.000000 | 0.996656 | 1.000000 | 0.996656 | 1.000000 | 0.996656 | 1.000000 | 0.996656 | 0.986167 | 0.043478 | 0.077627 |
| climate-fever | qrels_window | 5416593 | 5000 | 300 | 0.660167 | 0.854389 | 0.854389 | 1.000000 | 0.854389 | 1.000000 | 0.854389 | 1.000000 | 0.854389 | 1.000000 | 0.858000 | 0.981267 | 0.194222 | 0.094660 |
| cqadupstack | qrels_window | 457199 | 5000 | 300 | 0.759683 | 0.884389 | 0.884389 | 1.000000 | 0.884389 | 1.000000 | 0.884389 | 1.000000 | 0.884389 | 1.000000 | 0.884389 | 0.999633 | 0.124706 | 0.108533 |
| dbpedia-entity | qrels_window | 4635922 | 5000 | 300 | 0.749820 | 0.911970 | 0.911970 | 1.000000 | 0.911970 | 1.000000 | 0.911970 | 1.000000 | 0.911970 | 1.000000 | 0.911970 | 0.994467 | 0.162150 | 0.117925 |
| fever | qrels_window | 5416568 | 5000 | 300 | 0.990000 | 0.998889 | 0.998889 | 1.000000 | 0.998889 | 1.000000 | 0.998889 | 1.000000 | 0.998889 | 1.000000 | 0.998889 | 0.996867 | 0.008889 | 0.017860 |
| fiqa | qrels_window | 57638 | 5000 | 300 | 0.707499 | 0.855122 | 0.855122 | 1.000000 | 0.855122 | 1.000000 | 0.855122 | 1.000000 | 0.855122 | 1.000000 | 0.855122 | 0.999533 | 0.147623 | 0.131839 |
| hotpotqa | qrels_window | 5233329 | 5000 | 300 | 0.958333 | 0.993333 | 0.993333 | 1.000000 | 0.993333 | 1.000000 | 0.993333 | 1.000000 | 0.993333 | 1.000000 | 0.993333 | 0.983867 | 0.035000 | 0.062487 |
| msmarco | qrels_window | 8841823 | 5000 | 43 | 0.736178 | 0.810359 | 0.810359 | 1.000000 | 0.810359 | 1.000000 | 0.810359 | 1.000000 | 0.810359 | 1.000000 | 0.810359 | 0.999070 | 0.074181 | 0.104651 |
| nfcorpus | full_corpus | 3633 | 3633 | 300 | 0.238166 | 0.313514 | 0.313514 | 1.000000 | 0.313514 | 1.000000 | 0.313514 | 1.000000 | 0.313514 | 1.000000 | 0.313542 | 0.998667 | 0.075347 | 0.041863 |
| nq | qrels_window | 2681468 | 5000 | 300 | 0.961667 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.985933 | 0.038333 | 0.124383 |
| quora | qrels_window | 522931 | 5000 | 300 | 0.987619 | 0.999942 | 0.999942 | 1.000000 | 0.999942 | 1.000000 | 0.999942 | 1.000000 | 0.999942 | 1.000000 | 0.999942 | 0.991733 | 0.012323 | 0.040815 |
| scidocs | qrels_window | 25657 | 5000 | 300 | 0.466111 | 0.537056 | 0.537056 | 1.000000 | 0.537056 | 1.000000 | 0.537056 | 1.000000 | 0.537056 | 1.000000 | 0.537056 | 0.999533 | 0.070944 | 0.051747 |
| scifact | qrels_window | 5183 | 5000 | 300 | 0.887556 | 0.951667 | 0.951667 | 1.000000 | 0.951667 | 1.000000 | 0.951667 | 1.000000 | 0.951667 | 1.000000 | 0.951667 | 0.997633 | 0.064111 | 0.078928 |
| trec-covid | qrels_window | 171332 | 5000 | 50 | 0.323001 | 0.420869 | 0.420869 | 1.000000 | 0.420869 | 1.000000 | 0.420869 | 1.000000 | 0.420869 | 1.000000 | 0.420869 | 0.999400 | 0.097868 | 0.184045 |
| webis-touche2020 | qrels_window | 382545 | 5000 | 49 | 0.932678 | 0.969030 | 0.969030 | 1.000000 | 0.969030 | 1.000000 | 0.969030 | 1.000000 | 0.969030 | 1.000000 | 0.969030 | 0.998776 | 0.036352 | 0.019575 |

## Interpretation

- The strict comparison here is within the same PostgreSQL-read window:
  lexical baseline versus BM25v exact/source-union/integrated fused.
- `BM25v source-union exact gate` is the default readiness signal. It uses
  exact BM25/vector source orders, grows the source-union candidate set until
  exact fused top-k is covered, and exact-reranks the union. This checks the
  accepted source-union contract without confusing it with the older graph
  integrated diagnostic path.
- `BM25v field/term fused-frontier diagnostic` is the next architecture line.
  It opens disjoint field/term-family shards with an exact fused upper-bound
  oracle in this harness. That makes correctness measurable now, but it is not
  a product executor until the same bounds are backed by generation-owned
  vector and lexical metadata.
- `BM25v field/term stored-bound frontier` is the first generation-owned
  bound diagnostic. It uses per-shard BM25 term upper maps plus vector
  centroid/radius bounds for frontier ordering, and only uses exact row scores
  after a shard is opened.
- `BM25v field/term stored-cell frontier` is the tighter stored-bound
  diagnostic. It splits each field/term shard into deterministic vector cells
  with their own lexical upper maps and centroid/radius bounds, then opens
  cells instead of whole shards before exact rerank.
- `BM25v field/term query-active frontier` measures whether only query-matched
  field/term roots can cover exact fused top-k before widening to residual
  cells. Widening is diagnostic-only and records missed exact rows before the
  fallback.
- `BM25v field/term multiball frontier` splits stored cells into smaller
  deterministic vector microballs and keeps exact rerank as the only scoring
  truth.
- `BM25v field/term sparse-lexical frontier` tests compressed top-N lexical
  upper summaries with conservative fallback upper bounds.
- `BM25v field/term density allocator` is a held-out diagnostic that uses a
  query-prefix density profile to test whether generation-time shard ownership
  should track fused score density instead of only field/term families.
- `BM25v integrated tail` variants remain in the matrix as diagnostics for
  the mutable-tail graph path, but they are not the productization gate.
- If the source-union gate overlap is below `1.0`, the next engineering task
  is to connect the accepted `BM25VU5` compact-proof/source-union path more
  directly or fix the source-order contract before public API work.
- This report should be updated before BM25v public API design starts. If the
  q100 gate is stable, the next gate is the same script with
  `--query-limit 300`.

## Evidence Artifact

- `docs/performance/data/diagnostics/bm25v-pg-readiness-q300-current.json`
