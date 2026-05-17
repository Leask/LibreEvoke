# BM25v PostgreSQL Readiness Gate Report

Generated at: `2026-05-17T05:32:29+00:00`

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
| Query limit | `100` |
| Full-corpus max docs | `5000` |
| Source-union initial multiplier | `1.0` |
| Source-union max multiplier | `64.0` |
| Source-union growth | `2.0` |
| Field/term shards | `256` |
| Field/term cell target size | `64` |
| Field/term cell max per shard | `8` |
| Field/term cell refinement iterations | `3` |
| Tail ratios | `0.0, 0.1, 0.2` |

## Gate Decision

Status: `pass`

Reason: quality improves over lexical and the source-union exact gate matches exact fused output.

Field/term frontier status: `hold`

Field/term frontier reason: BM25v field/term stored-cell frontier is correct, but it does not yet reduce materialization enough to replace source-union.

The gate is intentionally strict. A `partial` result is enough to keep
engineering the PostgreSQL-owned path, but it is not enough to start public API
productization.

## Macro Summary

| Variant | Datasets | Recall@100 | NDCG@10 | MAP@100 | P@10 | Overlap vs exact |
| --- | --- | --- | --- | --- | --- | --- |
| BM25v exact fused oracle | 15 | 0.834483 | 0.657434 | 0.608830 | 0.341704 | 1.000000 |
| BM25v field/term fused-frontier diagnostic | 15 | 0.834483 | 0.657434 | 0.608830 | 0.341704 | 1.000000 |
| BM25v field/term stored-bound frontier | 15 | 0.834483 | 0.657434 | 0.608830 | 0.341704 | 1.000000 |
| BM25v field/term stored-cell frontier | 15 | 0.834483 | 0.657434 | 0.608830 | 0.341704 | 1.000000 |
| BM25v integrated tail 0.00 | 15 | 0.834505 | 0.657434 | 0.608842 | 0.341704 | 0.994303 |
| BM25v integrated tail 0.10 | 15 | 0.834505 | 0.657434 | 0.608842 | 0.341704 | 0.994296 |
| BM25v integrated tail 0.20 | 15 | 0.834505 | 0.657434 | 0.608843 | 0.341704 | 0.994243 |
| BM25v source-union exact gate | 15 | 0.834483 | 0.657434 | 0.608830 | 0.341704 | 1.000000 |
| PG window lexical baseline | 15 | 0.756635 | 0.571595 | 0.521069 | 0.300918 | 0.610012 |

## Runtime Summary

| Variant | Candidates | Scored rows | Elapsed ms | Traversal ms | Opened shards | Skipped shards | Opened cells | Skipped cells | Upper rows | BM25 upper bytes | Vector bound work | Expansions | Final multiplier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25v field/term fused-frontier diagnostic | 2109.080729 | 2109.080729 | 1.124862 | n/a | 67.227621 | 188.772379 | n/a | n/a | 4908.866667 | 7211.400000 | 4908.866667 | n/a | n/a |
| BM25v field/term stored-bound frontier | 4877.558347 | 4877.558347 | 7.875817 | n/a | 248.379310 | 7.620690 | n/a | n/a | 0.000000 | 5258128.933333 | 256.000000 | n/a | n/a |
| BM25v field/term stored-cell frontier | 4877.558347 | 4877.558347 | 7.647517 | n/a | 248.379310 | 7.620690 | 248.379310 | 7.620690 | 0.000000 | 5259920.933333 | 256.000000 | n/a | n/a |
| BM25v integrated tail 0.00 | 500.000000 | n/a | n/a | 0.578934 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v integrated tail 0.10 | 500.000000 | n/a | n/a | 0.556738 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v integrated tail 0.20 | 500.000000 | n/a | n/a | 0.550696 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| BM25v source-union exact gate | 360.465083 | n/a | 3.772167 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 2.006097 | 2.108652 |

## Dataset Breakdown

| Dataset | Mode | Stored docs | Eval docs | Eval queries | Lexical recall | Exact recall | Source-union recall | Source-union overlap | Field/term recall | Field/term overlap | Stored-bound recall | Stored-bound overlap | Stored-cell recall | Stored-cell overlap | Integrated recall | Integrated overlap | Recall delta | NDCG delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | qrels_window | 8674 | 5000 | 100 | 0.960000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.988400 | 0.040000 | 0.075029 |
| climate-fever | qrels_window | 5416593 | 5000 | 100 | 0.751500 | 0.948833 | 0.948833 | 1.000000 | 0.948833 | 1.000000 | 0.948833 | 1.000000 | 0.948833 | 1.000000 | 0.948833 | 0.974200 | 0.197333 | 0.105793 |
| cqadupstack | qrels_window | 457199 | 5000 | 100 | 0.678565 | 0.822591 | 0.822591 | 1.000000 | 0.822591 | 1.000000 | 0.822591 | 1.000000 | 0.822591 | 1.000000 | 0.822591 | 0.999900 | 0.144026 | 0.108885 |
| dbpedia-entity | qrels_window | 4635922 | 5000 | 100 | 0.755773 | 0.877311 | 0.877311 | 1.000000 | 0.877311 | 1.000000 | 0.877311 | 1.000000 | 0.877311 | 1.000000 | 0.877311 | 0.999100 | 0.121538 | 0.091422 |
| fever | qrels_window | 5416568 | 5000 | 100 | 0.995000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.994100 | 0.005000 | 0.023946 |
| fiqa | qrels_window | 57638 | 5000 | 100 | 0.652579 | 0.813067 | 0.813067 | 1.000000 | 0.813067 | 1.000000 | 0.813067 | 1.000000 | 0.813067 | 1.000000 | 0.813067 | 0.999600 | 0.160488 | 0.138704 |
| hotpotqa | qrels_window | 5233329 | 5000 | 100 | 0.955000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.981900 | 0.045000 | 0.047706 |
| msmarco | qrels_window | 8841823 | 5000 | 43 | 0.736178 | 0.810359 | 0.810359 | 1.000000 | 0.810359 | 1.000000 | 0.810359 | 1.000000 | 0.810359 | 1.000000 | 0.810359 | 0.999070 | 0.074181 | 0.104651 |
| nfcorpus | full_corpus | 3633 | 3633 | 100 | 0.263223 | 0.330353 | 0.330353 | 1.000000 | 0.330353 | 1.000000 | 0.330353 | 1.000000 | 0.330353 | 1.000000 | 0.330687 | 0.998800 | 0.067131 | 0.052844 |
| nq | qrels_window | 2681468 | 5000 | 100 | 0.960000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.991500 | 0.040000 | 0.178990 |
| quora | qrels_window | 522931 | 5000 | 100 | 0.990865 | 0.999825 | 0.999825 | 1.000000 | 0.999825 | 1.000000 | 0.999825 | 1.000000 | 0.999825 | 1.000000 | 0.999825 | 0.992900 | 0.008960 | 0.031345 |
| scidocs | qrels_window | 25657 | 5000 | 100 | 0.465500 | 0.545000 | 0.545000 | 1.000000 | 0.545000 | 1.000000 | 0.545000 | 1.000000 | 0.545000 | 1.000000 | 0.545000 | 0.999800 | 0.079500 | 0.057609 |
| scifact | qrels_window | 5183 | 5000 | 100 | 0.929667 | 0.980000 | 0.980000 | 1.000000 | 0.980000 | 1.000000 | 0.980000 | 1.000000 | 0.980000 | 1.000000 | 0.980000 | 0.997000 | 0.050333 | 0.067044 |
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
- `BM25v integrated tail 0.10` remains in the matrix as a diagnostic for the
  mutable-tail graph path, but it is not the productization gate.
- If the source-union gate overlap is below `1.0`, the next engineering task
  is to connect the accepted `BM25VU5` compact-proof/source-union path more
  directly or fix the source-order contract before public API work.
- This report should be updated before BM25v public API design starts. If the
  q100 gate is stable, the next gate is the same script with
  `--query-limit 300`.

## Evidence Artifact

- `docs/performance/data/diagnostics/bm25v-pg-readiness-q100-current.json`
