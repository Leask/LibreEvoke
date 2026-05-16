# BM25v PostgreSQL Readiness Gate Report

Generated at: `2026-05-16T15:53:47+00:00`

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
| Tail ratios | `0.0, 0.1, 0.2` |

## Gate Decision

Status: `partial`

Reason: quality improves over lexical, but integrated output does not yet match exact fused at the hard parity threshold.

The gate is intentionally strict. A `partial` result is enough to keep
engineering the PostgreSQL-owned path, but it is not enough to start public API
productization.

## Macro Summary

| Variant | Datasets | Recall@100 | NDCG@10 | MAP@100 | P@10 | Overlap vs exact |
| --- | --- | --- | --- | --- | --- | --- |
| BM25v exact fused oracle | 15 | 0.834483 | 0.657434 | 0.608830 | 0.341704 | 1.000000 |
| BM25v integrated tail 0.00 | 15 | 0.834505 | 0.657434 | 0.608842 | 0.341704 | 0.994289 |
| BM25v integrated tail 0.10 | 15 | 0.834505 | 0.657434 | 0.608842 | 0.341704 | 0.994269 |
| BM25v integrated tail 0.20 | 15 | 0.834505 | 0.657434 | 0.608843 | 0.341704 | 0.994203 |
| PG window lexical baseline | 15 | 0.756635 | 0.571595 | 0.521069 | 0.300918 | 0.610012 |

## Dataset Breakdown

| Dataset | Mode | Stored docs | Eval docs | Eval queries | Lexical recall | Exact recall | Integrated recall | Recall delta | NDCG delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arguana | qrels_window | 8674 | 5000 | 100 | 0.960000 | 1.000000 | 1.000000 | 0.040000 | 0.075029 |
| climate-fever | qrels_window | 5416593 | 5000 | 100 | 0.751500 | 0.948833 | 0.948833 | 0.197333 | 0.105793 |
| cqadupstack | qrels_window | 457199 | 5000 | 100 | 0.678565 | 0.822591 | 0.822591 | 0.144026 | 0.108885 |
| dbpedia-entity | qrels_window | 4635922 | 5000 | 100 | 0.755773 | 0.877311 | 0.877311 | 0.121538 | 0.091422 |
| fever | qrels_window | 5416568 | 5000 | 100 | 0.995000 | 1.000000 | 1.000000 | 0.005000 | 0.023946 |
| fiqa | qrels_window | 57638 | 5000 | 100 | 0.652579 | 0.813067 | 0.813067 | 0.160488 | 0.138704 |
| hotpotqa | qrels_window | 5233329 | 5000 | 100 | 0.955000 | 1.000000 | 1.000000 | 0.045000 | 0.047706 |
| msmarco | qrels_window | 8841823 | 5000 | 43 | 0.736178 | 0.810359 | 0.810359 | 0.074181 | 0.104651 |
| nfcorpus | full_corpus | 3633 | 3633 | 100 | 0.263223 | 0.330353 | 0.330687 | 0.067464 | 0.052844 |
| nq | qrels_window | 2681468 | 5000 | 100 | 0.960000 | 1.000000 | 1.000000 | 0.040000 | 0.178990 |
| quora | qrels_window | 522931 | 5000 | 100 | 0.990865 | 0.999825 | 0.999825 | 0.008960 | 0.031345 |
| scidocs | qrels_window | 25657 | 5000 | 100 | 0.465500 | 0.545000 | 0.545000 | 0.079500 | 0.057609 |
| scifact | qrels_window | 5183 | 5000 | 100 | 0.929667 | 0.980000 | 0.980000 | 0.050333 | 0.067044 |
| trec-covid | qrels_window | 171332 | 5000 | 50 | 0.323001 | 0.420869 | 0.420869 | 0.097868 | 0.184045 |
| webis-touche2020 | qrels_window | 382545 | 5000 | 49 | 0.932678 | 0.969030 | 0.969030 | 0.036352 | 0.019575 |

## Interpretation

- The strict comparison here is within the same PostgreSQL-read window:
  lexical baseline versus BM25v exact/integrated fused.
- `BM25v integrated tail 0.10` is the default readiness signal because it
  exercises the mutable-tail repair path that must preserve exact fused parity
  before public API work.
- If `Overlap vs exact` is below `1.0`, the next engineering task is to connect
  the accepted `BM25VU5` compact-proof/source-union path to the readiness
  evaluator or make the current integrated path exact before public API work.
- This report should be updated before BM25v public API design starts. If the
  q100 gate is stable, the next gate is the same script with
  `--query-limit 300`.

## Evidence Artifact

- `/Users/leask/Documents/II/psql_bm25s/docs/performance/data/diagnostics/bm25v-pg-readiness-q100-current.json`
