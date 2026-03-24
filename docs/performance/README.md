# Performance and Benchmarks

This page is the default performance entry point for `psql_bm25s`.

Date: 2026-03-21

The most important performance signal is exact read performance on the
canonical BM25 APIs:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

Those are the exact BM25 retrieval APIs and the right place to anchor
performance claims.

Raw data used by this page:

- `official-beir-ids-current-2026-03-21.json`
- `official-beir-text-current-2026-03-21.json`
- `official-beir-local-upstream-current-2026-03-21.json`
- `official-beir-local-machine-comparison-current-2026-03-21.json`

## How To Read This Section

The project has benchmarked several different things:

1. published upstream `bm25s` numbers as a public reference
2. same-machine local upstream `bm25s` versus local `psql_bm25s`
3. mutable-maintenance write/read tradeoffs
4. maintenance-policy tuning under synthetic churn
5. production-shaped churn traces

The most meaningful read-performance comparison is:

- same-machine local upstream `bm25s` versus local `psql_bm25s`

Cross-machine public comparisons are useful for "did we clear the
public bar?", but not for precise engine-efficiency claims.

## Scope

The strongest current read-performance report is based on:

- all 15 official BEIR subsets used in the upstream benchmark set
- same-machine local reruns of upstream `bm25s`
- local PostgreSQL benchmarks for:
  - `psql_bm25s ids`
  - `psql_bm25s text[]`

Benchmark scope:

- host: `localhost`
- benchmark set: all 15 official BEIR subsets from upstream
  `bm25-benchmarks`
- top-k: `1000`
- upstream path: local rerun of upstream `bm25s`
- PostgreSQL paths:
  `psql_bm25s_search_ids_result(...)` and
  `psql_bm25s_search_tokens_result(...)`

This report does not use the SQL-native ordered-scan path based on
`ORDER BY ... <=> ...`. That path is optional and is only triggered when
queries explicitly use `<=>`.

That distinction is semantic as well as performance-related:

- the `_result(...)` APIs are the canonical exact BM25 query paths used
  for the benchmark numbers on this page
- `<=>` only aligns to the same BM25 ordering when PostgreSQL executes a
  real `psql_bm25s` index scan
- outside that access-method path, `<=>` falls back to a simplified
  overlap-based operator implementation and is not the canonical BM25
  API

## Local Machine Configuration

- OS: `macOS 26.4`
- kernel: `Darwin 25.4.0`
- CPU: `Apple M2 Ultra`
- memory: `64 GiB`
- PostgreSQL: `17.9`

## Query Summary

`min`, `median`, and `max` below mean the per-dataset ratio of
`psql_bm25s QPS / local bm25s QPS` across the full 15-dataset suite:

- `min`: the weakest dataset in the suite
- `median`: the middle ratio across all 15 datasets
- `max`: the strongest dataset in the suite

| Path | Above official baseline | At or above local upstream | Min vs local upstream | Median vs local upstream | Max vs local upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ids` | `15/15` | `8/15` | `0.29x` | `1.88x` | `4.46x` |
| `text[]` | `15/15` | `8/15` | `0.37x` | `1.33x` | `3.66x` |

## Index Build Summary

`build` here means index construction time, not query latency. In other
words, this is the time spent building the BM25 index payload for the
dataset.

| Path | Total build ms | Relative to local upstream |
| --- | ---: | ---: |
| local upstream `bm25s` | `667373.55` | `1.00x` |
| `psql_bm25s ids` | `177557.39` | `0.27x` |
| `psql_bm25s text[]` | `381227.91` | `0.57x` |

## Dataset Table

| Dataset | Docs | Queries | `bm25s` official QPS | `bm25s` local QPS | `psql_bm25s ids` QPS | `ids / local bm25s` | `psql_bm25s text[]` QPS | `text[] / local bm25s` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 8,674 | 1,406 | 573.91 | 1513.39 | 1115.73 | `0.74x` | 602.43 | `0.40x` |
| `climate-fever` | 5,416,593 | 1,535 | 13.09 | 40.07 | 85.18 | `2.13x` | 53.43 | `1.33x` |
| `cqadupstack` | 457,199 | 13,145 | 170.91 | 276.21 | 518.05 | `1.88x` | 388.60 | `1.41x` |
| `dbpedia-entity` | 4,635,922 | 400 | 13.44 | 53.32 | 237.78 | `4.46x` | 117.22 | `2.20x` |
| `fever` | 5,416,568 | 6,666 | 20.19 | 37.60 | 148.83 | `3.96x` | 137.58 | `3.66x` |
| `fiqa` | 57,638 | 648 | 717.78 | 1280.28 | 1102.06 | `0.86x` | 794.43 | `0.62x` |
| `hotpotqa` | 5,233,329 | 7,405 | 20.88 | 32.54 | 116.48 | `3.58x` | 102.91 | `3.16x` |
| `msmarco` | 8,841,823 | 6,980 | 12.20 | 26.18 | 100.79 | `3.85x` | 51.38 | `1.96x` |
| `nfcorpus` | 3,633 | 323 | 1196.16 | 4953.49 | 4878.90 | `0.98x` | 1834.45 | `0.37x` |
| `nq` | 2,681,468 | 3,452 | 41.85 | 60.49 | 219.31 | `3.63x` | 198.47 | `3.28x` |
| `quora` | 522,931 | 10,000 | 272.04 | 266.61 | 532.31 | `2.00x` | 498.26 | `1.87x` |
| `scidocs` | 25,657 | 1,000 | 767.05 | 2180.66 | 1054.34 | `0.48x` | 1728.96 | `0.79x` |
| `scifact` | 5,183 | 300 | 1317.12 | 3661.23 | 1746.35 | `0.48x` | 2795.01 | `0.76x` |
| `trec-covid` | 171,332 | 50 | 85.64 | 491.49 | 188.37 | `0.38x` | 287.02 | `0.58x` |
| `webis-touche2020` | 382,545 | 49 | 60.59 | 352.43 | 103.15 | `0.29x` | 157.71 | `0.45x` |

## Readout

- The public upstream target is fully met on both PostgreSQL query
  paths: `15/15` datasets above the published baseline.
- Same-machine comparison is stricter and more meaningful. On that
  comparison, both PostgreSQL paths are at or above local upstream on
  `8/15` datasets.
- `ids` remains the better-performing PostgreSQL path. It has a higher
  median local ratio (`1.88x` vs `1.33x`) and better worst-case
  behavior than `text[]`.
- The remaining losses are concentrated on lighter or very high-QPS
  workloads such as `arguana`, `scidocs`, `scifact`, `trec-covid`, and
  `webis-touche2020`. These are the cases where fixed PostgreSQL
  overhead still dominates.
- Heavier corpora amortize PostgreSQL overhead much better. `ids`
  clearly beats local upstream on `climate-fever`, `dbpedia-entity`,
  `fever`, `hotpotqa`, `msmarco`, `nq`, and `quora`.
- Index build is already in good shape. Total build time is much lower
  than local upstream for both PostgreSQL paths, especially `ids`.

## Practical Conclusion

- If the goal is "meet or beat the published upstream benchmark
  baseline", the answer is yes for both `ids` and `text[]`.
- If the goal is "beat local upstream on the same machine everywhere",
  the answer is not yet.
- If throughput is the priority today, the recommended path is still
  `int4[]` plus `psql_bm25s_search_ids_result(...)`.
- The newer `<=>` path should be read as a SQL integration feature, not
  as the main benchmark path. It is only used when queries explicitly
  ask for `ORDER BY column <=> query ASC LIMIT k`.

## Other Performance Topics

Read performance is the default focus on this page. For the other
performance slices, use:

- [Mutable Maintenance Benchmarks](mutable-maintenance-benchmarks.md)
- [Maintenance Policy Tuning](maintenance-policy-tuning.md)

Archived supporting material for this page is stored in:

- [`data/canonical/`](data/canonical/)
- [`data/diagnostics/`](data/diagnostics/)
