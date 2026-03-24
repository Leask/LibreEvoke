# Read Performance

This page summarizes the exact read-performance story for
`psql_bm25s`.

The canonical benchmark path is:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

These are the exact BM25 retrieval APIs and the right place to anchor
performance claims.

## Scope

The strongest current read-performance report is based on:

- all 15 official BEIR subsets used in the upstream benchmark set
- same-machine local reruns of upstream `bm25s`
- local PostgreSQL benchmarks for:
  - `psql_bm25s ids`
  - `psql_bm25s text[]`

Primary source report:

- [`reports/read-performance-status.md`](reports/read-performance-status.md)

## Summary Table

| Path | Public upstream baseline | Same-machine local upstream |
| --- | --- | --- |
| `ids` | `15/15` datasets above published baseline | median `1.88x`, range `0.29x` to `4.46x` |
| `text[]` | `15/15` datasets above published baseline | median `1.33x`, range `0.37x` to `3.66x` |

## Practical Read

- the public benchmark bar is cleared on both exact PostgreSQL query
  paths
- same-machine comparison is stricter and more meaningful
- `ids` remains the stronger PostgreSQL path
- `text[]` is viable and benchmarked, but it remains somewhat more
  workload-sensitive
- `<=>` is a useful SQL-native ordered retrieval surface, but it is not
  the main benchmark path

## Build-Time Note

Build time is also strong relative to local upstream:

| Path | Relative build time vs local upstream |
| --- | ---: |
| `psql_bm25s ids` | `0.27x` |
| `psql_bm25s text[]` | `0.57x` |

Supporting archived material is stored in:

- [`reports/read-performance-status.md`](reports/read-performance-status.md)
- [`data/canonical/`](data/canonical/)
- [`data/diagnostics/`](data/diagnostics/)
