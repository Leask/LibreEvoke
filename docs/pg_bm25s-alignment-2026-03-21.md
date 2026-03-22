# `pg_bm25s` Alignment Report

This report records the final performance and design alignment work
done against the separate `pg_bm25s` implementation in
`~/Documents/II/pg_bm25s`.

It is not a general project overview. The focus here is narrower:

- what `pg_bm25s` does differently
- which parts were worth adopting into `psql_bm25s`
- what happened after those parts were implemented and benchmarked
- which ideas were intentionally not adopted

## Scope

Compared codebases:

- `psql_bm25s`
- `pg_bm25s`
- `pg_bm25s` branch `perf/term-id-resolution`

Validation done in this alignment round:

- source-level comparison of both projects
- implementation of the useful planner / AM integration ideas inside
  `psql_bm25s`
- regression coverage for the new SQL path
- same-machine PostgreSQL benchmark runs on localhost

Raw benchmark files for this round:

- `benchmarks/diagnostics/native-orderby-focus-topk1000-2026-03-21.json`
- `benchmarks/diagnostics/native-orderby-focus-topk10-2026-03-21.json`

## What Was Worth Learning

The useful ideas from `pg_bm25s` were all in the PostgreSQL integration
layer, not in the core retrieval engine:

1. Native ordered scan support through `<=>` and `amgettuple`
2. Correct ordered-scan executor contract on PostgreSQL 17:
   `xs_orderbyvals`, `xs_orderbynulls`, `xs_recheckorderby = false`
3. Real planner-visible SQL integration instead of function-only search

Those ideas are now implemented in `psql_bm25s`.

What was explicitly not adopted:

- SPI-heavy search execution
- heap-table-backed terms / postings storage
- query-time SQL joins as the main retrieval path
- phrase verification by re-reading and re-tokenizing stored documents
- generic CTID-hash accumulation in place of the existing dense doc-id
  workspace

Those parts are either slower than the current `psql_bm25s` core path or
solve problems that `psql_bm25s` already solves better.

## What Changed in `psql_bm25s`

This alignment pass added:

- native `<=>` operators for `int4[]` and `text[]`
- ordered scans through the `psql_bm25s` access method
- PostgreSQL 17 ordered-scan state handling
- regression coverage for
  `ORDER BY ... <=> ... ASC LIMIT ...`

That means `psql_bm25s` now supports both:

- high-throughput function/result APIs
- SQL-native ranked retrieval through the planner

## Benchmark Result

The new native ordered scan path is useful for SQL integration, but it
is not the fastest query path in `psql_bm25s`.

### `top_k = 1000`

Same-machine localhost benchmark, focused on two representative BEIR
subsets.

| Dataset | Local upstream `bm25s` QPS | `psql_bm25s` ids result QPS | `psql_bm25s` ids `<=>` QPS | ids `<=>` vs ids result | `psql_bm25s` text result QPS | `psql_bm25s` text `<=>` QPS | text `<=>` vs text result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 1507.42 | 887.57 | 73.27 | 0.08x | 1107.07 | 13.55 | 0.01x |
| `scifact` | 3454.73 | 3104.14 | 514.53 | 0.17x | 2464.90 | 105.82 | 0.04x |

### `top_k = 10`

Same-machine localhost benchmark, `scifact`.

| Dataset | Local upstream `bm25s` QPS | `psql_bm25s` ids result QPS | `psql_bm25s` ids `<=>` QPS | ids `<=>` vs ids result | `psql_bm25s` text result QPS | `psql_bm25s` text `<=>` QPS | text `<=>` vs text result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scifact` | 9451.81 | 4282.78 | 3120.54 | 0.73x | 10004.81 | 2663.38 | 0.27x |

## What the Numbers Mean

The alignment result is clear:

- The native `<=>` path works correctly.
- It is only used when queries explicitly contain
  `ORDER BY ... <=> ... ASC LIMIT ...`.
- It does not change the execution path of
  `psql_bm25s_search_*_result(...)` or `psql_bm25s_search_*`.
- `psql_bm25s_search_*_result(...)` remains the canonical exact BM25
  API.
- `<=>` is only semantically aligned with exact BM25 when PostgreSQL
  actually runs the `psql_bm25s` index AM ordered-scan path.
- Outside that access-method path, `<=>` falls back to a simplified
  overlap-based distance operator and should not be treated as fully
  equivalent to `psql_bm25s_search_*_result(...)`.
- The planner does use the `psql_bm25s` index for ordinary
  `ORDER BY ... LIMIT ...` queries on the tested datasets.
- But the native ordered scan is slower than the existing
  `psql_bm25s_search_*_result(...)` path.

This is not a BM25-core problem. It is a PostgreSQL execution-path
problem.

The main reason is that the ordered scan path returns hits one tuple at a
time through the executor, while the existing `_result(...)` functions
return the entire top-k result in one composite row with two arrays.

That difference matters a lot:

- with `top_k = 1000`, tuple-by-tuple executor overhead dominates
- with `top_k = 10`, the gap narrows, especially on `int4[]`
- even at `top_k = 10`, the `_result(...)` path is still faster

So the ordered scan is a SQL ergonomics feature, not a benchmark-path
replacement.

## Planner Status

On the focused datasets used in this alignment round, the default plan
already used the `psql_bm25s` index:

- `arguana`: default `ORDER BY <=>` plan used `Index Scan`
- `scifact`: default `ORDER BY <=>` plan used `Index Scan`

That means there is no immediate evidence that a custom cost model is
the next high-value task. The main remaining cost is in executor tuple
materialization and per-hit scan overhead, not planner refusal.

## Final Design Position

After implementing and testing the useful ideas from `pg_bm25s`, the
alignment conclusion is:

- `psql_bm25s` should keep its current cached serialized-index core
  design
- `psql_bm25s_search_ids_result(...)` and
  `psql_bm25s_search_tokens_result(...)` should remain the preferred
  high-throughput API
- native `<=>` support should stay, because it makes the extension more
  usable inside ordinary SQL
- `pg_bm25s` should continue to be treated mainly as a reference for SQL
  surface and planner/operator integration, not as a retrieval-engine
  architecture to copy

## Practical Recommendation

Use:

- `psql_bm25s_search_ids_result(...)` for the fastest `int4[]` retrieval
- `psql_bm25s_search_tokens_result(...)` for the fastest `text[]`
  retrieval
- `ORDER BY column <=> query ASC LIMIT k` when SQL-native ranked queries
  are more important than absolute throughput

Do not assume that adding more `pg_bm25s`-style AM plumbing will improve
the main benchmark path. After this alignment round, that is no longer
the evidence-based direction.
