# Index Maintenance Benchmark

Date: 2026-03-23

## Scope

This benchmark compares two maintenance modes of the same
`psql_bm25s` build on the same local PostgreSQL instance:

- default automatic maintenance: `auto_maintain = true`
- legacy manual mode: `auto_maintain = false`

The benchmark setup was:

- 5,000 initial documents
- 100 inserted documents
- 100 updated documents
- 200 measured queries
- `top_k = 20`
- `int4[]` / `psql_bm25s_search_ids_result(...)`

Raw output is stored in
[`benchmarks/diagnostics/auto-maintenance-2026-03-23.json`](/Users/leask/Documents/II/psql_bm25s/benchmarks/diagnostics/auto-maintenance-2026-03-23.json).

## Results

| Mode | Phase | Avg ms | P50 ms | P95 ms | QPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Manual | Before writes | 0.0431 | 0.0324 | 0.0862 | 23186.21 |
| Auto | Before writes | 0.0416 | 0.0394 | 0.0463 | 24042.60 |
| Manual | After insert + refresh | 0.0516 | 0.0410 | 0.0880 | 19387.22 |
| Auto | After insert | 0.0447 | 0.0398 | 0.0701 | 22366.89 |
| Manual | After update + refresh | 0.0755 | 0.0407 | 0.1265 | 13241.38 |
| Auto | After update | 0.0446 | 0.0400 | 0.0662 | 22438.85 |

Write-side timing:

- manual insert batch: `2.57 ms`
- automatic insert batch: `787.57 ms`
- manual update batch: `2.32 ms`
- automatic update batch: `825.57 ms`

Behavioral difference:

- manual mode query after insert: `psql_bm25s index is stale`
- manual mode query after update: `psql_bm25s index is stale`
- automatic mode query after insert: succeeds immediately
- automatic mode query after update: succeeds immediately

## Interpretation

The important result is that the query path stayed in the same class of
latency and throughput after adding automatic maintenance. The hot
retrieval path still uses the same cached deserialized index state.

The cost moved to writes, which is intentional for this first slice.
`auto_maintain = true` currently performs a full rebuild after each
write statement that changes corpus statistics. That is much slower than
the old stale-then-refresh mode for both inserts and updates, but it
preserves:

- exact query semantics after `INSERT` / `UPDATE`
- normal PostgreSQL index storage and WAL behavior
- backend-local cache correctness through persisted cache epochs

The main remaining limitation is `DELETE`: query-time visibility stays
correct, but exact corpus statistics after deletes are still not eagerly
maintained.
