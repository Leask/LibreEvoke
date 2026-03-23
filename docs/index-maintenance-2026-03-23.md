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
- 100 deleted documents
- 200 measured queries
- `top_k = 20`
- `int4[]` / `psql_bm25s_search_ids_result(...)`

Raw output is stored in
[`benchmarks/diagnostics/auto-maintenance-2026-03-23.json`](/Users/leask/Documents/II/psql_bm25s/benchmarks/diagnostics/auto-maintenance-2026-03-23.json).

## Results

| Mode | Phase | Avg ms | P50 ms | P95 ms | QPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Manual | Before writes | 0.0485 | 0.0403 | 0.0642 | 20620.44 |
| Auto | Before writes | 0.0493 | 0.0429 | 0.0819 | 20282.35 |
| Manual | After insert + refresh | 0.0436 | 0.0337 | 0.0897 | 22913.35 |
| Auto | After insert | 0.0451 | 0.0404 | 0.0702 | 22195.85 |
| Manual | After update + refresh | 0.0657 | 0.0441 | 0.0920 | 15210.86 |
| Auto | After update | 0.0538 | 0.0423 | 0.0908 | 18593.41 |
| Manual | After delete, before vacuum | 0.0603 | 0.0522 | 0.1056 | 16597.30 |
| Auto | After delete, before vacuum | 0.0578 | 0.0493 | 0.1035 | 17292.70 |
| Manual | After delete + refresh | 0.0641 | 0.0505 | 0.1317 | 15588.56 |
| Auto | After delete + vacuum | 0.0574 | 0.0481 | 0.1026 | 17414.91 |

Write-side timing:

- manual insert batch: `2.57 ms`
- automatic insert batch: `854.64 ms`
- manual update batch: `2.32 ms`
- automatic update batch: `794.87 ms`
- manual delete batch: `0.90 ms`
- automatic delete batch: `0.74 ms`
- manual vacuum after deletes: `4.75 ms`
- automatic vacuum after deletes: `26.40 ms`

Behavioral difference:

- manual mode query after insert: `psql_bm25s index is stale`
- manual mode query after update: `psql_bm25s index is stale`
- manual mode query after delete + vacuum: `psql_bm25s index is stale`
- automatic mode query after insert: succeeds immediately
- automatic mode query after update: succeeds immediately
- automatic mode query after delete + vacuum: succeeds immediately

## Interpretation

The important result is that the query path stayed in the same class of
latency and throughput after adding automatic maintenance. The hot
retrieval path still uses the same cached deserialized index state.

The cost moved to writes and vacuum, which is intentional for this
maintenance-first slice. `auto_maintain = true` currently performs a
full rebuild after each `INSERT` / `UPDATE` statement, and after a
normal `VACUUM` so delete-driven corpus statistics become exact again.
That is much slower than the old stale-then-refresh mode for writes, but
it preserves:

- exact query semantics after `INSERT` / `UPDATE`
- exact post-delete corpus statistics after `VACUUM`
- normal PostgreSQL index storage and WAL behavior
- backend-local cache correctness through persisted cache epochs

The main remaining limitation is immediate delete maintenance. Right
after `DELETE`, query-time visibility is already correct, but exact
corpus statistics are finalized by the next ordinary `VACUUM`, not by
the delete statement itself.
