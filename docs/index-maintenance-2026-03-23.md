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
| Manual | Before writes | 0.0597 | 0.0445 | 0.0968 | 16737.91 |
| Auto | Before writes | 0.0457 | 0.0405 | 0.0618 | 21905.15 |
| Manual | After insert + refresh | 0.0525 | 0.0417 | 0.0960 | 19060.64 |
| Auto | After insert | 0.0435 | 0.0399 | 0.0619 | 22984.02 |
| Manual | After update + refresh | 0.0476 | 0.0401 | 0.0659 | 21021.20 |
| Auto | After update | 0.0510 | 0.0405 | 0.0830 | 19612.36 |
| Manual | After delete, before vacuum | 0.0420 | 0.0394 | 0.0569 | 23816.40 |
| Auto | After delete, before vacuum | 0.0459 | 0.0409 | 0.0795 | 21780.78 |
| Manual | After delete + refresh | 0.0703 | 0.0535 | 0.1166 | 14225.72 |
| Auto | After delete + vacuum | 0.0503 | 0.0410 | 0.0936 | 19900.08 |

Write-side timing:

- manual insert batch + commit: `3.64 ms`
- automatic insert batch + commit: `11.91 ms`
- manual update batch + commit: `2.37 ms`
- automatic update batch + commit: `12.49 ms`
- automatic insert + update in one top-level transaction: `14.56 ms`
- manual delete batch + commit: `0.74 ms`
- automatic delete batch + commit: `0.81 ms`
- manual vacuum after deletes: `4.91 ms`
- automatic vacuum after deletes: `26.22 ms`

The new auto-maintain transaction metric is important: batching an
insert and an update into one transaction now costs less than two
separate auto-maintain write batches, because the branch rebuilds once
at commit instead of once per statement.

Threshold scheduling result:

- thresholded insert batch + commit: `2.44 ms`
- maintenance state after the deferred commit:
  `rebuilds=1, pending_writes=100, pending_deletes=0, stale=false`
- first canonical query after that deferred commit: `10.84 ms`
- maintenance state after that query:
  `rebuilds=2, pending_writes=0, pending_deletes=0, stale=false`

This is the intended tradeoff for threshold mode: commit becomes cheaper
than the eager exact-rebuild mode, but the first canonical query after a
deferred write absorbs the rebuild cost before returning exact results.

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
maintenance-first slice. `auto_maintain = true` still performs exact
full rebuilds, but on the v2 branch it now batches `INSERT` / `UPDATE`
work across one top-level transaction and only flushes early when that
same transaction tries to read through the index. That is still slower
than the old stale-then-refresh mode for writes, but it preserves:

- exact query semantics after `INSERT` / `UPDATE`
- exact query semantics for write-then-read transactions through
  flush-on-read
- exact post-delete corpus statistics after `VACUUM`
- normal PostgreSQL index storage and WAL behavior
- backend-local cache correctness through persisted cache epochs

The main remaining limitation is immediate delete maintenance. Right
after `DELETE`, query-time visibility is already correct, but exact
corpus statistics are finalized by the next ordinary `VACUUM`, not by
the delete statement itself.

## Restart Smoke

The branch now also has a restart smoke script:

- [`scripts/test_v2_restart_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_restart_smoke.py)

It validates that a threshold-deferred pending-write state survives a
PostgreSQL restart and that the first canonical query after restart
flushes the rebuild and returns exact results.
