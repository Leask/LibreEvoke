# Index Maintenance Benchmark

Date: 2026-03-23

## Scope

This benchmark compares the current v2 maintenance variants of the same
`psql_bm25s` build on the same local PostgreSQL instance:

- default automatic maintenance: `auto_maintain = true`
- legacy manual mode: `auto_maintain = false`
- threshold-deferred automatic maintenance:
  `auto_rebuild_threshold > 0`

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
| Manual | Before writes | 0.0590 | 0.0429 | 0.0895 | 16935.36 |
| Auto | Before writes | 0.0480 | 0.0412 | 0.0774 | 20854.36 |
| Manual | After insert + refresh | 0.0612 | 0.0472 | 0.1078 | 16335.32 |
| Auto | After insert | 0.0592 | 0.0493 | 0.1038 | 16894.41 |
| Threshold auto | After insert | 0.0458 | 0.0419 | 0.0662 | 21828.13 |
| Manual | After update + refresh | 0.1106 | 0.0451 | 0.1465 | 9041.55 |
| Auto | After update | 0.0474 | 0.0417 | 0.0695 | 21111.55 |
| Threshold auto | After update | 0.0458 | 0.0404 | 0.0789 | 21841.84 |
| Manual | After delete, before vacuum | 0.0467 | 0.0402 | 0.0797 | 21418.18 |
| Auto | After delete, before vacuum | 0.0500 | 0.0425 | 0.0876 | 20015.78 |
| Manual | After delete + refresh | 0.0556 | 0.0424 | 0.0913 | 17979.63 |
| Auto | After delete + vacuum | 0.0486 | 0.0421 | 0.0767 | 20565.65 |

Write-side timing:

- manual insert batch + commit: `2.72 ms`
- automatic insert batch + commit: `13.01 ms`
- thresholded insert batch + commit: `2.50 ms`
- manual update batch + commit: `2.38 ms`
- automatic update batch + commit: `13.00 ms`
- thresholded update batch + commit: `2.33 ms`
- automatic insert + update in one top-level transaction: `14.17 ms`
- manual delete batch + commit: `0.96 ms`
- automatic delete batch + commit: `1.20 ms`
- manual vacuum after deletes: `4.92 ms`
- automatic vacuum after deletes: `28.18 ms`

The new auto-maintain transaction metric is important: batching an
insert and an update into one transaction now costs less than two
separate auto-maintain write batches, because the branch rebuilds once
at commit instead of once per statement.

Threshold scheduling result:

- insert-only deferred maintenance now stays deferred across reads:
  - maintenance state after insert commit:
    `rebuilds=1, pending_writes=100, pending_deletes=0, delta_records=100, delta_bytes=12000, stale=false`
  - first canonical query after that deferred insert commit:
    `2.38 ms`
  - maintenance state after the query is unchanged:
    `rebuilds=1, pending_writes=100, pending_deletes=0, delta_records=100, delta_bytes=12000, stale=false`
- update-heavy deferred maintenance remains conservative:
  - maintenance state after update commit:
    `rebuilds=1, pending_writes=98, pending_deletes=0, delta_records=0, delta_bytes=0, stale=false`
  - first canonical query after that deferred update commit:
    `10.00 ms`
  - maintenance state after the query:
    `rebuilds=2, pending_writes=0, pending_deletes=0, delta_records=0, delta_bytes=0, stale=false`

This is now the intended threshold tradeoff: pure inserts use the new
bounded persisted delta overlay and avoid first-read rebuilds; updates
still prefer exact rebuild-on-read over a riskier mutable path.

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
retrieval path still uses the same cached deserialized index state, and
the new insert-only threshold path now keeps exact reads cheap too.

The cost moved to writes and vacuum, which is intentional for this
maintenance-first slice. `auto_maintain = true` still performs exact
full rebuilds for the conservative paths, but the v2 branch now has two
important improvements on top of that:

- batched `INSERT` / `UPDATE` rebuild scheduling across one top-level
  transaction
- persisted insert-only deltas that build exact in-memory overlays
  instead of forcing first-read rebuilds

That is still slower than the old stale-then-refresh mode for writes,
but it preserves:

- exact query semantics after `INSERT` / `UPDATE`
- exact query semantics for write-then-read transactions through
  flush-on-read
- exact canonical query semantics for bounded deferred pure-insert
  states without first-read rebuilds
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

It validates that an insert-only threshold-deferred pending-write state
survives a PostgreSQL restart and that the first canonical query after
restart returns exact results through the persisted delta overlay.

## Crash And Replication Smoke

The branch now also has:

- [`scripts/test_v2_crash_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_crash_smoke.py)
- [`scripts/test_v2_replication_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_replication_smoke.py)

These validate that the same deferred insert-delta state survives:

- `pg_ctl stop -m immediate` crash recovery
- local physical replication to a hot standby

The replication smoke also verifies that a standby can answer canonical
BM25 queries exactly from the replicated deferred state without forcing
a rebuild.

## Remaining Validation Gap

The current unresolved gap is no longer basic durability for the current
insert-delta slice. The remaining future work is broader:

- richer long-run write/read benchmarking under sustained churn
- extending the same guarantees to update/delete-aware mutable
  maintenance paths
