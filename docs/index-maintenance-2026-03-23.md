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
| Manual | Before writes | 0.1404 | 0.0960 | 0.3338 | 7123.92 |
| Auto | Before writes | 0.1004 | 0.0923 | 0.1689 | 9958.59 |
| Manual | After insert + refresh | 0.0919 | 0.0817 | 0.1519 | 10878.63 |
| Auto | After insert | 0.0784 | 0.0736 | 0.1193 | 12754.26 |
| Threshold auto | After insert | 0.0748 | 0.0655 | 0.1438 | 13365.08 |
| Manual | After update + refresh | 0.1126 | 0.0689 | 0.1621 | 8884.48 |
| Auto | After update | 0.0788 | 0.0770 | 0.1292 | 12695.93 |
| Threshold auto | After update | 0.1845 | 0.1278 | 0.3709 | 5419.72 |
| Manual | After delete, before vacuum | 0.0810 | 0.0755 | 0.1325 | 12352.90 |
| Auto | After delete, before vacuum | 0.0785 | 0.0773 | 0.1308 | 12743.97 |
| Manual | After delete + refresh | 0.0869 | 0.0765 | 0.1545 | 11502.96 |
| Auto | After delete + vacuum | 0.0795 | 0.0680 | 0.1346 | 12586.27 |
| Threshold auto | After delete + vacuum | 0.2830 | 0.2354 | 0.5714 | 3533.38 |

Write-side timing:

- manual insert batch + commit: `2.88 ms`
- automatic insert batch + commit: `16.12 ms`
- thresholded insert batch + commit: `2.57 ms`
- manual update batch + commit: `2.40 ms`
- automatic update batch + commit: `17.22 ms`
- thresholded update batch + commit: `2.92 ms`
- automatic insert + update in one top-level transaction: `24.09 ms`
- manual delete batch + commit: `0.89 ms`
- automatic delete batch + commit: `0.87 ms`
- thresholded delete batch + commit: `4.41 ms`
- manual vacuum after deletes: `6.13 ms`
- automatic vacuum after deletes: `84.92 ms`
- thresholded vacuum after deletes: `29.52 ms`

The new auto-maintain transaction metric is important: batching an
insert and an update into one transaction now costs less than two
separate auto-maintain write batches, because the branch rebuilds once
at commit instead of once per statement.

Threshold scheduling result:

- insert-only deferred maintenance now stays deferred across reads:
  - maintenance state after insert commit:
    `rebuilds=1, pending_writes=100, pending_deletes=0, delta_records=100, delta_bytes=12000, stale=false`
  - first canonical query after that deferred insert commit:
    `2.79 ms`
  - maintenance state after the query is unchanged:
    `rebuilds=1, pending_writes=100, pending_deletes=0, delta_records=100, delta_bytes=12000, stale=false`
- update-heavy deferred maintenance remains conservative:
  - maintenance state after update commit:
    `rebuilds=1, pending_writes=98, pending_deletes=0, delta_records=0, delta_bytes=0, stale=false`
  - first canonical query after that deferred update commit:
    `22.03 ms`
  - maintenance state after the query:
    `rebuilds=2, pending_writes=0, pending_deletes=0, delta_records=0, delta_bytes=0, stale=false`
- delete-heavy deferred maintenance now uses exact vacuum-driven
  tombstones:
  - maintenance state after delete + vacuum:
    `rebuilds=1, pending_writes=0, pending_deletes=95, delta_records=95, delta_bytes=380, stale=false`
  - first canonical query after that deferred delete maintenance:
    `10.32 ms`
  - maintenance state after the query is unchanged:
    `rebuilds=1, pending_writes=0, pending_deletes=95, delta_records=95, delta_bytes=380, stale=false`

This is now the intended threshold tradeoff: pure inserts use the new
bounded persisted overlay and avoid first-read rebuilds; vacuum-driven
deletes now do the same, while updates still prefer exact
rebuild-on-read over a riskier mutable path.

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
- persisted insert/delete overlays that build exact in-memory overlays
  instead of forcing first-read rebuilds

That is still slower than the old stale-then-refresh mode for writes,
but it preserves:

- exact query semantics after `INSERT` / `UPDATE`
- exact query semantics for write-then-read transactions through
  flush-on-read
- exact canonical query semantics for bounded deferred pure-insert
  states without first-read rebuilds
- exact canonical query semantics for bounded deferred delete states
  after vacuum-driven tombstone materialization
- exact post-delete corpus statistics after `VACUUM`
- normal PostgreSQL index storage and WAL behavior
- backend-local cache correctness through persisted cache epochs

The main remaining limitation is still update-heavy churn. Right after
`DELETE`, query-time visibility is already correct and exact corpus
statistics now become deferred-overlay exact after the next ordinary
`VACUUM`; updates still fall back to rebuild-on-read.

## Restart Smoke

The branch now also has a restart smoke script:

- [`scripts/test_v2_restart_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_restart_smoke.py)

It validates that threshold-deferred insert and delete states survive a
PostgreSQL restart and that the first canonical query after restart
returns exact results through the persisted overlay path.

## Crash And Replication Smoke

The branch now also has:

- [`scripts/test_v2_crash_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_crash_smoke.py)
- [`scripts/test_v2_replication_smoke.py`](/Users/leask/Documents/II/psql_bm25s/scripts/test_v2_replication_smoke.py)

These validate that the same deferred insert/delete states survive:

- `pg_ctl stop -m immediate` crash recovery for deferred inserts, plus
  checkpointed immediate-crash validation for vacuum-materialized
  tombstones
- local physical replication to a hot standby

The replication smoke also verifies that a standby can answer canonical
BM25 queries exactly from replicated deferred insert and delete states
without forcing a rebuild.

## Remaining Validation Gap

The current unresolved gap is no longer basic durability for the current
insert/delete deferred slice. The remaining future work is broader:

- richer long-run write/read benchmarking under sustained churn
- extending the same guarantees to update-aware mutable maintenance
  paths
