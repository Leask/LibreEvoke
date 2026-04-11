# Mutable Index Maintenance

This page documents the current mainline maintenance design.

## Goal

Reflect `INSERT`, `UPDATE`, and `DELETE` automatically while keeping:

- exact canonical reads
- PostgreSQL durability and physical replication compatibility
- query throughput as the highest-priority constraint

## Mainline Behavior

With `consistency = 'realtime'` or `consistency = 'eventual'`:

- `INSERT` and `UPDATE` are reflected automatically
- repeated writes in one top-level transaction are batched
- deferred maintenance may remain pending within configured bounds
- canonical reads remain exact through a bounded base-plus-delta overlay
- `DELETE` stays visibility-correct immediately
- normal `VACUUM` materializes exact delete tombstones

The default consistency is realtime. Query-first eventual behavior is opt-in
and is documented separately in
[Query-First Eventual Maintenance](query-first-eventual-maintenance.md).

With `consistency = 'manual'`:

- `INSERT` and `UPDATE` mark the index stale
- canonical reads emit a stale-index `NOTICE` and continue against the current
  base index
- `DELETE` remains queryable until `VACUUM`
- `VACUUM` marks the index stale
- `psql_bm25s_refresh_index(...)` or `REINDEX INDEX` restores exact
  query freshness

## Current Design Pieces

### 1. Exact-stats payload

Stored in the serialized format:

- per-posting term frequency
- per-document document length
- per-term document frequency

### 2. Persisted maintenance metadata

Tracked on the metapage:

- `pending_write_tuples`
- `pending_delete_tuples`
- `rebuild_count`

### 3. Threshold-bounded deferred maintenance

Reloptions:

- `consistency`
- `foreground_rebuild`
- `auto_rebuild_threshold`
- `auto_rebuild_delta_bytes`
- `auto_rebuild_churn_ratio`
- `query_overlay_max_records`
- `query_overlay_max_bytes`
- `query_overlay_timeout_ms`
- `background_maintain`
- `background_maintain_cooldown_ms`
- `background_maintain_max_indexes`

These bound how much deferred state can accumulate before consolidation.
The query overlay limits are applied only when `consistency = 'eventual'` is
explicitly enabled.

For a full `CREATE INDEX ... WITH (...)` reference, including defaults and
recommended parameter combinations, see [Index Parameters](index-parameters.md).

### 4. Exact bounded overlays

Current exact overlay path supports:

- persisted insert deltas
- persisted update deltas
- vacuum-materialized delete tombstones

Canonical reads can stay exact without forcing immediate full rebuilds
as long as the pending state remains within configured limits.

### 5. Stability hardening

The maintenance path has dedicated coverage for:

- restart
- crash recovery
- physical replication
- concurrent writer stress

## Recommendation Helper

Use:

- `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
- `psql_bm25s_index_maintenance_policy_details(regclass)`
- `psql_bm25s_maintain_index(regclass)`
- `psql_bm25s_try_maintain_index(regclass)`
- `psql_bm25s_maintain_due_indexes(max_indexes integer DEFAULT 1)`

Current profiles:

- `query_first`
- `balanced`
- `small_mixed_churn`
- `heavy_mixed_churn`
- `heavy_insert_skew`
- `longrun_mixed_churn`
- `write_tolerant_query_first`

These are benchmark-backed recommendations, not universal truths. They
are intended to guide tuning without silently changing semantics.

`psql_bm25s_maintain_index(...)` is the explicit convergence entry point for
stale-tolerant policies. It rebuilds only when pending or stale state exists
and otherwise returns a no-op result.

`psql_bm25s_try_maintain_index(...)` is safer for unattended schedulers. It does
not wait for locks. Under query-first eventual policy with
`foreground_rebuild = false`, it stages the replacement index payload before the
swap. Append-only delta records that arrive during staging are carried forward
after the swap. If the short swap lock is busy or the concurrent change is not
tail-compatible, it returns a retryable no-op result.

`psql_bm25s_maintain_due_indexes(...)` is the database-wide scheduler helper. It
only scans indexes that explicitly opted into query-first eventual behavior and
disabled foreground rebuilds.

`psql_bm25s_index_maintenance_policy_details(...)` reports the extended
reloptions for query-first eventual policies. The older
`psql_bm25s_index_maintenance_policy(...)` output remains stable.

Representative benchmark summaries are collected in
[Mutable Maintenance Benchmarks](performance/mutable-maintenance-benchmarks.md).
The archived detailed checkpoint report is stored in
[`performance/reports/index-maintenance-benchmark.md`](performance/reports/index-maintenance-benchmark.md).

For the larger storage-format direction behind a more PostgreSQL-concurrent
maintenance design, see
[Online Maintenance Future Plan](online-maintenance-future-plan.md).

## Current Limitation

PostgreSQL still does not provide a direct statement-end delete hook for
exact corpus-statistics maintenance. Exact post-delete corpus statistics
therefore synchronize through normal `VACUUM`.
