# Mutable Index Maintenance

This page documents the current mainline maintenance design.

## Goal

Reflect `INSERT`, `UPDATE`, and `DELETE` automatically while keeping:

- exact canonical reads
- PostgreSQL durability and physical replication compatibility
- query throughput as the highest-priority constraint

## Mainline Behavior

With `auto_maintain = true`:

- `INSERT` and `UPDATE` are reflected automatically
- repeated writes in one top-level transaction are batched
- deferred maintenance may remain pending within configured bounds
- canonical reads remain exact through a bounded base-plus-delta overlay
- `DELETE` stays visibility-correct immediately
- normal `VACUUM` materializes exact delete tombstones

With `auto_maintain = false`:

- `INSERT` and `UPDATE` mark the index stale
- canonical reads refuse to run on stale indexes
- `DELETE` remains queryable until `VACUUM`
- `VACUUM` marks the index stale
- `psql_bm25s_refresh_index(...)` or `REINDEX INDEX` restores exact
  queryability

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

- `auto_rebuild_threshold`
- `auto_rebuild_delta_bytes`
- `auto_rebuild_churn_ratio`

These bound how much deferred state can accumulate before consolidation.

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

Representative benchmark summaries are collected in
[Mutable Maintenance Benchmarks](performance/mutable-maintenance-benchmarks.md).
The archived detailed checkpoint report is stored in
[`performance/reports/index-maintenance-benchmark.md`](performance/reports/index-maintenance-benchmark.md).

## Current Limitation

PostgreSQL still does not provide a direct statement-end delete hook for
exact corpus-statistics maintenance. Exact post-delete corpus statistics
therefore synchronize through normal `VACUUM`.
