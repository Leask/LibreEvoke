# V2 Index Maintenance TODO

Date: 2026-03-23
Branch: `v2/index-maintenance`

This is a focused roadmap for the v2 index-storage work. It replaces the
older maintenance TODO and is intentionally narrower.

## Goal

Make `psql_bm25s` reflect database inserts, updates, and deletes
automatically without requiring manual rebuilds, while keeping query
throughput as the highest-priority constraint.

The guiding tradeoff is:

- query performance must stay first
- write-side maintenance may be slower if necessary
- exact BM25 semantics must remain aligned with the current core
- physical durability and physical replication safety must be preserved

## Invariants

These points are not negotiable for v2:

- keep the current canonical exact BM25 query path in native C
- do not fall back to SQL/SPI in the hot retrieval path
- do not silently change BM25 scoring semantics
- keep the index as ordinary PostgreSQL index storage with WAL
- prefer immutable or append-friendly structures over fully mutable
  postings if that helps preserve read performance

## Stage 1

Status: completed

Scope:

- add exact corpus-statistics payload to the serialized index format
- keep the current query path unchanged
- prove that the new format still passes unit and PostgreSQL integration
  tests

Delivered:

- storage version `2`
- serialized per-posting term frequencies
- serialized per-document document lengths
- serialized per-term document frequencies
- backward-compatible deserialization of version `1` and `2`
- fix for relation-option default handling during `CREATE INDEX`

Observed result:

- the branch is green again:
  - `ctest --test-dir build_tmp --output-on-failure`
  - `make installcheck PG_CONFIG=/opt/homebrew/opt/postgresql@17/bin/pg_config`
- direct builder payloads and index-relation payloads now agree again
- the core now has a validated exact-stats re-scoring path that matches
  the current precomputed path in unit tests
- query throughput stayed in the same range on the maintenance
  checkpoint benchmark
- on-disk index payload size increased, as expected

## Stage 2

Status: completed

Scope:

- define a safe dirty-state model for automatic maintenance beyond
  statement-end full rebuild
- keep cache invalidation and visibility semantics explicit
- decide where exact-stats re-scoring should be used, if at all, without
  regressing the default read path

Candidates:

- threshold-based rebuild scheduling
- persisted maintenance-state metadata
- explicit transition rules between exact, dirty, and merged states

Delivered so far:

- persisted maintenance-state metadata on the metapage:
  - `pending_write_tuples`
  - `pending_delete_tuples`
  - `rebuild_count`
- SQL introspection through
  `psql_bm25s_index_maintenance_state(regclass)`
- in-place `psql_bm25s_refresh_index(...)` rebuilds that preserve the
  maintenance-state timeline for the same index relation
- top-level transaction batching for automatic `INSERT` / `UPDATE`
  rebuilds
- exact flush-on-read when a transaction writes and then queries the
  same index before commit
- threshold-based deferred rebuild scheduling through
  `auto_rebuild_threshold`
- exact flush-on-read after threshold-deferred commits

Acceptance:

- no hidden semantic drift for canonical queries
- no accidental stale reads after write-side maintenance
- no measurable regression in the current fast query path

Observed result:

- exact canonical queries still pass regression and benchmark checks
- commit-time write amplification can now be reduced intentionally
  without exposing stale query answers
- restart smoke validation now covers deferred pending-write state and
  flush-on-read recovery

## Stage 3

Status: pending

Scope:

- prototype immutable base index plus mergeable delta segment storage
- keep exact query semantics while avoiding full rebuild on every write

Candidates:

- append-only delta postings
- delete bitmap or tombstone tracking
- bounded query-time combination of base and delta

Acceptance:

- automatic writes no longer require full rebuild for every insert or
  update
- canonical `_result(...)` queries remain exact
- query throughput stays competitive with the current branch

## Stage 4

Status: pending

Scope:

- add threshold merge / consolidation
- bound delta growth so read performance stays predictable

Candidates:

- merge on delta document count
- merge on delta byte size
- merge on deleted-document ratio
- merge on vacuum or explicit maintenance trigger

Acceptance:

- read latency remains stable as writes accumulate
- merge policy is visible and testable
- large delete batches do not permanently degrade query speed

## Stage 5

Status: pending

Scope:

- benchmark read/write tradeoffs across the v2 path
- validate restart, crash recovery, and replication behavior under the
  new layout

Required validation:

- focused query-throughput comparison against the pre-v2 branch
- insert/update/delete-heavy benchmarks
- restart and crash-recovery smoke tests
- physical replication semantics review

Delivered so far:

- isolated restart smoke test for threshold-deferred maintenance in
  `scripts/test_v2_restart_smoke.py`

The branch should not move past stage 5 without proving that the v2
design still protects the current read-path advantage.
