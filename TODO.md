# Index Maintenance TODO

Date: 2026-03-23

This is a temporary focused roadmap for index maintenance work.

## Goal

Make `psql_bm25s` reflect table changes automatically without requiring a
manual rebuild, while keeping query throughput as the highest priority.

The intended tradeoff is:

- query performance must remain the top priority
- write-side maintenance is allowed to be slower
- physical replication safety must be preserved
- logical replication should continue to follow normal PostgreSQL rules

## Stage 1

Status: completed

Scope:

- add statement-end automatic rebuild for `INSERT` / `UPDATE`
- keep the old manual behavior available via reloption
- add explicit cache-epoch invalidation so backend-local query caches are
  rebuilt safely after automatic maintenance
- keep delete visibility-correctness unchanged

Acceptance:

- default indexes no longer require manual refresh after `INSERT` / `UPDATE`
- `auto_maintain = false` keeps the old stale/refresh behavior
- query-path benchmarks stay effectively unchanged

Result:

- implemented with default `auto_maintain = true`
- query-path benchmark stayed in the same range across both insert and
  update maintenance checks
- write cost increased sharply because the current maintenance strategy
  is a full rebuild after each write statement
- exact delete-driven corpus statistics remain a later stage

## Stage 2

Status: in progress

Scope:

- improve delete-driven maintenance so exact corpus statistics do not lag
  indefinitely behind heap visibility
- investigate safe automatic maintenance paths for delete-heavy workloads
  without sacrificing query throughput

Candidates:

- statement-level delete maintenance hooks
- internal deferred rebuild scheduling
- vacuum-driven exact maintenance improvements

Progress so far:

- ordinary `VACUUM` now rebuilds `auto_maintain = true` indexes
- delete-driven corpus statistics become exact automatically after
  vacuum
- immediate post-delete exact maintenance is still not implemented

## Stage 3

Status: pending

Scope:

- reduce the write amplification of full rebuilds
- keep the query path fast by avoiding hot-path SQL/SPI execution

Candidates:

- mutable delta segment
- immutable base plus mergeable delta design
- background or threshold-based consolidation

This stage should only proceed if it does not compromise the current
query-speed advantage.

## Stage 4

Status: pending

Scope:

- benchmark read/write tradeoffs more systematically
- validate replication, restart, and crash-recovery behavior under the
  new maintenance flow
- decide whether the default maintenance mode should remain full rebuild
  or move to a future mutable-segment design
