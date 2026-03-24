# V2 Index Maintenance TODO

Date: 2026-03-24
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

Status: completed for bounded insert, update, and delete overlays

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

Delivered:

- threshold-deferred pure inserts now persist delta records inside the
  index relation
- canonical queries no longer rebuild on first read when the pending
  write set is a pure insert delta
- the branch reconstructs an exact in-memory base-plus-delta overlay for
  those insert-only states and reuses the normal C retrieval path on top
  of that overlay
- threshold-deferred deletes now persist exact tombstone records during
  normal `VACUUM`
- canonical queries no longer rebuild on first read when the pending
  state is a bounded pure-delete or insert-plus-delete overlay
- threshold-deferred updates now persist the new-version document value
  inside the same delta area used by deferred inserts
- canonical queries no longer rebuild on first read when the pending
  state is a bounded update overlay
- the branch identifies replaced older documents by following heap
  update chains to their latest tuple versions during overlay build

Observed result:

- insert-heavy deferred maintenance now shifts cost away from both
  commit and the first canonical query
- delete-heavy deferred maintenance now shifts cost away from immediate
  rebuilds and into vacuum-driven tombstone materialization
- update-heavy deferred maintenance now uses the same exact overlay
  path as inserts instead of forcing first-read rebuilds

## Stage 4

Status: completed for threshold-bounded overlay consolidation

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

Delivered:

- `auto_rebuild_threshold` now bounds overlay growth for the persisted
  insert/update/delete path
- `auto_rebuild_delta_bytes` can now force earlier consolidation when
  the persisted delta payload grows faster than tuple counts suggest
- `auto_rebuild_churn_ratio` can now force earlier consolidation on
  smaller or high-churn corpora before either tuple count or delta bytes
  becomes large
- once pending write/delete counters cross the configured threshold, the
  branch consolidates back into one exact rebuilt base index
- maintenance state exposes both pending counters and persisted delta
  size so the consolidation boundary is visible

Observed result:

- steady-state query throughput stays in the same band after deferred
  insert maintenance
- thresholded insert commits and first reads are both materially cheaper
  than the earlier flush-on-read rebuild behavior

## Stage 5

Status: completed for the current deferred insert/update/delete slice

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
- isolated immediate-crash recovery smoke test for threshold-deferred
  insert and update deltas, plus checkpointed crash validation for
  vacuum-materialized tombstones, in `scripts/test_v2_crash_smoke.py`
- isolated physical-replication smoke test for threshold-deferred insert
  and update deltas plus vacuum-driven tombstones in
  `scripts/test_v2_replication_smoke.py`
- focused maintenance benchmark coverage in
  `scripts/benchmark_auto_maintenance.py`
- documented maintenance-state and thresholded insert-vs-update-vs-delete
  behavior

Observed result:

- deferred insert/update delta state now survives clean restart,
  immediate crash recovery, and local physical replication in smoke
  coverage
- deferred delete tombstone state now survives clean restart and local
  physical replication, and passes checkpointed immediate-crash
  validation after vacuum materialization
- canonical reads on standby stay exact without requiring a rebuild,
  because the replicated deferred state uses the same bounded delta
  overlay path as primary reads
- the branch still needs broader long-run benchmarking in future work,
  but the core durability and replication contract for the current v2
  slice is now covered

The branch should not move past stage 5 without proving that the v2
design still protects the current read-path advantage.

## Current Status

Status: current v2 roadmap complete

The current v2 roadmap is complete for:

- exact persisted insert overlays
- exact persisted update overlays
- exact vacuum-driven delete tombstones
- bounded threshold consolidation
- restart / crash / replication coverage for the current slice

## Future Work

The next meaningful work is no longer basic update-aware mutability for
the current slice. The remaining work is broader:

- ordered next step:
  - completed: expose benchmark-backed workload presets through
    `psql_bm25s_recommend_maintenance_policy(...)`
- ordered next step:
  - completed: broaden the local policy benchmark from point sweeps to
    a multi-scenario matrix
- ordered next step:
  - completed: add repeatability validation for the local policy matrix
- ordered next step:
  - completed: add a heavier long-run mixed-churn checkpoint and expose
    it as an explicit recommendation profile
- ordered next step:
  - completed: expose the strongest repeatable insert-skew deferred
    preset as an explicit recommendation profile
- ordered next step:
  - completed: validate targeted 5-repeat update-skew and delete-skew
    follow-ups before adding more explicit profiles
- broader long-run churn benchmarks under heavier mixed
  insert/update/delete workloads
  - a parameterized harness now exists in `scripts/benchmark_v2_churn.py`
  - a first heavier 10k-document checkpoint now exists in
    `benchmarks/diagnostics/v2-churn-heavy-2026-03-24.json`
  - the harness can now also take explicit `--mode` policy presets
  - an initial preset sweep now exists in
    `benchmarks/diagnostics/v2-policy-sweep-2026-03-24.json`
  - a repeatable long-run mixed checkpoint now exists in
    `benchmarks/diagnostics/v2-longrun-profiles-2026-03-24.json`
- more aggressive consolidation policies once overlay size or churn
  ratios grow beyond the current tuple-count, delta-byte, and churn-ratio
  threshold model
- investigate the intermittent `invalid psql_bm25s index metapage`
  failure that still appears under concurrent heavy benchmark pressure
  - narrowed and addressed by serializing maintenance writers and
    rebuilds with a maintenance-only relation lock
  - follow-up should keep this under stress coverage rather than treat
    it as a closed-and-forgotten issue
  - focused smoke coverage exists in
    `scripts/test_v2_concurrent_stability_smoke.py`
- broader stress coverage exists in
  `scripts/test_v2_concurrent_stability_stress.py`
- broader family coverage now exists in
  `scripts/test_v2_concurrent_stability_families.py`
- broader stress runs now passed with:
    - `rounds=2, repeat_count=2`
    - `rounds=3, repeat_count=3`
    - `rounds=5, repeat_count=3`
    - `rounds=6, repeat_count=4`
    - cross-skew pairs at `rounds=3, repeat_count=3`
    - full default family set:
      - `matrix_default_soak`
      - `matrix_cross_skew`
      - `longrun_pair`
  - a later concurrent failure was traced to benchmark harness DB-name
    collisions, not to a new engine-level metapage failure
  - the stress harness now uses a unique `run_id` per matrix process so
    concurrent pressure runs do not share benchmark DB names
- production-shaped churn traces now exist for:
  - read-heavy micro-batches
  - bursty ingest
  - hotset mutation
  - retention cleanup
  - current result: no new broad recommendation profile is justified
    yet, because deferred winners still split by trace family
- future storage research only if it preserves the current exact C read
  path advantage
