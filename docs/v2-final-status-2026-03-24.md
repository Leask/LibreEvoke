# V2 Final Status

Date: 2026-03-24

## Scope

This document closes the current `v2/index-maintenance` roadmap.

The goal of this v2 slice was not to redesign BM25 search itself. It
was to improve index maintainability for write-heavy database usage
without giving up the current exact C query path, physical replication
compatibility, or the branch's query-first performance priorities.

## What V2 Delivers

The current v2 branch now has:

- exact persisted insert overlays
- exact persisted update overlays
- exact vacuum-driven delete tombstones
- bounded deferred maintenance with tuple-count, delta-byte, and
  churn-ratio thresholds
- exact canonical reads over bounded base-plus-delta overlay state
- persisted maintenance-state introspection
- benchmark-backed maintenance-policy recommendations
- restart, crash, and local physical-replication validation for the
  current deferred-maintenance slice
- concurrent maintenance-writer hardening plus broader concurrent stress
  coverage

This means the current branch no longer depends on manual rebuilds just
to reflect insert/update/delete churn under its supported policy modes.

## Stability Status

The current branch has passed:

- focused concurrent stability smoke
- broader concurrent stress runs
- full family soak coverage through:
  - `matrix_default_soak`
  - `matrix_cross_skew`
  - `longrun_pair`

The earlier intermittent metapage concern was narrowed in two steps:

- engine-side maintenance writers and rebuilds were serialized with a
  maintenance-only relation lock
- a later concurrent failure was traced to benchmark-harness DB-name
  collisions rather than a new engine corruption

So the remaining risk is not an unresolved known engine bug. It is the
normal risk that any future change to the maintenance path should stay
under the same stress coverage.

## Performance Status

The branch still preserves the original priority order:

- query performance first
- maintenance exactness second
- write cost may rise when needed

Current benchmark-backed guidance is:

- `query_first`
  - `eager`
- default deferred recommendation
  - `tuned_current`
- workload-specific extras still justified
  - `heavy_insert_skew`
  - `longrun_mixed_churn`

Production-shaped trace profiles were added for:

- read-heavy micro-batches
- bursty ingest
- hotset mutation
- retention cleanup

Those traces strengthened the current guidance, but did not justify a
new broad recommendation profile. `eager` remained the overall winner in
`3/4` trace families, while deferred winners still split by workload.

## Closure Boundary

The current v2 roadmap is now considered closed.

Anything beyond this point should be treated as future research or a new
roadmap, not unfinished v2 core work. In particular:

- more aggressive consolidation signals
- larger real-world churn replay
- future storage research beyond the current bounded overlay model

Those are valid next steps, but they are not blockers for calling the
current v2 slice complete.

## Pointers

Detailed supporting reports:

- [`docs/v2-merge-review-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-merge-review-2026-03-24.md)
- [`docs/v2-policy-matrix-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-policy-matrix-2026-03-24.md)
- [`docs/v2-policy-repeatability-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-policy-repeatability-2026-03-24.md)
- [`docs/v2-longrun-benchmark-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-longrun-benchmark-2026-03-24.md)
- [`docs/v2-trace-profiles-2026-03-24.md`](/Users/leask/Documents/II/psql_bm25s/docs/v2-trace-profiles-2026-03-24.md)
