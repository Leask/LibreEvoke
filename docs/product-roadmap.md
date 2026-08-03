# Product Roadmap

Status: single active engineering planning authority.

The current product design is defined by the
[Convergent Segmented Index](convergent-segmented-index.md). This roadmap keeps
only work that remains open after the qualified convergent-index milestone.
Historical plans and issue ledgers belong under `docs/archive/` or
`docs/research-sae/` and are not active implementation authorities.

## Release Closure

- [x] Freeze a clean candidate commit containing the bundled milestone model
  contract, package integration, and current product documentation.
- [ ] Build an immutable staged package and verify its binary, SQL, control,
  model checkout, source-migration package, and provenance fingerprint.
- [ ] Run the complete product maturity suite on that exact package, including
  exact lifecycle, 2PC, VACUUM, concurrent CRUD, restart, replication, RSS,
  storage plateau, 50k model lifecycle, and the current benchmark gate.
- [ ] Record the clean commit and package fingerprint in release evidence. Do
  not reuse the qualification of an older binary.

## Deferred Post-Beta Work

### CSG-I114: remaining access-method orchestration

`src/ii42_am.c` still owns a large, cohesive orchestration closure spanning
VACUUM, semantic completion, maintenance dispatch, and query preparation.
Further extraction is optional for beta correctness but valuable for review
isolation. Start only with a typed one-way authority boundary; do not add a
second root, scheduler, scorer, lifecycle, callback framework, or broad private
API merely to reduce line count.

The unused `II42_AM_MAINTENANCE_QUERY_VISIBILITY` action class should be
removed or assigned only as part of that reviewed scheduler boundary. It must
not become a new visibility worker or a second statistics lifecycle.

### CSG-I132: measured parallel scale work

PostgreSQL parallel heap build, parallel VACUUM discovery, and parallel AM scan
remain deferred. Evaluate them only after million-scale profiling shows that
single-process build or discovery, bounded maintenance, or the current shared
runtime no longer meets the target. Any implementation must retain one checked
manifest publication authority and exact page-native scoring.

## Non-Goals

- Do not add a separate retirement or statistics worker. VACUUM publication,
  coalesced hints, periodic reconciliation, and existing maintenance already
  provide gradual convergence.
- Do not re-encode completed semantic documents during ordinary maintenance.
  Seal, compaction, fold, specialization, and reclamation transform index data;
  only pending changed fingerprints require inference.
- Do not turn post-beta parallelism or modularization into a beta correctness
  dependency without new measurements.
