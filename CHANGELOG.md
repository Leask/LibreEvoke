# Changelog

All notable user-visible changes to II-42 are recorded here. The project uses
the extension version from `ii42.control` as its release version.

## [Unreleased]

- Converged the product surface on one `ii42_search(...)` entrypoint and one
  relation-owned lifecycle for BM25-only and `sae = true` indexes.
- Removed retired research runtime, sidecar, corpus-publisher, and split
  model/SAE API paths from the current installation.
- Retired historical catalog and semantic-payload upgrade paths. A current
  BM25-only II-42 index moves to `sae = true` through reloptions and an atomic
  `REINDEX`; an external `psql_bm25s` deployment migrates side by side.
- Expanded package-bound maturity coverage for schema placement, source-table
  migration, CRUD, restart and crash recovery, physical replication,
  concurrent DDL, model-backed lifecycle, and resource stability.
- Required the shared runtime worker and a positive shared generation arena
  for `sae = true`, eliminating per-backend model and mutable unified-cache
  ownership. Foreground semantic queries attach an exact shared cache, use a
  bounded targeted publisher when needed, and fail closed at the configured
  timeout; they never accept a stale prefix, build privately, or full-scan the
  unified delta locally.
- Added arena-pressure diagnostics and automatic delta compaction when a
  mutable unified cache cannot be admitted. The PostgreSQL 18 image now
  provisions a 64 MB starter arena.

## [0.2.0] - 2026-07-23

- Added model-backed indexes with deterministic full-text windows.
- Added one unified mutation delta carrying lexical and semantic postings,
  with one tombstone, compaction, and generation lifecycle.
- Established the current-only extension catalog. Historical II-42 catalogs
  require a source-relation rebuild; `psql_bm25s` migrates side by side.
- Added package provenance and pinned ONNX Runtime 1.26 release artifacts.
- Hardened model drift, artifact corruption, RLS, partition-parent, privilege,
  rollback, and concurrent-rebuild behavior.

[Unreleased]: https://github.com/Intelligent-Internet/ii42/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Intelligent-Internet/ii42/releases/tag/v0.2.0
