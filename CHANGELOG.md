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
- Expanded package-bound maturity coverage for schema placement, CRUD,
  restart and crash recovery, physical replication, concurrent DDL,
  model-backed lifecycle, and resource stability.

## [0.2.0] - 2026-07-23

- Added ABI-v2 model-backed indexes with deterministic full-text windows.
- Added one unified lexical and semantic delta, tombstone, compaction, and
  generation lifecycle.
- Added a versioned `0.1.2` to `0.2.0` extension upgrade. This historical path
  is not shipped by current packages.
- Added package provenance and pinned ONNX Runtime 1.26 release artifacts.
- Hardened model drift, artifact corruption, RLS, partition-parent, privilege,
  rollback, and concurrent-rebuild behavior.

## [0.1.2] - 2026-07-22

- Qualified the initial P2 unified-posting product path for static and
  read-mostly corpora.
- Unified create, search, status, maintenance, and drop entrypoints across
  BM25-only and model-backed indexes.

[Unreleased]: https://github.com/Intelligent-Internet/ii42/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Intelligent-Internet/ii42/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/Intelligent-Internet/ii42/releases/tag/v0.1.2
