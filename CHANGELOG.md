# Changelog

All notable user-visible changes to II-42 are recorded here. The project uses
the extension version from `ii42.control` as its release version.

## [Unreleased]

- Added planner-native semantic ranking through scalar `ii42_search(...)`
  markers and one PostgreSQL `CustomScan`. Applications can use ordinary SQL
  predicates while II42 computes top-k inside the visible filtered subset.
- Added same-root scope postings for declared `INCLUDE` metadata and retained
  an exact PostgreSQL resolver while linked L0 makes published scope metadata
  stale. No side index or second maintenance lifecycle is introduced.
- Made block64 the sole current semantic posting authority and added immutable
  per-index `f32`, `fp16`, and `u8` impact formats. Added
  `semantic_alpha_mass`; `1.0` remains the exact default and `0.50` is an
  explicit approximate fast profile.
- Pinned release runtimes to ONNX Runtime 1.29/API 29 and made retired semantic
  roots fail closed. Release packages install one current II42 catalog and no
  beta-to-beta upgrade scripts; unsupported roots must be rebuilt by the
  current writer.
- Converged the product surface on one `ii42_search(...)` entrypoint and one
  relation-owned lifecycle for BM25-only and `sae = true` indexes.
- Made PostgreSQL `DROP INDEX` the sole teardown authority and removed the
  redundant `ii42_index_drop(regclass)` and SQL-text fast-path planning
  wrappers.
- Reorganized current, archived, and research documentation and added explicit
  conduct and support policies for the public repository.
- Removed retired research runtime, corpus-publisher, split model/SAE APIs, and
  intermediate experimental catalog paths from the current installation.
- Retired historical catalog and semantic-payload upgrade paths. A current
  BM25-only II-42 index moves to `sae = true` through reloptions and an atomic
  `REINDEX`; an external `psql_bm25s` deployment migrates side by side.
- Established one manifest-owned, page-native convergent segmented index.
  Committed lexical changes enter linked L0
  immediately; workers perform bounded seal, selective compaction, term-local
  fold, semantic completion, and reader-safe reclamation without scanning or
  re-encoding unchanged corpus rows.
- Added COW term, document, exact-lexicon, and ordered-prefix directories.
  Root publication rewrites only changed paths, and prefix expansion uses
  a bounded ordered range seek instead of scanning the vocabulary.
- Required the shared runtime and a positive shared runtime/residency arena for
  `sae = true`. Runtime workers own tokenizers and bounded ONNX sessions;
  application backends retain only query-bounded scratch and score durable
  relation pages directly.
- Made eventual SAE writes lexical-first: foreground transactions append an
  exact lexical-pending record without model inference, and bounded background
  maintenance appends semantic completion or quarantine state to the same
  relation-owned linked L0 before sealing or compaction.
- Serialized linked-L0 admission with the per-index append fence. Under
  concurrent writers, accepted debt can cross a configured limit by at most
  one bounded mutation batch; later writers fail closed until maintenance
  restores headroom.
- Added exact major/minor posting folds, bounded raw tails, impact
  specialization, and workload warming. Folds preserve exact scores while
  reducing fragmented hot-path fanout after bounded maintenance.
- Added bounded batch document encoding for build, `REINDEX`, and background
  completion while keeping application query encoding single-text.
- Expanded package-bound qualification for schema placement, source-table
  migration, CRUD, two-phase commit, `VACUUM`, restart/crash recovery,
  physical replication, concurrent DDL, runtime ownership, storage plateau,
  and backend-memory stability.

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
