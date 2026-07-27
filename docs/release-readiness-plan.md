# II-42 Public Release Readiness Plan

Updated: 2026-07-26

## Objective

Prepare the repository for the next public release without reopening retired
research architectures. The release candidate must preserve one access
method, one application query route, and one relation-owned lifecycle for both
BM25-only and model-backed indexes.

## Work Packages

1. **Repository hygiene**
   - archive root-level research reports and machine evidence under `docs/`;
   - update every tracked reference and script default;
   - reject new root-level experiment artifacts in the static product gate.
2. **Public contract**
   - keep `CREATE INDEX ... USING ii42`, `ii42_search(...)`,
     `ii42_index_status(...)`, common maintenance, and drop as the documented
     product surface;
   - keep owner-only diagnostics explicit and absent from ordinary examples;
   - update quickstart, API, operations, migration, and current-status documents.
3. **Release metadata**
   - ship the project and third-party licenses;
   - maintain changelog, security, contribution, version, checksum, and clean
     source provenance contracts.
4. **Lifecycle qualification**
   - test fresh install and atomic BM25-to-model `REINDEX` conversion;
   - test side-by-side source-table migration from a package-bound
     `psql_bm25s` installation in a separate extension schema;
   - test realtime, eventual, and manual CRUD convergence;
   - test rollback, savepoints, HOT update, VACUUM, REINDEX, concurrent DDL,
     restart, immediate crash, corruption, and drop;
   - test primary/standby physical replication through build, mutation,
     maintenance, and replacement generation.
5. **Package qualification**
   - build from a clean commit with pinned ONNX Runtime;
   - bind every maturity test to the staged package;
   - require identical preflight/postflight fingerprints;
   - run PostgreSQL 17/18 ZIP dry runs and the PostgreSQL 18 container smoke.
6. **Defensive source qualification**
   - build the extension with and without ONNX Runtime;
   - run normal and ASAN/UBSAN unit tests;
   - reject malformed serialized payloads, inconsistent readers, invalid
     scoring parameters, and over-complex raw queries;
   - review PostgreSQL access-method and semantic-runtime analyzer output,
     classifying intentional exception-cleanup dead stores separately from
     actionable memory, bounds, initialization, and nullability findings;
   - bind isolated source-tree smokes to the staged extension library and SQL
     files rather than accepting an already installed system extension.

## Qualification Matrix

| Contract | Required current evidence |
| --- | --- |
| Source and documentation closure | Full `pytest`, Python compile, shell syntax, product convergence inventory, and `git diff --check` |
| Fresh package and schema | PostgreSQL 17/18 build plus regression; fresh and pinned install in a non-`public` schema |
| Supported historical migration | Package-bound `psql_bm25s` source-table migration with concurrent build, CRUD parity, rollback, and cutover |
| Current index conversion | Same relation converts BM25 to model-backed and back only after an atomic `REINDEX` |
| Mutable lifecycle | Realtime, eventual, and manual CRUD; savepoints, abort, HOT update, VACUUM, compaction, and drop |
| Failure lifecycle | Fast restart, immediate crash, corrupt payload/model, failed rebuild, and bounded runtime-resource soak |
| Concurrent operations | `CREATE INDEX CONCURRENTLY`, `REINDEX CONCURRENTLY`, active writer, relation rewrite, truncate, and concurrent drop |
| Physical replication | Primary and standby agree after build, all CRUD families, maintenance, type conversion, `REINDEX`, and drop |
| Defensive C/runtime boundaries | ORT and no-ORT builds, ASAN/UBSAN tests, malformed-payload and query-complexity tests, and no unclassified analyzer findings |
| Evidence binding | Isolated smokes name and load the staged extension library, control files, model checkout, and source identity under test |
| Release artifacts | Clean source identity, pinned runtime checksum/license, staged-package pre/post fingerprint, PG17/18 ZIP, and PG18 container |

Evidence is valid only when it names the tested commit and staged package.
Historical reports may establish design history, but they cannot substitute for
a current package-bound result.

## Stop Conditions

Release readiness is complete only when:

- no tracked research artifact remains at repository root;
- documentation contains no retired product API or split-lifecycle guidance;
- current C exports and installed SQL bindings close in both directions;
- ORT/no-ORT builds, sanitizers, adversarial inputs, and analyzer review have
  no unclassified failure;
- the full Python, shell, PostgreSQL, source-table migration, current-index
  conversion, lifecycle, replication, and package-bound maturity gates pass
  from a clean commit;
- the final worktree is clean and every evidence artifact identifies the same
  commit and package fingerprint.

Any partial generation, historical catalog residue, split lexical/semantic
publication, package drift, replication mismatch, or undocumented public API
is a release blocker rather than an accepted warning.
