# II-42 Public Release Readiness Plan

Updated: 2026-07-27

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
7. **High-concurrency qualification**
   - require latch-driven runtime request/response handoff rather than
     millisecond busy polling;
   - keep VACUUM memory proportional to identity/tombstone storage rather than
     posting payload size;
   - measure same-index writer serialization, runtime response
     head-of-line blocking, mutable-cache publication waits, and maintenance
     discovery cost before changing their shared-memory or lock protocols.

## Concurrency Review Disposition

The line-level lifecycle review separates safe local fixes from changes that
alter PostgreSQL lock or shared-memory contracts:

| Area | Current finding | Disposition and acceptance |
| --- | --- | --- |
| Runtime request handoff | Admitted requests, responses, cancellation, and worker restart are latch-driven. Queue-full callers use interruptible 10 ms `WaitLatch` backpressure before they own a slot, not CPU polling. | Implemented. Runtime restart, privilege, required-service, provider, cancellation, concurrent-query, and 1,000-request retained-memory smokes pass. |
| VACUUM delete discovery | Exact deletion reads only the TID identity prefix and sorted tombstone IDs; it does not decode posting payloads or allocate a document bitmap. | Implemented. CRUD, VACUUM, crash, and physical-replication gates pass. The remaining O(document count) identity scan is the documented capacity cost. |
| Same-index writers | Eventual writers hold a transaction-long shared barrier and a short append mutex. Realtime writers and blocking maintenance use the exclusive barrier. Snapshot readers acquire one relation lock followed by the mutation snapshot lock, with no sleep loop. | Implemented. Eight writers and eight readers completed 288/288 CRUD operations while 5,130 maintenance probes ran; savepoint, abort, visibility, and active-writer maintenance barriers passed. |
| Runtime responses | The 64-entry FIFO uses eight independent 4 MiB response slots and admits at most two queued document batches. | Implemented. Cancellation, owner death, orphan cleanup, worker restart, bounded queue depth, and provider/resource smokes pass under shared ABI version 7. |
| Exact mutable-cache waits | Exact cache identities use 64 generation-keyed PostgreSQL condition-variable stripes with a one-second watchdog. | Implemented. Sixteen-way stampede, timeout, cancellation, and publisher-death gates pass; foreground queries never build a private cache. |
| Maintenance discovery | A 4,096-entry shared work-hint ring drives ordinary cycles; a 256-database reconciliation registry and five-minute catalog authority close loss/overflow cases. | Implemented. No hint overflow occurred at 10,000 indexes; catalog scan measured 12.409 ms and the complete worker cycle 453.008 ms. |

These implementations preserve one relation-owned generation, fail-closed
semantic execution, standby behavior, and the existing public API.

## Current Technical Closure

No unresolved product-design, lifecycle, correctness, concurrency, memory, or
query-path item remains in this plan. The current implementation has passed:

- the 50-gate mutable CRUD, transaction, maintenance, restart, crash, rebuild,
  conversion, and drop lifecycle;
- same-index concurrent writers, readers, maintenance, and runtime requests;
- exact generation wait, cancellation, timeout, and publisher-death handling;
- physical replication and corruption fail-closed gates;
- ORT/no-ORT, normal, ASAN, UBSAN, static-analyzer, and resource-soak checks;
- exact delta-versus-compacted and delta-versus-full-overlay comparisons;
- the formal paired latency, memory-scaling, and 10,000-index discovery gates.

The technical planning queue is therefore empty. A newly discovered failing
test, invariant violation, or measurable regression must create a new scoped
work item; release mechanics alone do not reopen the architecture.

## External Release Execution Gate

Final release evidence must be generated from an authorized clean commit. It
must:

1. stage both the II-42 release artifact and the supported `psql_bm25s` source
   package;
2. preserve identical staged-package preflight and postflight fingerprints;
3. pass the PostgreSQL 17 and PostgreSQL 18 package matrix;
4. pass the PostgreSQL 18 container smoke;
5. record one matching commit, source ZIP, package, runtime, and checksum set.

The maturity runner deliberately refuses dirty-tree evidence. Do not bypass it
with an allow-dirty build. Until a commit is explicitly authorized, these are
external release execution gates, not unresolved product defects.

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
