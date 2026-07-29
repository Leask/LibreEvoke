# II-42 Public Release Readiness Plan

Updated: 2026-07-28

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
| Same-index writers | Automatic semantic writers use a transaction-long shared writer barrier and a short append mutex; they never hold the exclusive generation barrier for the complete transaction. BM25-only realtime transactions retain the exclusive writer barrier because exact corpus statistics require one committed writer boundary, but commit callbacks append only delta records and never replace a generation. Post-commit maintenance performs replacement. Snapshot readers hold the generation barrier in shared mode and do not conflict with append-only writers. | Implemented. Eight semantic writers and eight readers completed 864/864 CRUD operations while 9,613 maintenance probes, 16,538 VACUUM calls, and 1,650 reader queries ran. The second semantic writer acquired its path in 0.806 ms, and final normal/oracle results were identical. Transactional BM25 gates prove append-only commit and prepared-transaction visibility. |
| Runtime responses | The 64-entry FIFO uses eight independent 4 MiB response slots and admits at most two queued document batches. | Implemented. Cancellation, owner death, orphan cleanup, worker restart, bounded queue depth, and provider/resource smokes pass under shared ABI version 8. |
| Shared control synchronization | Runtime queue/result copies and generation-registry scans previously ran while holding process-wide spinlocks. A status call could scan every cache slot, and a response publication could copy MiBs while all backends spun. | Implemented. Two named add-in LWLocks independently protect runtime-service and generation-cache controls. Read-only snapshots use shared mode; mutation, admission, publication, cancellation, and LRU state use exclusive mode. Runtime, cache-waiter, same-index concurrency, mutable lifecycle, and physical-replication gates pass. |
| Exact mutable-cache waits | Exact cache identities use 64 generation-keyed PostgreSQL condition-variable stripes with a one-second watchdog. | Implemented. Sixteen-way stampede, timeout, cancellation, and publisher-death gates pass; foreground queries never build a private cache. |
| Maintenance discovery | A 4,096-entry shared work-hint ring drives ordinary cycles; a 256-database reconciliation registry and five-minute catalog authority close loss/overflow cases. | Implemented. No hint overflow occurred at 10,000 indexes; catalog scan measured 12.409 ms and the complete worker cycle 453.008 ms. |

These implementations preserve one relation-owned generation, fail-closed
semantic execution, standby behavior, and the existing public API.

## Lifecycle Remediation Closure

The 2026-07-28 transaction and maintenance audit found additional lifecycle
and observability blockers that were not covered by the earlier lifecycle
matrix. They are closed in dependency order rather than treated as independent
local fixes.

| Priority | Finding | Closure | Current acceptance evidence |
| --- | --- | --- | --- |
| P0 | `PREPARE TRANSACTION` could publish a replacement generation from the preparing transaction's snapshot. | `PRE_PREPARE` flushes complete mutation records but never publishes a replacement generation. Prepared heap visibility remains PostgreSQL-owned. | `test_transactional_delta_lifecycle.py` passes SAE and BM25 commit-prepared, rollback-prepared, generation, restart, and reclamation gates; physical-replication coverage includes both 2PC outcomes. |
| P0 | BM25 realtime still published a full replacement generation from `PRE_COMMIT`. Relation page writes are not transactionally undone, so an error in any later pre-commit callback could leave an aborted heap update published in the index. `COMMIT PREPARED` has the inverse failure: it does not run the original backend's publication callback, so a prepared BM25 realtime write had no exact committed representation. | `PRE_COMMIT` and `PRE_PREPARE` now publish only complete append-only BM25/SAE delta records and counter debt. No transaction callback rebuilds or replaces a generation. Heap MVCC controls visibility; the ordinary post-commit maintenance worker later folds committed debt. | The 19/19 transactional delta lifecycle passes deterministic late-pre-commit failure, BM25 and SAE commit-prepared/rollback-prepared, immediate visibility, restart, VACUUM, and zero-debt convergence gates. |
| P0 | A materialized BM25 overlay is filtered by the current statement snapshot, but its cache identity contains only generation/delta metadata. A query whose snapshot predates a writer commit can therefore cache the correct old view and incorrectly reuse it in a later statement. Replacement-chain pruning also ran before visibility filtering, so an aborted latest TID could hide the prior committed row. | Heap-MVCC-filtered overlays are statement-scoped. Visibility filtering precedes replacement-chain pruning, and an old TID is suppressed only when its replacement is visible to the same snapshot. Snapshot-dependent entries are released on scan completion and reset on abort, subtransaction abort, and prepare. | The transactional suite passes old-snapshot/new-snapshot, late-abort, savepoint-abort, repeated-statement, and heap-visible-oracle parity gates. |
| P0 | A same-transaction SAE query flushed its queued mutation to the relation-owned delta and then waited for a background shared unified-delta cache. The publisher cannot observe the writer's uncommitted heap version, so read-your-writes timed out instead of using the exact local state. | A transaction that modified an SAE index builds an exact backend-local unified-delta cache from its pinned snapshot and never publishes it. Other backends still require the shared arena, so ordinary query memory remains process-independent. Statement/transaction cleanup releases local and shared state. | Mutable lifecycle passes same-transaction insert, update, delete, savepoint, rollback, MVCC isolation, compaction, restart, and `REINDEX` parity without waiting for a publisher. |
| P0 | PostgreSQL can call `aminsert` with `indexUnchanged=true` for a non-HOT update forced by another index. The old ii42 TID then becomes invisible, but the current automatic paths recorded only counter debt and omitted the unchanged value at its new TID. | Every non-HOT `aminsert` records the indexed value and new heap TID, including `indexUnchanged=true`. Pure HOT updates remain untouched because PostgreSQL does not invoke the index AM for them. | Mutable and transactional lifecycle gates use a second B-tree index and prove immediate visibility, exact compaction, restart, and `REINDEX` parity. |
| P1 | Realtime counter-only debt can require a heap rebuild when a value cannot fit one delta record. Rebuilding while the current transaction owns the writer barrier would publish an uncommitted snapshot. | A zero-record overlay is accepted only for non-stale debt that heap visibility can represent, such as a NULL transition. Stale or oversized same-transaction state fails closed; rebuilding occurs only after transaction resolution. | NULL-transition and oversized-input gates prove exact representable reads, explicit failure without generation change, and exact committed recovery. |
| P0 | Delta bytes and metapage counters used separate WAL records. A crash between them could leave an uncounted record before a later committed append. | Delta page bytes and metapage extent/count/bytes/debt are modified by one PostgreSQL Generic WAL action and receive the same LSN. | Mutable lifecycle checkpoints the relation and requires equal nonzero metapage/delta-page LSNs; the current run observed `0/1A0E990` on both pages. Crash, restart, and physical-replication suites remain exact. |
| P0 | The no-prefix online-maintenance fallback published the replacement manifest before replaying the concurrent delta tail. A crash could therefore expose a partial tail, and replay also counted tail debt twice. | The locked fallback now writes the complete replacement, semantic stream, and carried tail before one manifest switch. Tail record count, bytes, and debt are published exactly once; the old record-by-record post-publication replay path is removed. | The same-index gate pauses after the build snapshot, commits one writer, and forces `segment_reused=false`. It observes exactly one tail record and one pending write, exact native/oracle parity, fast-restart persistence, zero debt after compaction, and the normal page-reuse plateau afterward. |
| P0 | BM25 lightweight delta fold did not pin an all-committed start boundary or protect the final metapage comparison and publication with the writer barrier. A concurrent append could therefore be folded from an uncommitted state or be lost between the comparison and manifest switch. | Lightweight fold keeps `AccessShareLock` for relation lifetime, takes an initial exclusive writer barrier before its latest snapshot, preserves every untombstoned physical TID, stages only fenced retired pages, then reacquires the writer barrier and generation barrier for the final identity check and manifest switch. Any changed identity or busy barrier is retryable and cannot publish. Public maintenance rejects an index modified by the same transaction. | The deterministic BM25 race gate observes `lock_busy` while a writer is open, `meta_changed` when a tail commits during the paused fold, and exact retry convergence. Restart, crash, `REINDEX`, and oracle parity all pass. |
| P0 | BM25 lightweight fold used a latest MVCC snapshot as a physical-reclamation oracle. It could remove an updated tuple version that remained visible to an older `REPEATABLE READ` transaction, even though VACUUM had not declared that TID globally dead. | Statement overlays use their own MVCC snapshot, but physical fold preserves every untombstoned base/delta TID. Only an exact VACUUM tombstone can authorize physical reclamation. | The 19/19 transactional suite holds a long snapshot across update and fold, preserves the old token for that snapshot and the new token for a fresh snapshot, then reclaims only after snapshot end plus VACUUM. Cold restart, crash restart, and `REINDEX` parity pass. |
| P0 | Query snapshots, append serialization, generation replacement, and VACUUM XID cleanup shared one advisory lock. A query could hold `ShareLock` while waiting for a cache publisher; queued VACUUM `ExclusiveLock` then blocked that publisher behind PostgreSQL lock fairness. The condition-variable edge was invisible to the deadlock detector. | The lock is split into a shared/exclusive generation barrier and an independent append mutex. Queries refresh an advanced append-only delta identity while waiting. Single-flight publication briefly fences appends, and VACUUM XID normalization uses a nonblocking generation barrier so it defers instead of joining a wait queue. | Three 8-writer/8-reader stress runs completed without timeout or cache-attach failure. The final run completed 864/864 CRUD operations, 9,613 maintenance probes, 16,538 VACUUM calls, 1,650 reader queries, and exact normal/oracle parity. |
| P0 | Runtime attachment treated any `shared_preload_libraries` value containing the substring `ii42` as proof that the named shared-memory tranche existed. An unrelated library such as `my_ii42_helper` could therefore send a dynamically loaded backend into an invalid tranche lookup. | Preload membership is parsed with PostgreSQL's library-list parser and requires the exact library basename `ii42`. Dynamic loading without exact preload remains fail-closed and never touches add-in shared memory. | Product inventory rejects substring matching; runtime required-service and shared-preload smokes validate preloaded and non-preloaded behavior. |
| P0 | Once a realtime SAE shared delta was already current, `ii42_index_try_maintain()` returned `shared_unified_delta` forever when debt remained below the configured threshold. The scheduler correctly marked every realtime debt item due, but the execution path never promoted that state to compaction. | Realtime SAE debt is now always a generation-convergence candidate. A missing shared delta is published first and compaction is deferred one round; an already-current delta proceeds directly to incremental unified compaction. The bounded test driver rejects debt that survives four explicit rounds. | Same-index restart, 8-writer/8-reader/VACUUM stress, and repeated insert/delete page-reuse cycles finish with zero delta records, writes, and deletes. The current run completed 864/864 expected operations, 9,613 maintenance calls, and 16,538 VACUUM calls with exact normal/oracle parity and no timeout. |
| P1 | Abort and savepoint rollback could leave physical delta without tracked debt. | The atomic delta WAL action increments physical extent and reclaimable debt together. Heap MVCC filters aborted versions; later VACUUM/compaction reclaims them. | Mutable lifecycle proves abort/savepoint invisibility, exact overlay behavior, debt accounting, and zero debt after compaction. |
| P1 | VACUUM computed ordinals before pinning the generation used for tombstones. | VACUUM holds the writer barrier across generation read, dead-TID discovery, and tombstone publication. | Concurrent VACUUM/maintenance stress passes. A deterministic delete/VACUUM/insert test reuses CTID `(0,1)`, does not resurrect the old posting, and matches oracle, compaction, and `REINDEX` with zero score delta. |
| P1 | Semantic realtime writers were serialized by a transaction-long exclusive barrier. | Semantic automatic writers use a shared transaction barrier plus only a short append mutex. Replacement publication alone takes the exclusive barrier. | Eight writers/eight readers complete 288/288 CRUD operations with exact final results; the independent second-writer gate is below one millisecond. |
| P1 | Incremental semantic compaction bypassed rebuild-memory admission. | Every automatic semantic compaction uses one estimate covering TID maps, delta input, `work_mem`, and bounded overhead. Over-budget work remains exact base plus delta and is deferred. | Runtime-service lifecycle rejects an intentionally undersized budget without changing results, then explicit `REINDEX` recovers a clean generation. |
| P2 | Existing-index `COPY` and `INSERT ... SELECT` encoded one row per runtime request. | Transaction-scoped mutation queues use bounded 256-row/8-MiB chunks and the checkout batch limit. Successful flushes release copied datums; query encoding remains single-text. | Mutable lifecycle encodes 96-row insert-select in three requests and 64-row COPY in two requests, with rollback/savepoint and compaction parity. |
| P1 | A failed subtransaction could retain inactive copied mutation payloads in `TopTransactionContext` until the outer transaction ended. Repeated caught errors could therefore bypass the active 8-MiB batch bound. A later-row compiler failure also had to clean rows already appended by that batch, while an error after successful batch cleanup could re-free its temporary pointer. | Every queued mutation owns a child context, tracks accounting independently from physical append state, and restores the caller memory context on error. Subtransaction abort removes every affected mutation and empty batch shell immediately. Temporary batch ownership is cleared before any later error-capable scheduling step. | Mutable lifecycle catches 68 intentional multi-row failures with 64-KiB rows inside one outer transaction, forces an oversized second row after one valid row was appended, and injects a failure after a complete 256-row batch cleanup. All paths leave zero pending contexts or visible rows; the durable aborted appends remain reclaimable delta debt. |
| P2 | `ii42_index_details()` hid a valid effective `auto_rebuild_delta_bytes` value for BM25 automatic policies even though the scheduler used it. | Status reports the effective byte threshold for every non-manual policy; overlay-only limits remain limited to the policy routes that consume them. | Extension SQL regression and expected API fixtures pass for realtime, eventual, manual, BM25, and SAE combinations. |
| P0 | A semantic reader could capture the old base manifest, then acquire the generation snapshot after an online swap and combine that old base with the new delta identity. | Query and preload readers now acquire the index relation lock, then the shared generation barrier, then read the manifest. They keep that barrier through base/delta cache acquisition and release it before scoring. Append-only delta identity may refresh under the same generation; replacement publication uses the same relation-before-barrier order and remains nonblocking. | A deterministic pause holds the query after snapshot acquisition while online maintenance reaches publication. Maintenance returns `reason=lock_busy`, generation and query digest remain unchanged, and the next maintenance converges. Mutable lifecycle passes 61/61 gates. |
| P2 | Lifecycle tests still assumed that realtime commit callbacks or one maintenance call always published a replacement generation. That assumption could reject the deliberate shared-delta-first protocol or accept a current cache without proving eventual compaction. | Runtime tests now permit only a bounded first-round shared-delta publication, then require the intended admission or clean-generation result. SQL regression separately asserts oversized realtime fail-closed debt and explicit post-commit convergence. Empty and UNLOGGED indexes validate exact base-plus-delta counters and query visibility across fast and crash restart instead of fabricating synchronous rebuilds. | Runtime-service smoke, isolated PostgreSQL regression, 7/7 empty/UNLOGGED lifecycle, 61/61 mutable lifecycle, and the bounded same-index convergence gate all pass. |
| P0 | Durable delta records retained ordinary 32-bit transaction IDs indefinitely. After PostgreSQL truncated their CLOG status, a cold reader could no longer distinguish committed and aborted appends; wraparound also made raw long-lived XIDs unsafe as permanent index state. | Every record carries its creating XID. Index VACUUM opportunistically takes the generation barrier without waiting, then the append mutex, and uses PostgreSQL's CLOG truncation lock to rewrite finished records older than `GetOldestNonRemovableTransactionId()` to permanent markers with Generic WAL. If PostgreSQL skips or defers index cleanup, status-less records remain only possible candidates and heap-TID MVCC is authoritative; a later exact cleanup records dead-TID tombstones before normalizing them. Exact VACUUM tombstones are born committed. | The mutable lifecycle mixes commit, abort, savepoint rollback, update, delete, and tombstone records; proves `INDEX_CLEANUP OFF` preserves MVCC results; then runs index cleanup, clears caches, and rejects any remaining normal XID before proving exact query and later compaction parity. |

Two storage invariants are also explicit release gates:

- a replacement built before the publication lock is obtained may write only
  into a fenced retired prefix. If that lock is lost, no live-tail page was
  appended. A non-prefix replacement is written only after publication locks
  are held. Its complete carried tail is written before the one manifest
  switch; no record is replayed after publication;
- repeated 4-document/5-document semantic replacement cycles remain at
  81/82 physical pages. Eight observed replacements plateaued immediately and
  stayed below the two-generation footprint bound.

The focused gates and the complete lifecycle matrix are both required. The
transaction, maintenance, and failure-safety queues are closed in source and
installed-extension tests. Clean-commit package qualification remains the
separate external release gate.

## Post-Commit Failure-Safety Closure

The post-commit review of `4b395de5` found no new transaction, lock-order, or
index-consistency regression. It did find ownership gaps around allocations
that PostgreSQL memory contexts and resource owners cannot reclaim after an
`ERROR` or query cancellation. These are a separate release blocker class:

| Priority | Finding | Closure | Acceptance evidence |
| --- | --- | --- | --- |
| P0 | `ii42_am_generation_build_shared_from_payload()` pins a DSM segment before interruptible fill and validation, but transfers ownership to the cache entry only afterward. Cancellation before transfer, validation failure, or descriptor-write failure can leave a pinned segment with no descriptor through which it can later be pruned. | Unpublished DSM ownership lives in one stable cleanup object. Failures before descriptor publication detach and unpin the segment; an invalid attachment removes the stale descriptor and globally unpins its segment before fallback publication. | Repeated publish, attach, and invalid-attach faults leave descriptor and mmap DSM inventories bounded. A subsequent publish and attach returns exact results. |
| P1 | Cold local generation construction allocates the generation block and sorted-vocabulary workspace with `malloc()` before interruptible work. Until ownership is published to the cache entry, its outer `PG_CATCH` cannot reclaim either allocation. | Local generation block and sort ownership are registered in stable cleanup state before interruptible fill and transferred exactly once to the cache entry. | Repeated local allocation/fill faults in one surviving backend have bounded RSS, leave no partial cache entry, and retry exactly. |
| P1 | Payload readers, BM25 overlay construction, and exact VACUUM deletion use local libc-owned payload/index builders across `CHECK_FOR_INTERRUPTS()`, buffer reads, visibility checks, and callback-driven work. Explicit corruption branches free them, but asynchronous `ERROR` paths can bypass cleanup before ownership reaches the cache entry. | Payload, overlay, incremental-compaction, shared-delta publisher, and exact-delete builders each have a stable exception cleanup owner. Visibility, relation, file, builder, and native-array ownership transfers are explicit. | Injected payload, overlay, and VACUUM traversal faults keep RSS bounded and leave no stale cache, lock, or tombstone state. Retry, compaction, and `REINDEX` match the heap-visible oracle. |
| P1 | AM scan initialization, direct search SRFs, match operators, and highlight/snippet helpers acquire cache leases, relation references, visibility state, and libc-owned query/ranking buffers before error-capable parsing, scoring, and heap visibility work. Their normal tail cleanup is skipped by `ERROR`. | Public search, raw-query, verified-hit, delta-merge, AM scan, match, highlight, and snippet boundaries now use stable cleanup owners. Ordinary and ordered `@@` scans transfer deferred/query ownership only after successful ranking and verification setup. | Repeated direct-search, index-scan, and post-parse operator faults in one backend permit exact retry (`20` direct hits and `5,000` scan hits), cache clear, VACUUM, and `REINDEX` without excessive RSS growth. |
| P0 | Several cleanup sentinels and stack-owned query, visibility, semantic-contract, and incremental-REINDEX structures were modified inside `PG_TRY` and read by `PG_CATCH` or `PG_FINALLY` without `volatile`. POSIX leaves those automatic values indeterminate after `siglongjmp`, so optimized builds could double-free, leak native allocations, or clean an invalid partial state even when ordinary fault tests passed. | Scalar ownership sentinels that must cross the error boundary are `volatile`. Multi-field cleanup state is allocated before `PG_TRY` and mutated only through a stable heap owner; match/highlight/snippet cleanup is centralized. | Product inventory enforces the longjmp-safe ownership shapes. Batch post-cleanup and query post-parse fault injection, optimized builds, static analysis, mutable lifecycle, and retry/rebuild gates validate both error and normal paths. |
| P2 | Existing cancellation coverage targets a waiting query, and corruption coverage checks fail-closed behavior once. Neither gate repeatedly interrupts the publishing backend at allocation/ownership boundaries or checks DSM/RSS stability. | Deterministic fault points cover local fill, DSM fill/attach/publication, payload reads, overlay construction, search/scan ranking, and VACUUM traversal. Backend-local RSS and cluster DSM inventories are asserted. | `test_cache_failure_safety_temp_pg.py --iterations 8` passes, and the focused suite is included in the product maturity runner. |

The queue was closed in dependency order:

1. define exception-safe ownership helpers for local generation blocks, payload
   buffers, overlay builders, and unpublished DSM segments;
2. apply those helpers to cold cache loading, shared publication, BM25 overlay
   construction, exact VACUUM deletion, and every public query boundary;
3. add deterministic failure injection and same-backend RSS/cluster DSM
   assertions before broad stress;
4. rerun the focused failure suite, mutable and transactional lifecycle,
   replication, corruption, sanitizer, static-analysis, and maturity gates.

## Current Technical Closure

The current lifecycle gates provide evidence for ordinary CRUD, rebuild,
restart, corruption, and replication paths:

- the 61/61 mutable CRUD, transaction, maintenance, restart, crash, rebuild,
  conversion, and drop lifecycle;
- the 19/19 SAE/BM25 transaction and 2PC lifecycle, plus primary/standby
  prepared-transaction replay;
- same-index concurrent writers, readers, maintenance, VACUUM, and runtime
  requests, including bounded replacement-page reuse;
- exact generation wait, cancellation, timeout, and publisher-death handling;
- physical replication and corruption fail-closed gates;
- ORT/no-ORT, normal, ASAN, UBSAN, static-analyzer, and resource-soak checks;
- exact delta-versus-compacted and delta-versus-full-overlay comparisons;
- the formal paired latency, memory-scaling, and 10,000-index discovery gates.

The transaction, maintenance, and failure-safety remediation queues are closed.
Release readiness still requires the complete source, package, schema,
migration, and clean-commit matrix below.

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
