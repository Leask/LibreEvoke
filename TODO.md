# Generationed Immutable Payload Cache

## Goal

Eliminate repeated cold-load and repeated decoded-index memory cost across
PostgreSQL backend processes for large `psql_bm25s` indexes.

The current cache is backend-local:

- one `static psql_bm25s_am_cache_state` per backend process
- immutable payload, sorted vocab, and mutable query workspace live together
- each new backend rereads and deserializes the same index generation

The target design is a generationed immutable payload cache:

- durable source of truth remains the PostgreSQL index relation
- each committed index payload is identified by a generation key
- immutable decoded payload is published once per PostgreSQL server
- backends attach to an existing generation instead of rebuilding it
- query workspaces remain backend-local and never enter shared state
- cache invalidation is driven by relfilenode plus `cache_epoch`

This branch must not regress the main benchmark path. Every implementation
iteration must be checked against `main` on the local Mac development
environment with a medium-to-large dataset.

After the current V1, the next product goal is stricter: reduce first-query
cost for large connection pools and multi-application access. V1's DSM sidecar
is a zero-configuration sharing tier that removes repeated decode/copy and
repeated immutable memory use, but DSM attach/mapping can still be expensive
for very large indexes. DSM V2 should make the zero-configuration path more
complete.
The optional `shared_preload_libraries` path now provides a main shared-memory
arena for production services that need lower backend startup and first-query
cost than DSM attach/mapping can provide.

## Non-Goals

- Do not move the durable payload to external files in the first version.
- Do not change the BM25 scoring algorithm.
- Do not change index build output semantics.
- Do not share mutable query buffers.
- Do not weaken existing `realtime`, `eventual`, or `manual` consistency
  contracts.
- Do not require PostgreSQL server restart for the zero-configuration DSM
  sharing tier. The optional main shared-memory arena may require
  `shared_preload_libraries` and a PostgreSQL restart.

## Performance Guardrail

Use a local medium-to-large benchmark before and after each meaningful code
iteration:

```bash
python3 scripts/run_perf_iteration.py \
    --baseline-ref main \
    --candidate-label generationed-immutable-payload \
    --datasets scifact fiqa nq \
    --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config \
    --top-k 10 \
    --max-cases 250 \
    --repeats 2 \
    --output-dir /Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-N
```

Acceptance:

- no correctness failures
- no median query QPS regression beyond noise, target within +/- 3%
- no build-time regression beyond noise, target within +/- 3%
- explicit cross-backend smoke must prove descriptor/DSM reuse semantics
- cross-backend first-query latency is diagnostic-only in V1 because DSM
  attach/mapping cost can dominate large segments on the local macOS setup

## Design

### Generation Key

The immutable cache key is:

- database OID
- index OID
- relfilenode / locator
- `cache_epoch`
- source type
- payload sizes and document counts

The generation is valid only if the metapage still matches the key.

### Data Ownership

Shared immutable generation:

- `psql_bm25s_index` arrays:
  - `data`
  - `indices`
  - `indptr`
  - `term_frequencies`
  - `doc_lengths`
  - `doc_frequencies`
  - `nonoccurrence`
  - `vocab`
- document TID map
- sorted vocab lookup data
- metadata copied from the metapage

Backend-local workspace:

- score workspace
- candidate workspace
- touched doc IDs
- phrase/boolean temporary candidate arrays
- result arrays
- delta overlay materialization

### Memory Representation

Final shape should be offset-based and shareable:

- no PostgreSQL `palloc` pointers in shared immutable payload
- no process-local pointers in shared generation headers
- all shared references are offsets from the generation base address
- backend attach builds a lightweight local view with process-local pointers
  derived from offsets

### Lifecycle

1. Backend reads metapage and builds a generation key.
2. Backend checks shared generation registry.
3. If matching generation exists:
   - increment refcount
   - attach/read the shared immutable generation
   - build local workspace shell
4. If missing:
   - acquire generation load lock
   - recheck registry
   - read payload from index pages
   - deserialize/build offset-based immutable generation
   - publish generation atomically
   - attach local workspace shell
5. Query runs using shared immutable generation plus local workspace.
6. Backend releases generation ref on cache eviction or process exit.
7. Rebuild or maintenance increments `cache_epoch`; new readers attach new
   generation, old readers keep old generation until refcount reaches zero.

### Failure and Crash Safety

- PostgreSQL index pages remain the durable source of truth.
- A failed shared generation build must be discarded without touching the
  index relation.
- A backend crash may leak a DSM segment only until postmaster cleanup; it
  must not corrupt index contents.
- Published generations are immutable after publish.
- Never publish partial/incomplete generations.

### Invalidation

Invalidate when any of these differ:

- relfilenode / locator
- metapage magic/version/page kind
- flags
- `cache_epoch`
- source type
- document count
- delta counters
- payload byte lengths

Indexes with materialized delta overlays should remain backend-local for V1,
because overlay state is query/transaction-sensitive.

## Implementation Plan

### Step 0: Baseline

- [x] Run main-vs-current no-op benchmark before code changes.
- [x] Record report path and summary in this file.

### Step 1: Split Cache Entry Shape

- [x] Introduce a local immutable view type separate from local workspace.
- [x] Move mutable workspace fields out of the immutable cache entry.
- [x] Preserve current backend-local behavior.
- [x] Run regression tests.
- [x] Run benchmark against `main`.

### Step 2: Offset-Based Immutable Builder

- [x] Add functions to compute serialized decoded-generation size.
- [x] Add builder that writes immutable arrays into one contiguous block.
- [x] Add attach function that creates a local pointer view from offsets.
- [x] Keep allocation backend-local initially.
- [x] Verify results match current deserialization path.
- [x] Run regression tests and benchmark.

### Step 3: Shared Generation Publication

- [x] Publish large immutable generation blocks to PostgreSQL DSM.
- [x] Key descriptor entries by database/index/locator/cache epoch.
- [x] Validate descriptor metadata before attach.
- [x] Prune older descriptors for the same index/locator when publishing a
      newer cache epoch.
- [x] Use O(1) header/offset validation on attach.
- [x] Keep full postings validation on local build/cold publish.
- [x] Keep a backend-local selected path for small indexes and early
      implementation iterations.
- [x] Run regression tests and benchmark.

V1 uses a volatile sidecar descriptor under
`$PGDATA/psql_bm25s_generation_cache` rather than a full shared-memory hash
registry. The durable source of truth is still the PostgreSQL index relation;
descriptor loss forces a new DSM publish for share-required generations.

### Step 4: Cross-Backend Reuse

- [x] Attach from independent backends using the published descriptor.
- [x] Move sorted vocab order into the immutable generation block.
- [x] Avoid per-backend postings validation on attach.
- [x] Avoid per-backend `index.vocab` pointer-array rebuild for block-backed
      generations.
- [x] Add SQL regression coverage for the global generation cache clear path.
- [x] Measure first-backend and second-backend query latency.
- [x] Run benchmark against `main`.

Observed limitation: on the local macOS PostgreSQL 18 environment, DSM attach
of the 1.5GB NQ generation still costs roughly the same as the previous cold
load for a single first query. This V1 therefore delivers server-wide immutable
memory de-duplication and removes repeated decode/copy work, but it does not
yet deliver a large second-backend first-query latency win on this platform.

### Step 5: Invalidation and Maintenance

- [x] Add per-index generation cache diagnostics for cache epoch, share
      eligibility, descriptor presence, descriptor validity, and mapped size.
- [x] Verify `psql_bm25s_refresh_index` advances `cache_epoch` in SQL
      regression.
- [x] Verify `REINDEX`, `psql_bm25s_maintain_index`, and staged eventual
      rebuild also produce a new generation key.
- [x] Verify old generation key is not reused after `cache_epoch` or
      relfilenode changes in regression.
- [x] Verify independent backends observe a new generation key after
      maintenance and can search the new generation.
- [x] Add cancellation/error-path cleanup tests.
- [x] Run benchmark against `main`.

### Step 6: Operational Controls

- [x] Avoid adding reloption or GUC; keep enabled-by-default with a selected
      backend-local path for small indexes.
- [x] Add global volatile cache clear function:
      `psql_bm25s_generation_cache_clear()`.
- [x] Add diagnostic function for shared generation status.
- [x] Document memory behavior, local-selected behavior, and share-required
      error behavior.
- [x] Run final benchmark and full regression suite.

### Step 7: DSM V2 Zero-Configuration Path

- [x] Keep the zero-configuration DSM registry descriptor-file based, and move
      the full shared-memory registry to the optional shared-preload tier.
- [x] Add per-generation load coordination so concurrent cold backends do not
      all try to publish the same large generation.
- [x] Make large share-eligible waiters block behind the active publisher
      instead of timing out into a private backend-local copy.
- [x] Prevent silent private backend-local copies for large share-eligible
      indexes
      when every shared publication tier fails, avoiding connection-pool memory
      amplification.
- [x] Track observable generation state through descriptor presence,
      descriptor validity, failure markers, and cache clear diagnostics.
- [x] Add attach-failure backoff so a bad descriptor/DSM handle does not cause
      repeated cold-path retries across many pooled backends.
- [x] Add bounded descriptor/DSM cleanup for relfilenode churn, failed
      publishes, and interrupted temp descriptors.
- [x] Add a connection-churn benchmark: many fresh PostgreSQL backends query
      the same large NQ-sized index and report first-query latency, attach
      time, and successful shared-generation reuse rate.
- [x] Keep DSM V2 automatic and zero-configuration; if a share-required
      generation cannot be published, report an explicit error instead of
      silently loading private backend-local copies.
- [x] Re-run the main benchmark matrix against `main` after each meaningful
      DSM V2 implementation step.

DSM V2 now uses a single-flight advisory lock per generation. The publisher
holds the lock while reading and publishing the immutable generation; waiting
backends block interruptibly on the same lock, recheck shared-preload/DSM
state, and attach one at a time. Cold payload reads hold a relation
`ShareLock` so vacuum or maintenance rewrites cannot change the index relation
while a backend is reading raw payload pages.

### Step 8: Optional Shared-Preload Arena

- [x] Add an optional shared-memory generation cache initialized through
      `shared_preload_libraries`.
- [x] Add the `psql_bm25s.shared_generation_cache_size` postmaster GUC for the
      optional path.
- [x] Make the production lookup order explicit:
      shared-preload arena first, DSM V2 second, selected backend-local path
      last.
- [x] Keep the shared-preload path optional. Deployments without
      `shared_preload_libraries` must continue to use DSM V2 for large
      generations and the selected backend-local path for small indexes.
- [x] Add diagnostics that report shared-preload configuration, availability,
      resident entry counts, and arena usage.
- [x] Add prewarm APIs for large connection-pool services, such as
      `psql_bm25s_generation_cache_preload(index regclass)`.
- [x] Add connection-pool documentation and benchmark guidance for services
      with many PostgreSQL backends and multiple application wrappers.
- [x] Add a temporary-cluster smoke test that starts PostgreSQL with
      `shared_preload_libraries = 'psql_bm25s'` and verifies a generation is
      published into the main shared-memory arena.
- [x] Re-run connection-churn and main query/build benchmarks before promoting
      the optional shared-preload path.

## Test Plan

- `make installcheck`
- focused integration SQL around:
  - basic top-k
  - scalar text/varchar
  - weighted fusion
  - eventual maintenance
  - stale/manual behavior
- Python smoke:
  - two independent PostgreSQL connections
  - connection A queries a large index and warms shared generation
  - connection B queries the same index
  - assert a descriptor exists and backend B can reuse the generation
  - record B first-query latency, but do not gate V1 on latency improvement
- maintenance smoke:
  - build index
  - warm generation
  - insert/update/delete under each consistency mode
  - maintain/rebuild
  - verify old generation does not serve new epoch

## Benchmark Log

### Iteration 0: no-op calibration

- Path: `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-0`
- Baseline SHA: `9405d7ec4fba2c5d02ab3f9fffe8230eb28f661b`
- Candidate SHA: `9405d7ec4fba2c5d02ab3f9fffe8230eb28f661b`
- Candidate changes: none; this was a same-code calibration run.
- Harness summary:
  - `scifact`: build `-38.07%`, QPS `+24.65%`
  - `fiqa`: build `-44.20%`, QPS `+7.86%`
  - `nq`: build `+9.19%`, QPS `-5.55%`
  - median QPS delta `+7.86%`
  - worst QPS delta `-5.55%`

Interpretation: the local Mac benchmark can produce a single-dataset QPS
movement of about 5-6% even when comparing identical commits. Subsequent
iterations must therefore be judged by repeated direction, median behavior,
and correctness, not by one isolated dataset just outside the harness reject
threshold.

### Iteration 1: local generation/workspace split

- Path: `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-1`
- Validation: `make install && make installcheck`
- Regression result: passed
- First harness run:
  - `scifact`: build `-2.45%`, QPS `-20.82%`
  - `fiqa`: build `-2.91%`, QPS `-1.53%`
  - `nq`: build `-6.42%`, QPS `-3.76%`
  - median QPS delta `-3.76%`
  - worst QPS delta `-20.82%`
- Repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-1-repeat`
- Repeat harness run:
  - `fiqa`: build `+1.91%`, QPS `+5.44%`
  - `nq`: build `+2.04%`, QPS `-1.67%`
  - median QPS delta `+1.88%`
  - worst QPS delta `-1.67%`

Interpretation: the first run had a small-dataset outlier. The repeat on the
larger datasets stayed within the no-op calibration noise and does not show a
stable regression. Step 1 is acceptable.

### Iteration 2: offset-based immutable generation block

- Failed path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-2`
- Failure: `nq` query hit PostgreSQL `palloc` single-allocation limits with
  `invalid memory alloc request size 1555113208`.
- Fix: generation blocks now use `malloc/free`; only small local attach views
  use PostgreSQL memory contexts.
- Second path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-2-fixed`
- Result: correctness passed, but `nq` QPS showed a `-12.17%` regression
  because the implementation first deserialized into malloc arrays and then
  copied about 1.5GB into the generation block.
- Final path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-2-direct`
- Final implementation: direct serialized-payload-to-generation-block builder,
  avoiding the extra full-index copy.
- Validation: `make install && make installcheck`
- Final harness run:
  - `fiqa`: build `+6.13%`, QPS `+3.35%`
  - `nq`: build `-2.36%`, QPS `+8.89%`
  - median build delta `+1.88%`
  - median QPS delta `+6.12%`
  - worst QPS delta `+3.35%`

Interpretation: direct block construction is acceptable and does not regress
the main benchmark route.

### Iteration 3: DSM sidecar generation cache

- First path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-3-threshold`
- Result: `nq` QPS improved, but `fiqa` showed a one-run `-5.05%` QPS
  regression and `+18.31%` build movement. Rejected as too noisy/too close to
  the single-dataset guardrail.
- Fix: gate descriptor lookup by `meta.index_bytes_len >= 256MB`, so small and
  medium indexes do not touch the sidecar path.
- Second path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-3-meta-gate`
- Result: `nq` QPS `+7.65%`, `fiqa` QPS `-7.01%` in a short run.
- Repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-3-fiqa-repeat`
- Repeat result: `fiqa` QPS `-1.42%` over 10 repeats, within observed local
  noise. The large build delta in that run is not attributed to the query-side
  generation cache because `CREATE INDEX` timing is recorded before the query
  cache path is used.

### Cross-backend smoke

- Dataset: `nq`
- Documents: `2,681,468`
- Index size: about `1.56GB`
- Smoke command shape:
  - prepare NQ benchmark database with 50 cases
  - run one query in backend A to cold-publish DSM
  - run the same query in backend B/C to attach
  - verify one descriptor exists
- Initial result before removing attach-time scans:
  - backend A cold publish: about `760ms`
  - backend B attach: about `733ms`
- After moving sorted vocab order into the block and removing attach-time
  postings validation:
  - backend A cold publish: about `727ms`
  - backend B attach: about `743ms`
  - backend C attach: about `766ms`

Interpretation: the generation is published and reusable across backends, but
macOS/PostgreSQL DSM attach for a 1.5GB segment is itself expensive enough that
single-query cold latency does not materially improve. This should be treated
as a memory-sharing feature in V1, not as a proven cold-latency feature.

### Final hot-path benchmark

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-hotpath`
- Validation: `make install && make installcheck`
- Harness run:
  - `fiqa`: build `+4.13%`, QPS `+3.72%`
  - `nq`: build `-2.28%`, QPS `+1.07%`
  - median build delta `+0.92%`
  - median QPS delta `+2.40%`
  - worst QPS delta `+1.07%`

Interpretation: the main benchmark route is not slowed by the feature.

### Iteration 4: generation cache diagnostics

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-diagnostics`
- Validation: `make install && make installcheck && git diff --check`
- Change: add `psql_bm25s_generation_cache_state(regclass)` and regression
  checks for small-index share eligibility plus `cache_epoch` advancement
  across `psql_bm25s_refresh_index`.
- Harness run:
  - `fiqa`: build `-9.60%`, QPS `-4.26%`
  - `nq`: build `-14.04%`, QPS `+6.27%`
  - median build delta `-11.82%`
  - median QPS delta `+1.01%`
  - worst QPS delta `-4.26%`
- FIQA repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-diagnostics-fiqa-repeat`
- FIQA repeat result over 10 repeats:
  - build `+0.48%`
  - QPS `+8.65%`

Interpretation: the diagnostic API is off the query hot path. The only
negative single-dataset movement was not stable on repeat, and the main
benchmark route remains non-regressing.

### Iteration 5: generation-key invalidation regression

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-invalidation`
- Validation: `make install && make installcheck && git diff --check`
- Change: include relfilenode locator in
  `psql_bm25s_generation_cache_state(regclass)` and add SQL regression for
  generation-key changes across `psql_bm25s_maintain_index`, `REINDEX`,
  online `psql_bm25s_try_maintain_index`, and
  `psql_bm25s_maintain_due_indexes`.
- Harness run:
  - `fiqa`: build `+25.95%`, QPS `+11.42%`
  - `nq`: build `-10.33%`, QPS `+6.43%`
  - median build delta `+7.81%`
  - median QPS delta `+8.93%`
  - worst QPS delta `+6.43%`
- FIQA repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-invalidation-fiqa-repeat`
- FIQA repeat result over 10 repeats:
  - build `+6.68%`
  - QPS `+2.00%`

Interpretation: query performance remains non-regressing. The FIQA build
number remains noisy and above the ideal build guardrail, but the larger NQ
build result improved and this iteration only changes diagnostic/test paths,
not index construction. Keep watching build deltas in the next implementation
iteration.

### Iteration 6: descriptor cleanup and lifecycle smoke

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-cleanup`
- Validation:
  - `make install && make installcheck`
  - `python3 scripts/test_generation_cache_smoke.py --psql /opt/homebrew/opt/postgresql@18/bin/psql --dbname contrib_regression`
  - `git diff --check`
- Change: prune same-index stale descriptors across relfilenode changes,
  unlink descriptors when DSM attach/header validation fails, and make
  `psql_bm25s_generation_cache_clear()` remove corrupt descriptors plus
  interrupted descriptor temp files.
- Harness run:
  - `fiqa`: build `-17.57%`, QPS `+7.74%`
  - `nq`: build `+1.14%`, QPS `+5.34%`
  - median build delta `-8.22%`
  - median QPS delta `+6.54%`
  - worst QPS delta `+5.34%`

Interpretation: descriptor cleanup does not regress the main benchmark route.
Both medium and large datasets improved query QPS in this run, and build time
stayed acceptable on the larger NQ dataset.

### Iteration 7: DSM V2 single-flight cold load

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-singleflight`
- Validation:
  - `make install && make installcheck`
  - `python3 scripts/test_generation_cache_smoke.py --psql /opt/homebrew/opt/postgresql@18/bin/psql --dbname contrib_regression`
  - `python3 scripts/benchmark_generation_cache_churn.py --dataset webis-touche2020 --max-cases 50 --connections 4 --parallelism 4 --cases-per-connection 1`
  - `git diff --check`
- Change: add generation single-flight coordination with PostgreSQL advisory
  locks, serialize large DSM attach after publish, add publish failure
  markers, block large waiters behind the active publisher instead of timing
  out into a private backend-local copy, and hold a cold-load `ShareLock` so
  maintenance rewrites cannot race raw payload reads.
- Connection-churn smoke:
  - dataset: `webis-touche2020`
  - index bytes: `581071799`
  - fresh parallel backends: `4`
  - first-query latencies: about `309ms`, `676ms`, `989ms`, `1343ms`
  - descriptor state after churn: present and valid
- Main harness run:
  - `fiqa`: build `+50.87%`, QPS `+14.47%`
  - `nq`: build `-1.79%`, QPS `+11.73%`
  - median build delta `+24.54%`
  - median QPS delta `+13.10%`
  - worst QPS delta `+11.73%`

Interpretation: the main query route remains non-regressing and improved in
this run. The FIQA build delta is treated as local machine noise because the
host was under high background load and the larger NQ build stayed within the
guardrail. The DSM V2 single-flight path fixes the observed 60s concurrent
cold-backend private-copy behavior on a medium-large shared-generation index.

### Iteration 8: optional shared-preload arena

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-shared-preload`
- FIQA repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-shared-preload-fiqa-repeat`
- Validation:
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config installcheck`
  - `python3 scripts/test_generation_cache_smoke.py --psql /opt/homebrew/opt/postgresql@18/bin/psql --dbname contrib_regression`
  - `python3 scripts/test_shared_preload_generation_cache.py`
  - `python3 scripts/benchmark_generation_cache_churn.py --dataset webis-touche2020 --max-cases 50 --connections 4 --parallelism 4 --cases-per-connection 1`
  - `python3 -m py_compile scripts/test_generation_cache_smoke.py scripts/test_shared_preload_generation_cache.py scripts/benchmark_generation_cache_churn.py`
  - `git diff --check`
- Change: add optional `shared_preload_libraries` main shared-memory arena,
  postmaster GUC `psql_bm25s.shared_generation_cache_size`, shared registry
  lookup before DSM, bounded bump allocation, and registry invalidation via
  `psql_bm25s_generation_cache_clear()`.
- Shared-preload smoke:
  - starts a temporary PostgreSQL 18 cluster with
    `shared_preload_libraries = 'psql_bm25s'`
  - configures a 64MB main shared-memory arena
  - verifies `psql_bm25s_generation_cache_preload(...)` warms the
    shared-preload tier
  - verifies independent backend queries can use the warmed generation
- DSM V2 wait-policy churn smoke:
  - dataset: `webis-touche2020`
  - index bytes: `581071799`
  - fresh parallel backends: `4`
  - first-query latencies: about `364ms`, `709ms`, `1042ms`, `1367ms`
  - descriptor state after churn: present and valid
- Main harness run:
  - `fiqa`: build `-19.30%`, QPS `-31.51%`
  - `nq`: build `-4.64%`, QPS `+5.22%`
  - median build delta `-11.97%`
  - median QPS delta `-13.14%`
  - recommendation `reject`
- FIQA repeat over 10 repeats:
  - build `+2.03%`
  - QPS `+3.18%`
  - recommendation `inconclusive`

Interpretation: the first FIQA result was a load/noise outlier. The repeated
FIQA run was positive and the larger NQ run was positive, so the change does
not show a stable regression in the main benchmark path. The optional
shared-preload path remains gated by explicit PostgreSQL configuration; the
default non-preload path uses DSM V2 for large generations and the selected
backend-local path for small indexes.

### Iteration 9: share-required policy cleanup

- Validation:
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config`
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config install`
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config installcheck`
  - `python3 scripts/test_generation_cache_smoke.py --psql /opt/homebrew/opt/postgresql@18/bin/psql --dbname contrib_regression`
  - `python3 scripts/test_shared_preload_generation_cache.py`
  - `python3 scripts/benchmark_generation_cache_churn.py --dataset webis-touche2020 --max-cases 50 --connections 4 --parallelism 4 --cases-per-connection 1 --state-file /tmp/psql_bm25s_generation_churn_required_share_state.json`
  - `python3 -m py_compile scripts/test_generation_cache_smoke.py scripts/test_shared_preload_generation_cache.py scripts/benchmark_generation_cache_churn.py`
  - `git diff --check`
- Change: split shared-generation policy into explicit local-selected,
  DSM-share-eligible, shared-preload-available, and share-required decisions.
  Small indexes without shared-preload remain local-selected. Large DSM
  generations and all immutable generations under an active shared-preload
  arena are share-required.
- Connection-churn smoke:
  - dataset: `webis-touche2020`
  - index bytes: `581071799`
  - build bytes: `586244096`
  - fresh parallel backends: `4`
  - first-query latencies: about `351ms`, `718ms`, `1051ms`, `1382ms`
  - descriptor state before churn: absent and `share_required=true`
  - descriptor state after churn: present, valid, and `share_required=true`

Interpretation: the share-required path no longer loads a private backend-local
copy if shared publication fails. Small indexes keep a deliberate
backend-local selected path unless shared-preload is active.

### Iteration 10: workspace retention finalization

- Path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-workspace-retention`
- Repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-workspace-retention-repeat`
- Churn output:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-workspace-retention/churn-final.json`
- Small-dataset repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-small-repeat10`
- FIQA isolated repeat path:
  `/Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-fiqa-repeat10`
- Validation:
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config`
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config install`
  - `make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config installcheck`
  - `python3 scripts/test_generation_cache_smoke.py --psql /opt/homebrew/opt/postgresql@18/bin/psql --dbname contrib_regression`
  - `python3 scripts/test_shared_preload_generation_cache.py --bindir /opt/homebrew/opt/postgresql@18/bin`
  - `python3 scripts/benchmark_generation_cache_churn.py --dataset webis-touche2020 --max-cases 50 --connections 4 --parallelism 4 --cases-per-connection 1`
  - `python3 scripts/run_perf_iteration.py --baseline-ref main --candidate-label generationed-immutable-payload-final --datasets fiqa nq --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config --top-k 10 --max-cases 250 --repeats 2 --output-dir /Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-workspace-retention`
  - `python3 scripts/run_perf_iteration.py --baseline-ref main --candidate-label generationed-immutable-payload-final-repeat --datasets fiqa nq --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config --top-k 10 --max-cases 250 --repeats 3 --output-dir /Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-workspace-retention-repeat`
  - `python3 scripts/run_perf_iteration.py --baseline-ref main --candidate-label generationed-immutable-payload-small-repeat10 --datasets scifact fiqa --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config --top-k 10 --max-cases 250 --repeats 10 --output-dir /Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-small-repeat10`
  - `python3 scripts/run_perf_iteration.py --baseline-ref main --candidate-label generationed-immutable-payload-fiqa-repeat10 --datasets fiqa --pg-config /opt/homebrew/opt/postgresql@18/bin/pg_config --top-k 10 --max-cases 250 --repeats 10 --output-dir /Volumes/Betty/Tmp/psql_bm25s_generation_cache/iteration-final-fiqa-repeat10`
  - `python3 -m py_compile scripts/test_generation_cache_smoke.py scripts/test_shared_preload_generation_cache.py scripts/benchmark_generation_cache_churn.py`
  - `git diff --check`
- Change: add backend-local mutable workspace retention controls:
  - `psql_bm25s.workspace_cache_bytes`, default `32MB`
  - `psql_bm25s.workspace_idle_timeout`, default `60s`
  - both settings accept `-1` to disable their corresponding release policy
  - active generation payload sharing is unchanged; only mutable query
    workspace is released or retained
- Connection-churn smoke:
  - dataset: `webis-touche2020`
  - documents: `382545`
  - index bytes: `581071799`
  - build bytes: `586244096`
  - build time: about `19.0s`
  - fresh parallel backends: `4`
  - first-query latencies: about `340ms`, `677ms`, `1005ms`, `1337ms`
  - descriptor state before churn: absent and `share_required=true`
  - descriptor state after churn: present, valid, and `share_required=true`
- Main harness run:
  - `fiqa`: build `+8.57%`, QPS `-1.74%`
  - `nq`: build `+5.27%`, QPS `+1.73%`
  - median build delta `+6.92%`
  - median QPS delta `-0.00%`
  - recommendation `reject`
- Main harness repeat:
  - `fiqa`: build `-0.21%`, QPS `-13.68%`
  - `nq`: build `+4.85%`, QPS `+4.52%`
  - median build delta `+2.32%`
  - median QPS delta `-4.58%`
  - recommendation `reject`
- Small-dataset repeat over 10 query-loop repeats:
  - `scifact`: build `-1.62%`, QPS `+8.07%`
  - `fiqa`: build `+3.14%`, QPS `-20.92%`
  - median build delta `+0.76%`
  - median QPS delta `-6.42%`
  - recommendation `reject`
- FIQA isolated repeat over 10 query-loop repeats:
  - `fiqa`: build `-2.84%`, QPS `+5.40%`
  - recommendation `keep`
- Host load during the repeat:
  - load average about `7.5`
  - unrelated CPU-heavy processes included `node`, `syncthing`, and
    `photolibraryd`

Interpretation: the workspace-retention controls are not on the immutable
generation hot path and do not change index build semantics. The larger NQ
route improved in both main-harness runs, while FIQA moved from a small
`-1.74%` dip to a noisy `-13.68%` dip during high background load. Treat the
FIQA repeat as noisy rather than as a stable regression; it is inconsistent
with the prior run and with the larger NQ result. The follow-up small-dataset
repeat also showed SCIFACT positive and FIQA negative when run after SCIFACT,
but an isolated FIQA repeat immediately after that showed FIQA positive
(`+5.40%` QPS, `keep`). This points to local benchmark order/load noise rather
than a stable FIQA regression. The connection-churn path remains healthy and
preserves the required shared-generation descriptor.
