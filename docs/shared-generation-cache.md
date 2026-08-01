# Shared Generation Cache

`ii42` can keep large immutable decoded index payloads in a
server-visible generation cache. The goal is to reduce repeated cold-load,
decode, copy, and memory cost when many PostgreSQL backends query the same
large BM25 index.

For per-backend workspace limits, connection-pool sizing, and active warmup
commands, see [Connection Memory and Index Prewarming](connection-memory.md).

The durable source of truth remains the PostgreSQL index relation. Shared
generation cache entries are volatile acceleration structures. BM25-only small
indexes may still use a selected backend-local path, while large BM25
generations use DSM or shared-preload. SAE has a stricter contract: the model
runtime and mutable unified-delta cache require a positive postmaster-owned
shared-preload arena. SAE never falls back to a per-backend model session,
private unified cache, or full-corpus overlay for ordinary cross-backend
queries. The transaction that modified an SAE index may construct one exact,
non-published local read-your-writes view because a shared publisher cannot see
its uncommitted heap tuple; transaction cleanup destroys that view.

## Memory Ownership Contract

The production memory boundary is intentionally strict:

- relation-owned v3 base postings, manifests, and COW metadata are read through
  PostgreSQL shared buffers;
- the model runtime, exact-root registry, and reconstructible mutable unified
  cache are postmaster-owned shared-preload state;
- an ordinary backend may retain only bounded query workspace, lightweight
  handles, and a bounded transaction-local read-your-writes exception;
- no ordinary BM25 or SAE query may decode and retain a complete v3 generation,
  document table, vocabulary, or posting surface in backend-private memory;
- no SAE query may create a backend-local model session.

This is a correctness and availability contract, not only a performance goal.
Per-backend `O(index)` state multiplies with connection-pool size and can make an
otherwise correct index unusable.

Convergent-v3 foreground attach follows this contract. Public queries load a
checked bounded context and stream relation-owned posting, document, prefix,
and linked-L0 pages through fixed-size cursors. The complete decoded snapshot
loader is restricted to maintenance, diagnostics, and differential-test
oracles. Increasing-corpus and multi-backend RSS gates qualify the public path;
an exact-root marker alone is not accepted as proof of bounded private memory.

## Why This Matters For Connection Pools

Large RAG and knowledge-base deployments often have:

- a large upstream connection pool;
- several application services wrapping the same database;
- many PostgreSQL backend processes touching the same large BM25 indexes;
- cold or recycled connections that need a fast first query.

Without a server-visible generation cache, each backend may independently load
and decode the same large immutable payload. That wastes memory and makes
first-query latency expensive under connection churn.

The BM25 cache design is tiered so deployments can opt into stronger PostgreSQL
configuration. SAE deliberately requires the strongest tier to prevent memory
and model-session amplification under large connection pools.

## Cache Tiers

### Tier 0: Backend-Local Selected Path

This path is selected when the immutable generation is small and the optional
shared-preload arena is not active. A backend reads the index relation,
decodes the payload, and keeps its own local cache.

Use cases:

- small indexes;
- development environments;
- bounded BM25 lexical caches when no shared arena is configured.

Properties:

- no special PostgreSQL configuration;
- lowest operational risk;
- highest repeated memory and first-query cost under many backends.

### Tier 1: Dynamic Shared Memory Cache

The DSM path keeps immutable generation blocks in PostgreSQL dynamic shared
memory. It is automatic and does not require
`shared_preload_libraries`.

This path is the zero-configuration production sharing tier:

- the first backend publishes a large immutable generation;
- later backends attach the same generation when the generation key matches;
- descriptors, failure markers, and registry state are volatile;
- the index relation remains the durable source of truth;
- large share-eligible indexes wait behind the active publisher. If shared
  publication itself cannot succeed, the query errors rather than silently
  loading many private copies across a connection pool.

The DSM cache adds:

- per-generation single-flight coordination with PostgreSQL advisory locks, so
  many cold backends do not all publish the same generation;
- blocking, interruptible waits behind the active publisher for large
  share-eligible generations. A waiting backend rechecks shared cache state
  after the publisher releases the generation lock instead of timing out into
  its own backend-local copy;
- serialized large-segment attach after a publish, avoiding concurrent attach
  stampedes under connection churn;
- cold-load `ShareLock` protection so maintenance rewrites cannot change the
  index relation while a backend is reading raw payload pages;
- publish-failure markers and cache clear cleanup for failed publishes,
  corrupt descriptors, interrupted temp descriptors, and old lock files;
- a connection-churn benchmark that measures first-query latency across fresh
  PostgreSQL backends.

DSM still has a hard limit: every backend may need to attach/map the DSM
segment. For very large indexes, that mapping cost can be visible even when
decode/copy is avoided.

### Tier 2: Shared-Preload Arena

The strongest path is a shared-memory arena initialized by
`shared_preload_libraries`. It is optional for BM25-only indexes and mandatory
for SAE.

Deployment shape:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '8GB'
```

In this mode, PostgreSQL reserves the cache arena during server start. Backend
processes inherit the mapping from the postmaster, so a fresh backend should
only need registry lookup and a lightweight local view before querying a
resident generation.

Each registry entry records both its logical payload length and its aligned
physical allocation capacity. Arena `used` and rewind decisions use physical
capacity, including one-byte warm markers and small tombstone sets; pressure
metrics continue to report logical active payload bytes. Reusing an interior
retired block for a smaller payload preserves the larger allocation capacity,
so mixed-size index churn does not leak reusable arena space. An undersized
retired interior block also retains its own registry slot; only a genuinely
empty slot may describe a new tail allocation, preventing the old hole from
becoming untracked.

The resident-generation registry is sized automatically from the configured
arena. It is not a per-cycle preload drain limit: startup warmup keeps walking
all marked `auto_preload` indexes until every due resident that fits the arena
has been attempted.

On Linux, the arena is marked with `MADV_HUGEPAGE` when the extension
initializes shared memory. This is a best-effort latency hint for deployments
that set `/sys/kernel/mm/transparent_hugepage/shmem_enabled=advise`: resident
generations can then use shared transparent huge pages, reducing the page-table
fault cost when a fresh PostgreSQL backend first scans a large resident index.
The hint is optional and does not affect correctness.

This is the intended path for large connection-pool services where first-query
latency matters.

Indexes can opt into best-effort background preload with the `auto_preload`
reloption:

```sql
CREATE INDEX docs_bm25_idx
    ON docs USING ii42 (body)
    WITH (auto_preload = 10);
```

`auto_preload = 0` is the default and only disables proactive background
preload. Positive values mark an index as preloadable; larger values are
attempted first. Equal-priority indexes are attempted by descending relation
size, then OID, so large hot generations reach the shared arena before smaller
indexes when services restart. The shared-preload background worker uses the
same global worker cap as eventual-consistency maintenance, but warmup has its
own
`ii42.preload_timer_interval_ms`. Each warmup cycle drains all currently
due marked indexes in priority order, so startup does not need a separate
batch-size setting and can finish residency before rebuild/catch-up work is
considered. This lets startup drain marked indexes quickly even when
rebuild/catch-up is throttled by
`ii42.maintenance_timer_interval_ms`. Workers skip indexes that are
already resident, currently loading, locked, physically corrupt, or too large
for the remaining arena. A stale but physically readable legacy generation is
still preloaded first; the next maintenance cycle can then rebuild it into the
current layout without forcing queries into a cold path. Startup and
catch-up cycles prioritize preload before maintenance so marked indexes reach
the low-latency query path before background rebuild work starts. After
maintenance publishes a descendant root, the old exact-root marker is retired
and the worker prewarms the replacement relation pages. A later preload cycle
is the fallback when direct prewarm is not possible.

For eventual-consistency indexes, the auto-preload worker also warms bounded
linked-L0 and immutable-segment pages from the PostgreSQL index relation when
those records remain eligible for query-time traversal. Current convergent
roots stay relation-owned and use PostgreSQL shared buffers; only test-only
legacy decoded generations may occupy the II-42 arena. For `sae=false`, the
dynamic acceleration payload is a lexical delta cache.
For `sae=true`, one unified delta cache contains both lexical and semantic
postings. Warming relation pages and publishing the exact reconstructible cache
keeps foreground queries from paying cold `DataFileRead` and decode latency
after restart or active ingest. Indexes whose metapage does not identify a
segmented active generation are no longer query-compatible; diagnostics report
`unsupported_storage_layout`, and background or manual maintenance must rebuild
them from the heap.

The shared-preload descriptor key includes the on-disk storage version. That is
intentional: after online maintenance publishes a segmented replacement, a
backend cannot accidentally attach an obsolete resident payload whose metapage
identity belonged to a previous storage layout. Resident payloads are copied
into shared memory; retired on-disk generation pages can only be reused after a
non-blocking relation-lock fence proves no disk reader is still using them.

When the shared-preload arena is configured, first use of an unmarked
share-capable index still uses shared publication. The difference is that
`auto_preload = 0` does not spend background startup capacity on that index
before it is queried.

Shared publication is single-flight per generation. If another backend is
already loading the exact same generation into the arena, foreground queries
wait for that resident entry to become ready instead of reserving another slot
or privately loading a second copy.

Automatic maintenance also obeys
`ii42.maintenance_rebuild_memory_budget`. The worker chooses rebuild
builders conservatively because the shared-preload arena is usually protecting
foreground query latency:

| Builder | Automatic condition |
| --- | --- |
| `semantic_stream` | Model-backed retained document maps, `work_mem`, and bounded encoder state fit the budget; posting construction and publication spill/stream. |
| `standard` | `standard_estimated_bytes <= budget_bytes * 0.60` and active payload is below the standard payload cap. |
| `compact` | Standard was rejected, `compact_estimated_bytes <= budget_bytes * 0.75`, and active payload is below the compact payload cap. |
| `spill` | Compact was rejected and `spill_estimated_bytes <= budget_bytes`. |
| skip | Spill estimate also exceeds `budget_bytes`; maintenance returns `reason=memory_budget`. |

The standard and compact headroom is deliberate. Their coarse estimates do not
fully capture allocator fragmentation, PostgreSQL executor state, or the memory
pressure from resident shared-preload generations. A skipped rebuild does not
evict a readable resident generation. This is intentionally conservative for
large indexes: queries should continue to use the resident generation, while an
operator can raise the budget or schedule a controlled rebuild window.

Typical large-index configuration:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '64GB'
ii42.maintenance_worker_limit = 1
ii42.preload_timer_interval_ms = 1000
ii42.maintenance_timer_interval_ms = 60000
ii42.maintenance_rebuild_memory_budget = '32768MB'
```

Verify runtime state with:

```sql
SELECT ii42_generation_cache_state('docs_bm25_idx'::regclass);
```

The state includes `shared_preload_resident`,
`shared_preload_admission_state`, shared-preload candidate/free bytes,
evictability flags, relation-entry eviction counters, auto-preload admission
miss counters, `shared_preload_access_clock`, `rebuild_builder`,
`standard_estimated_bytes`, `compact_estimated_bytes`,
`spill_estimated_bytes`, `rebuild_budget_bytes`, `active_background_workers`,
`active_preload_workers`, and `active_index_maintenance_workers`.
The background worker slot is shared by preload and rebuild catch-up, so use
the phase-specific counters and `pg_stat_activity.application_name` to
distinguish warmup from true index maintenance.

Standby servers run the same preload-only path. They never rebuild an index
while in recovery, but when WAL replay makes a newer generation visible, the
standby can retire its old resident identity and preload the replicated current
generation into the appropriate local tier. Convergent v3 relation pages are
prewarmed through PostgreSQL shared buffers and represented by a small exact-root
marker; legacy v2 decoded payloads use the II-42 arena. Because WAL replay does
not execute foreground preload-hint hooks, a standby performs a bounded
catalog-only reconciliation at the greater of five seconds and
`ii42.preload_timer_interval_ms`; it does not scan source rows or publish
relation state.

Properties:

- optional for BM25-only indexes and required for SAE creation and query;
- best fit for large indexes and many PostgreSQL backends;
- requires PostgreSQL configuration and restart;
- mutable caches and legacy decoded generations are bounded by configured shared
  memory; convergent v3 base pages use PostgreSQL's buffer cache;
- for legacy v2 storage, immutable generations first try the
  shared-preload tier. DSM-eligible large generations are still share-required
  and error if no shared tier can publish them. Small non-DSM generations may
  fall back to a backend-local decode only when attach/wait/publish plus
  pressure eviction cannot admit them.

For SAE, relation-owned base posting pages remain in PostgreSQL shared buffers;
the arena holds only runtime state, generation markers, and reconstructible
mutable unified-delta entries. It is not a private or second durable index.
For eligible hot lexical terms, the worker may also publish one bounded,
exact-root score-sorted projection of an authoritative persistent impact fold.
This volatile projection is an accelerator only: it is neither a durable fold
nor an independent index.

## Lookup Order

The required convergent-root lookup order does not decode a second base-generation
image. Checked manifest and posting pages remain relation-owned, normal reads
use PostgreSQL shared buffers, and preload records one exact-root marker after
prewarming those pages. The arena remains authoritative only for
reconstructible mutable lexical/unified caches and their exact identities.

Foreground convergent queries use bounded page-native lookup. The full loader remains
available only for maintenance, scrub, diagnostics, and test oracles. A simple
positive one-term query may attach an exact-root shared hot-fold projection
when all of its eligibility checks pass. Complex, weighted, stale-root,
active-L0, nonpositive, or visibility-sensitive shapes use the same exact
page-native scorer instead of materializing a private generation.

Queries never construct the hot-fold projection. Publication is worker-only
and requires the matching persistent impact fold, statistics epoch, read root,
and empty active/pending L0. Cache clear, eviction, or postmaster restart leaves
the persistent fold authoritative and creates observable republish debt. A
later bounded maintenance action reconstructs the shared projection. Until
then, or when arena admission lacks capacity, queries remain exact through the
page-native impact path and may only be slower. A root transition immediately
invalidates the prior projection identity.

The legacy v2 BM25 lookup order is:

1. Try the optional shared-preload arena when it is configured and the
   generation is resident.
2. If the arena is configured but the generation is not resident, marked
   `auto_preload` indexes wake the background preloader and wait for residency.
   Unmarked indexes wait for an active shared publisher when one exists;
   otherwise the first backend performs a single-flight publish into the
   shared-preload arena and later backends attach the resident generation.
3. Try the zero-configuration DSM cache for large generations when the arena is
   unavailable or cannot accept the generation. If DSM publication cannot
   succeed for a DSM-eligible large generation, report an error instead of
   privately cold-loading one copy per backend.
4. Use backend-local decode for small non-DSM indexes when the shared-preload
   arena is unavailable or cannot admit the generation, and for materialized
   overlays that are query/transaction-sensitive.

This keeps deployment flexible:

- operators who can change PostgreSQL config get the lowest connection-pool
  first-query cost;
- operators who cannot change config still get DSM-based memory sharing;
- DSM-eligible large generations avoid silent private-copy amplification.

SAE does not use that fallback ladder. It requires Tier 2 and attaches only the
exact shared mutable identity. A miss wakes a bounded targeted publisher; the
query waits up to `ii42.sae_delta_cache_wait_timeout` and fails closed rather
than accepting an older prefix, building an ordinary local fallback, or
scanning the corpus. The modifying transaction's exact non-published
read-your-writes view is the sole exception.

## Generation Key

A shared generation is valid only when the current index metapage matches the
generation key.

The key includes:

- database OID;
- index OID;
- relfilenode locator;
- metapage version and flags;
- `cache_epoch`;
- source type;
- payload sizes;
- document count;
- pending delta counters and exact delta page extent;
- semantic runtime contract signature when applicable.

`REINDEX`, `ii42_index_refresh(...)`,
`ii42_index_maintain(...)`, and staged eventual maintenance all produce
a new observable generation key.

## Operational APIs

Current diagnostics:

- `ii42_generation_cache_state(index regclass)` reports observable
  generation key details, DSM share eligibility, whether sharing is currently
  required, descriptor validity, mapped DSM size, shared-preload
  configuration, shared-preload availability, resident entry counts, whether
  the requested index is resident or loading, arena usage, candidate admission
  state, reusable arena blocks, foreground eviction counters, bounded
  auto-preload admission-miss diagnostics, obsolete entries, active
  shared-preload references, background worker slots split into preload versus
  index-maintenance phases, and cheap payload health fields such as
  `payload_health`, `payload_health_reason`, and `rebuild_required`.
- In `pg_stat_activity`, preload work reports `application_name =
  'ii42 preload'` and real rebuild catch-up reports
  `application_name = 'ii42 maintenance'`. The supervisor and
  maintenance-capable launch slot use `ii42 background`; that label means
  the worker may run both phases, not that query readiness waits for rebuild.
- `ii42_generation_cache_clear()` clears backend-local state and
  best-effort volatile shared-generation descriptors, failure markers,
  interrupted temp descriptors, old lock files, and shared-preload registry
  entries. Main shared-memory blocks that no backend still references become
  immediately reusable; blocks with live backend-local views are marked
  obsolete and reclaimed when those backends release them.
- `ii42_generation_cache_preload(index regclass)` warms the best
  available tier for one index. For convergent v3 it prewarms relation-owned
  pages through PostgreSQL's buffer cache and records a small exact-root marker;
  it does not copy the base payload into the II-42 arena. Legacy v2 payloads can
  still populate the arena before application traffic reaches the connection
  pool. Model-backed indexes warm only their active unified generation and exact
  unified delta cache. They never publish a semantic-only delta. Eventual
  pending mutations remain relation-owned lexical-pending records until bounded
  background encoding appends matching semantic completions to the same delta.
  Normal maintenance later seals or folds the completed eligible prefix into a
  descendant manifest; shared descriptors are disposable acceleration state, not another
  mutation lifecycle.

Unified tail caches are immutable and single-flight per exact identity. A
root or L0 change makes an old entry ineligible, while active leases
keep its memory valid until readers release it. PostgreSQL restart and physical
replication preserve only relation pages; a primary or standby reconstructs the
cache on first use. Readers acquire the relation and shared generation barrier
before reading the manifest root and exact linked-L0 identity, then keep that
barrier through cache acquisition. Append-only identity changes are refreshed
in place; the single-flight publisher briefly fences appends for one exact
build. Descendant publication uses the same relation-before-barrier order.

Shared-preload references are leased by the active scan, SRF call, or
transaction, not by the lifetime of an idle connection-pool backend. This keeps
obsolete generations reclaimable after a publish without waiting for
application connections to be closed.

Workspace retention is intentionally controlled separately from immutable
generation sharing. `ii42.workspace_cache_bytes` defaults to `32MB` per
backend and `ii42.workspace_idle_timeout` defaults to `60s`; see
[Connection Memory and Index Prewarming](connection-memory.md) for sizing
guidance.

Future non-blocking diagnostics that may be useful in production include:

- active cache tier: `shared_preload`, `dsm`, or `backend_local`;
- failed attach count;
- invalidated generation count;

## Benchmark Requirements

The normal query/build benchmark matrix must remain non-regressing.

Additional cache-specific benchmarks should cover:

- exact top-k, TID order, and score parity against the test-only full-overlay
  oracle;
- zero base full scans whenever unified delta records are present;
- delta levels 0, 1, 32, threshold, and above-threshold;
- 32-backend cold single-flight publication;
- restart and hot-standby reconstruction;
- retained backend memory across increasing base document counts;
- zero-arena BM25-only backend-local correctness.

- many fresh PostgreSQL backends querying the same large index;
- first-query latency distribution for backend-local, DSM, and shared-preload
  tiers;
- resident shared-memory bytes and per-backend private memory;
- repeated `REINDEX` or maintenance generation changes;
- descriptor corruption, shared-memory attach failure, and required-share
  error behavior.

Current connection-churn harness:

```bash
python3 scripts/benchmark_generation_cache_churn.py \
    --dataset webis-touche2020 \
    --max-cases 50 \
    --connections 4 \
    --parallelism 4 \
    --cases-per-connection 1
```

The key production benchmark is not only query QPS. It is also:

```text
fresh backend first-query latency under connection-pool churn
```

That benchmark remains important for optional BM25 shared-preload deployment.
For SAE, shared-preload is a correctness and resource-isolation prerequisite,
and the unified-delta pressure/concurrency benchmark is the promotion gate.

Current shared-preload smoke:

```bash
python3 scripts/test_shared_preload_generation_cache.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

The generation-cache smoke explicitly creates a test-only legacy v2 BM25 index.
It validates decoded payload publication, independent backend attachment,
pressure eviction, pinning, and replacement-generation reclamation in the
legacy compatibility tier. Fresh product indexes are v3 and are covered by the
exact-root lifecycle and auto-preload tests below.

Current cache-lifecycle regression bundle:

```bash
python3 scripts/test_shared_preload_lifecycle_closure.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_shared_preload_auto_preload.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_shared_preload_generation_rollout.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_generation_cache_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql \
    --dbname postgres
```

These checks cover:

- a convergent v3 payload larger than the II-42 arena using PostgreSQL
  buffer-cache prewarm plus one exact-root marker, with no DSM admission miss;
- marked v3 roots warming in priority order while unmarked foreground reads do
  not pollute the preload registry or evict marked roots;
- explicit legacy v2 decoded-payload pressure eviction and pinning;
- legacy v2 generation rollout while old pinned residents become obsolete and
  reusable;
- required-share legacy generations not silently becoming backend-local copies.
