# Shared Generation Cache

`psql_bm25s` can keep large immutable decoded index payloads in a
server-visible generation cache. The goal is to reduce repeated cold-load,
decode, copy, and memory cost when many PostgreSQL backends query the same
large BM25 index.

For per-backend workspace limits, connection-pool sizing, and active warmup
commands, see [Connection Memory and Index Prewarming](connection-memory.md).

The durable source of truth remains the PostgreSQL index relation. Shared
generation cache entries are volatile acceleration structures. Small indexes
without the optional shared-preload arena can still use a selected
backend-local cache path. For generations that are intended to be shared, the
extension waits for a publisher or reports a shared-cache error instead of
silently loading many private copies across a connection pool.

## Why This Matters For Connection Pools

Large RAG and knowledge-base deployments often have:

- a large upstream connection pool;
- several application services wrapping the same database;
- many PostgreSQL backend processes touching the same large BM25 indexes;
- cold or recycled connections that need a fast first query.

Without a server-visible generation cache, each backend may independently load
and decode the same large immutable payload. That wastes memory and makes
first-query latency expensive under connection churn.

The cache design is tiered so high-performance deployments can opt into a
stronger PostgreSQL configuration, while smaller deployments still work without
extra setup.

## Cache Tiers

### Tier 0: Backend-Local Selected Path

This path is selected when the immutable generation is small and the optional
shared-preload arena is not active. A backend reads the index relation,
decodes the payload, and keeps its own local cache.

Use cases:

- small indexes;
- development environments;
- materialized delta overlays that are query/transaction-sensitive.

Properties:

- no special PostgreSQL configuration;
- lowest operational risk;
- highest repeated memory and first-query cost under many backends.

### Tier 1: DSM V2 Zero-Configuration Cache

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

DSM V2 adds:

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

### Tier 2: Optional Shared-Preload Arena

The strongest path is an optional shared-memory arena initialized by
`shared_preload_libraries`.

Deployment shape:

```conf
shared_preload_libraries = 'psql_bm25s'
psql_bm25s.shared_generation_cache_size = '8GB'
```

In this mode, PostgreSQL reserves the cache arena during server start. Backend
processes inherit the mapping from the postmaster, so a fresh backend should
only need registry lookup and a lightweight local view before querying a
resident generation.

This is the intended path for large connection-pool services where first-query
latency matters.

Indexes can opt into best-effort background preload with the `auto_preload`
reloption:

```sql
CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (body)
    WITH (auto_preload = 10);
```

`auto_preload = 0` is the default and disables automatic preload. Positive
values mark an index as preloadable; larger values are attempted first, and
equal values have no ordering guarantee. The shared-preload maintenance worker
uses the same global worker cap as eventual-consistency maintenance, but
warmup has its own `psql_bm25s.preload_timer_interval_ms` and bounded
`psql_bm25s.auto_preload_drain_limit`. This lets startup drain multiple marked
indexes quickly even when rebuild/catch-up is throttled by
`psql_bm25s.maintenance_timer_interval_ms`. Workers skip indexes that are
already resident, currently loading, locked, physically corrupt, or too large
for the remaining arena. A stale but physically readable generation is still
preloaded first; the next maintenance cycle can then rebuild and publish a
clean generation without forcing queries into a cold path. Startup and
catch-up cycles prioritize preload before maintenance so marked indexes reach
the low-latency query path before background rebuild work starts. After
maintenance publishes a new generation, the old resident generation is retired
and a later preload cycle warms the new one.

Automatic maintenance also obeys
`psql_bm25s.maintenance_rebuild_memory_budget`. The worker admits the standard
in-memory builder when its estimate fits, falls back to the compact in-memory
builder when only the compact estimate fits, and skips the rebuild with
`reason=memory_budget` when neither fits. A skipped rebuild does not evict a
readable resident generation. This is intentionally conservative for large
indexes: queries should continue to use the resident generation, while an
operator can raise the budget, schedule a controlled rebuild window, or wait for
the spill builder path.

Standby servers run the same preload-only path. They never rebuild an index
while in recovery, but when WAL replay makes a newer generation visible, the
standby can retire its old resident generation and preload the replicated
current generation into its own shared-memory arena.

Properties:

- optional, never required for correctness;
- best fit for large indexes and many PostgreSQL backends;
- requires PostgreSQL configuration and restart;
- cache size is bounded by configured shared memory;
- when the arena is active, immutable generations are intended to be shared.
  If publication cannot succeed and no DSM tier can publish the generation,
  the query reports an error instead of silently falling back to private
  backend-local copies.

## Lookup Order

The intended production lookup order is:

1. Try the optional shared-preload arena when it is configured and the
   generation is resident.
2. Try the zero-configuration DSM cache.
3. Use backend-local decode only when the generation is explicitly selected
   for the local path, such as a small index without shared-preload or a
   materialized overlay.

This keeps deployment flexible:

- operators who can change PostgreSQL config get the lowest connection-pool
  first-query cost;
- operators who cannot change config still get DSM-based memory sharing;
- share-intended generations avoid silent private-copy amplification.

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
- pending delta counters.

`REINDEX`, `psql_bm25s_index_refresh(...)`,
`psql_bm25s_index_maintain(...)`, and staged eventual maintenance all produce
a new observable generation key.

## Operational APIs

Current diagnostics:

- `psql_bm25s_generation_cache_state(index regclass)` reports observable
  generation key details, DSM share eligibility, whether sharing is currently
  required, descriptor validity, mapped DSM size, shared-preload
  configuration, shared-preload availability, resident entry counts, whether
  the requested index is resident or loading, arena usage, reusable arena
  blocks, obsolete entries, active shared-preload references, and cheap payload
  health fields such as `payload_health`, `payload_health_reason`, and
  `rebuild_required`.
- `psql_bm25s_generation_cache_clear()` clears backend-local state and
  best-effort volatile shared-generation descriptors, failure markers,
  interrupted temp descriptors, old lock files, and shared-preload registry
  entries. Main shared-memory blocks that no backend still references become
  immediately reusable; blocks with live backend-local views are marked
  obsolete and reclaimed when those backends release them.
- `psql_bm25s_generation_cache_preload(index regclass)` warms the best
  available cache tier for one index. In a configured shared-preload
  deployment, it can populate the main shared-memory arena before application
  traffic reaches the connection pool.

Shared-preload references are leased by the active scan, SRF call, or
transaction, not by the lifetime of an idle connection-pool backend. This keeps
obsolete generations reclaimable after a publish without waiting for
application connections to be closed.

Workspace retention is intentionally controlled separately from immutable
generation sharing. `psql_bm25s.workspace_cache_bytes` defaults to `32MB` per
backend and `psql_bm25s.workspace_idle_timeout` defaults to `60s`; see
[Connection Memory and Index Prewarming](connection-memory.md) for sizing
guidance.

Planned production diagnostics should also report:

- active cache tier: `shared_preload`, `dsm`, or `backend_local`;
- failed attach count;
- evicted or invalidated generation count;

## Benchmark Requirements

The normal query/build benchmark matrix must remain non-regressing.

Additional cache-specific benchmarks should cover:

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

That benchmark is required before promoting the optional shared-preload path
as the recommended deployment for large multi-application services.

Current shared-preload smoke:

```bash
python3 scripts/test_shared_preload_generation_cache.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

The smoke starts a temporary PostgreSQL cluster with `psql_bm25s` in
`shared_preload_libraries`, configures a bounded main shared-memory arena,
builds a small BM25 index, prewarms it, runs queries from independent `psql`
backends, and asserts that the shared-preload arena has one ready resident
generation.
