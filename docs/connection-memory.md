# Connection Memory and Index Prewarming

This page describes how `ii42` manages memory across PostgreSQL
backends, how to size connection pools, and how to actively prewarm large
BM25-only and model-backed indexes.

The important split is:

- Immutable generation payloads are either decoded BM25 contents or
  relation-owned unified posting pages. Large BM25 payloads are shared through
  DSM by default; unified posting pages use PostgreSQL's shared buffer cache.
  BM25 can optionally use shared-preload for predictable warmup. SAE requires
  shared-preload for its model runtime and mutable unified-delta cache.
- Mutable query workspace is backend-local scratch memory used while scoring
  and ranking. It is not shared, because it is tied to one query execution and
  one backend snapshot.

## Memory Model

For a large index, the ideal production shape is:

```text
shared immutable generation payload  +  small bounded per-backend workspace
```

The shared payload avoids `index_size * connection_count` memory growth. The
remaining per-backend workspace is intentionally bounded by default so a large
connection pool does not keep all query scratch buffers resident forever.

Resident memory tools can be misleading:

- RSS can count a shared DSM or shared-preload mapping in every backend.
- PSS is usually better for understanding proportional shared-memory cost.
- Private dirty/anonymous memory is the best signal for backend-local
  workspace growth.

## Build And Rebuild Memory

Build throughput and query latency use different runtime shapes. A model-backed
`CREATE INDEX`, `REINDEX`, or full lifecycle rebuild sends checkout-bounded
batches to the shared encoder pool. An application `ii42_search(...)` request
sends one text immediately and never waits to form a batch. Workers execute
requests in parallel. One builder may keep two document batches in flight and
consumes their results in source-row order. While the full pool is healthy, at
most `runtime_worker_count - 1` workers execute document batches, preserving
one query execution lane. Document admission can occupy at most seven of the
eight response slots, preserving query admission as well. The default
two-worker pool therefore executes one build batch while the next waits; three
or more workers permit two batches from one build to execute concurrently. At
most two document requests may wait, so concurrent builds and mutation
encoding backpressure writers instead of filling the queue ahead of queries.
The supported one-worker mode remains functional for constrained deployments,
but it cannot reserve a physical execution lane: document inference and online
queries serialize until another worker is configured.

The model-backed builder does not materialize the complete unified posting
payload in backend memory:

- the physical TID map and per-document posting starts remain O(documents);
- each semantic decoder SPI rowset is released immediately after its batch;
  the long-lived SPI connection retains only the prepared decoder plan;
- document posting pairs, impact-head starts, impact-head pairs, and the final
  compact payload use PostgreSQL temporary files;
- impact-head ordering uses PostgreSQL `tuplesort`, so `work_mem` bounds its
  in-memory portion and larger sorts spill automatically;
- generation publication copies the final temporary payload page by page into
  the same atomic relation-owned manifest.

`ii42_generation_cache_state(...)` reports `rebuild_builder=semantic_stream`
for this path. Its admission estimate includes retained document maps,
`work_mem`, and a fixed allowance for bounded encoder/SPI state. It does not
multiply the complete semantic payload size as though that payload were a
backend allocation.

This trades RAM for temporary I/O. Capacity planning must leave room in
`temp_tablespaces` (or the PostgreSQL data volume when no temp tablespace is
configured) for posting-pair streams, external-sort runs, and one compact
payload. Explicit builds continue with the bounded path even when the automatic
maintenance budget is exceeded; automatic maintenance preserves the readable
generation and reports `reason=memory_budget` instead of forcing swap.

## Workspace Retention Settings

These settings are ordinary PostgreSQL GUCs. Users do not need to configure
them for normal deployments.

| Setting | Default | Meaning |
| --- | --- | --- |
| `ii42.workspace_cache_bytes` | `32MB` | Maximum mutable query workspace retained by one backend after a query finishes. Workspaces larger than this are released at the end of the query. |
| `ii42.workspace_idle_timeout` | `60s` | How long an idle backend may keep retained mutable workspace. Reclamation is lazy and happens the next time that backend touches a `ii42` index. |
| `ii42.runtime_worker_count` | `2` | Number of parallel shared inference workers, from `1` through `8`. Two or more workers reserve one physical query lane; one worker is a serialized low-capacity mode. Each worker can retain independent model sessions, so increase only after measuring throughput and resident memory. This is a postmaster setting. |
| `ii42.runtime_liveness_timeout` | `5min` | Maximum wall-clock duration of one ONNX Runtime `Run`. Cancellation or expiry requests cooperative termination; a run that does not stop within the five-second termination grace exits only its worker process and is restarted by PostgreSQL. `0` disables this guard. This is a postmaster setting, not a SQL query deadline. |
| `ii42.control_database` | `postgres` | Stable, connectable database used by the runtime workers for catalog-safe model validation and by the cluster maintenance supervisor. Application databases are visited by short-lived workers and are not pinned. Use a dedicated non-template database when `postgres` is not stable. This is a postmaster setting. |
| `ii42.onnxruntime_session_cache_size` | `1` | Maximum retained ONNX Runtime sessions per runtime worker. Product query backends do not hold model sessions. `0` releases a session after each request; positive values retain a bounded LRU cache, capped at `16`. This is a postmaster setting. |
| `ii42.onnxruntime_intra_op_threads` | `0` | Explicit CPU threads inside each ONNX operation. With one worker, `0` keeps the runtime default. With multiple workers, `0` automatically divides half of online CPUs across workers to prevent nested-pool oversubscription. A positive value overrides the per-worker cap. This is a postmaster setting. |
| `ii42.sae_local_delta_cache_max_records` | `100000` | Maximum durable delta records in one exact transaction-local SAE view. This applies only to read-your-writes and older-snapshot exceptions, not ordinary shared-cache queries. |
| `ii42.sae_local_delta_cache_max_bytes` | `256MB` | Aggregate retained-byte budget for exact transaction-local SAE views in one backend. An oversized view fails immediately with SQLSTATE `54000` instead of amplifying backend memory. |
| `ii42.sae_transaction_mutation_max_bytes` | `64MB` | Per-transaction retained-byte budget across pending SAE mutation batches and indexes. The largest active batch is serialized before a new row crosses the budget; one row larger than the budget fails with SQLSTATE `54000`. |
| `ii42.sae_delta_cache_headroom_percent` | `25` | Shared-arena percentage reserved before aggregate active unified-delta pressure triggers compaction. Accepted values are 10 through 45. |

`workspace_cache_bytes = 0` releases mutable query workspace after every query.
`workspace_cache_bytes = -1` keeps workspace without a size cap in the current
backend. The uncapped mode is mainly useful for controlled benchmark runs or
small fixed-size connection pools.

`workspace_idle_timeout = 0ms` makes retained workspace expire on the next
`ii42` cache entry after it was used. It does not interrupt an active
query.

`onnxruntime_session_cache_size = 0` is useful for cold-load tests and
debugging model lifecycle issues. The default `1` lets each runtime worker keep
one loaded model session for repeated text queries. It can also retain
additional sessions when multiple semantic indexes use different checkouts.
Product query backends call the shared runtime pool and do not retain model
sessions. The upper memory bound is approximately `runtime_worker_count`
multiplied by the per-worker session-cache footprint, so keep both values
small until the promoted model artifacts define measured memory costs.

`runtime_worker_count`, `runtime_liveness_timeout`, `control_database`,
`onnxruntime_session_cache_size`, and `onnxruntime_intra_op_threads` are
restart-only operational controls and do not alter model output, posting
layout, or the index contract signature. Size the worker and session controls
together from measured concurrent build/query load rather than from document
batch size. The control database must exist and remain connectable for the
postmaster lifetime.

`workspace_idle_timeout = -1` disables idle-time workspace release. If both
`workspace_cache_bytes` and `workspace_idle_timeout` are set to `-1`, the
backend keeps mutable workspace until the cached index generation is
invalidated, the backend exits, or `ii42_generation_cache_clear()` is
called.

The workspace and local-delta settings affect backend-local scratch or
transaction state; they do not evict immutable DSM or shared-preload generation
payloads. The two `sae_local_delta_cache_*` budgets cover the bounded exact
read-your-writes and older-snapshot exception. At most four views may be
retained per backend, their combined retained bytes stay under the configured
byte budget, and each view is keyed by complete delta identity plus snapshot
visibility. `sae_transaction_mutation_max_bytes` separately bounds source rows
retained before durable mutation-batch serialization. Local DML invalidates the
affected index entry; transaction end, prepare, abort, and cache clear release
all entries. Ordinary readers still use the shared arena and do not create
private unified caches.

The shared unified-delta pressure budget is cluster-wide rather than
per-index. Diagnostics report active bytes already held by all exact
unified-delta segments, the current index's estimated missing tail, projected
aggregate bytes, low/high watermarks, and remaining projected headroom.
Crossing the high watermark requests incremental compaction before admission
becomes impossible. A bounded keyed registry remembers exact identities whose
compiled payload is larger than the arena, so repeated queries fail
immediately with SQLSTATE `54000` instead of consuming the publisher wait
timeout. This fail-fast registry is an availability optimization; it does not
change index contents or query scores.

## Shared Generation Tiers

BM25 immutable generation caching has three tiers:

1. Optional shared-preload arena, configured at PostgreSQL start.
2. Zero-configuration DSM cache.
3. Backend-local selected path for small indexes and query-sensitive overlay
   materializations.

For very large BM25 connection pools, the optional shared-preload arena can
remove most fresh-backend mapping overhead. For every SAE deployment, the same
configuration is mandatory because model sessions and mutable unified-delta
caches are postmaster-owned rather than duplicated in application backends:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '32GB'
```

For BM25, size the arena for resident hot indexes; without it, DSM sharing still
prevents every backend from privately decoding a large immutable generation.
For SAE, size it for hot mutable unified-delta caches and runtime state. The
relation-owned base remains in PostgreSQL shared buffers and is not copied into
the arena.

See [Shared Generation Cache](shared-generation-cache.md) for the cache-tier
design and failure behavior.

## Active Prewarming

Use `ii42_generation_cache_preload(index regclass)` to warm the best
available cache tier for one index:

```sql
SELECT public.ii42_generation_cache_preload(
    'commons.data_pubmed__introduction__bm25_idx'::regclass
);
```

The function returns a diagnostic string describing the warmed generation. In
a shared-preload deployment it can populate the main shared-memory arena before
application traffic reaches the index. This is an optional warmup hook: if a
share-capable index is first queried before manual warmup, ii42 still uses
shared publication instead of privately loading one copy per backend.
Without shared-preload, BM25 generations can use DSM or backend-local cache.
SAE cannot be created or queried without shared-preload. Its manifest-owned
segments, folds, and COW metadata stay in PostgreSQL's shared buffer cache;
preload scans the required relation pages, records an exact-root marker, and
publishes reconstructible mutable-tail state in the mandatory arena. Freshness is tracked by the same
index pending counters and maintenance scheduler as BM25, not by a separate SQL
ledger or corpus-generation object.

A simple warmup script can preload selected indexes after deploy or restart:

```sql
SELECT public.ii42_generation_cache_preload(indexrelid)
FROM pg_index
WHERE indexrelid::regclass::text IN (
    'commons.data_arxiv__title__bm25_idx',
    'commons.data_pubmed__abstract__bm25_idx',
    'commons.data_pubmed__introduction__bm25_idx'
);
```

For large deployments, run warmup from one administrative session before
opening the full application connection pool. That avoids a cold connection
stampede and lets later backends attach or inherit the resident generation.

## Sizing Guidance

For a service with many PostgreSQL backends:

```text
required RAM ~= PostgreSQL baseline
             + hot shared BM25 generation bytes
             + configured SAE shared-arena bytes
             + runtime workers * measured session-cache RSS per worker
             + connection_count * retained workspace budget
             + OS page cache and safety margin
```

The runtime term must be measured with the production checkout and execution
provider. ONNX Runtime has no portable expanded-session estimator, and every
worker owns an independent bounded session cache. Do not size a multi-worker
SAE deployment from the model file size alone.

With defaults, the retained workspace term is bounded around:

```text
connection_count * 32MB
```

The actual active-query peak can be higher while a query is executing on a
very large index, but the backend releases workspace above the configured
budget after the query finishes.

Practical guidance:

- Keep `workspace_cache_bytes` at the default for general connection pools.
- Lower it to `0` or a small value when connection count is very high and
  first-query scratch allocation cost is acceptable.
- Raise it only for fixed-size pools where repeat-query latency matters more
  than private memory.
- Use `ii42_generation_cache_preload(...)` for hot large indexes after
  deploy, restart, or major index maintenance.
- Use shared-preload optionally for predictable BM25-only warmup. It is
  mandatory for every SAE deployment.

## Diagnostics

Inspect the immutable generation cache:

```sql
SELECT public.ii42_generation_cache_state(
    'commons.data_pubmed__introduction__bm25_idx'::regclass
);
```

Clear volatile generation-cache state when testing cold-load behavior:

```sql
SELECT public.ii42_generation_cache_clear();
```

This does not change durable index contents. It only clears backend-local
state and best-effort volatile generation descriptors.
