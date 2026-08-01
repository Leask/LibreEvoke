# Model Runtime Contract

The shared runtime converts text into sparse atoms for `sae = true` indexes.
Caller backends do not own ONNX sessions or load arbitrary model files.
SAE mutation is eventual-only: foreground writes remain lexical-first and
background workers perform bounded semantic completion.

## Ownership

- `shared_preload_libraries = 'ii42'` enables the shared runtime worker pool;
- a positive `ii42.shared_generation_cache_size` enables the mandatory shared
  runtime and derived-residency arena;
- encode requests use one eight-slot queue/response admission pool with
  per-worker model affinity and bounded work stealing;
- at most two document batches may wait in that queue, so concurrent builds or
  background semantic completion apply backpressure to their producers instead
  of filling all queue slots ahead of online queries;
- one build keeps at most two document batches in flight and consumes their
  responses in source-row order;
- no more than `worker_count - 1` workers execute document batches while the
  full pool has at least two healthy workers, preserving a real
  query-execution lane;
- a crashed runtime worker fails only its owned request. Other workers continue
  serving, and PostgreSQL restarts the failed slot after five seconds;
- caller cancellation requests cooperative ONNX Runtime termination; the
  restart-only liveness guard does the same for an overlong `Run`, and a
  provider that ignores termination is isolated by recycling only its worker;
- cancellation and worker restart resolve every in-flight request;
- unavailable runtime fails the advanced route instead of falling back;
- the full source corpus is encoded only during initial build or explicit
  `REINDEX`; eventual maintenance encodes only bounded changed documents.

Runtime workers are the only product processes that own ONNX sessions. Each
worker has an independent bounded session cache; application backends submit
bounded requests and never load a model. The arena also owns request queues,
exact-root markers, and optional derived residency. Durable postings and linked
L0 stay in the PostgreSQL index relation rather than being copied into every
backend or duplicated as a complete arena image.

Session identity includes the canonical checkout-manifest signature, not only
the checkout path. An atomic replacement at the same path therefore loads a
new session and cannot encode a newly signed generation with an old ONNX
model. Artifact-validation identities use a separate bounded 16-entry LRU per
worker, so alternating supported checkouts do not repeatedly hash every model
file; every hit still restats all bound artifacts before inference. Each worker
revalidates the checkout after inference before returning output. A session is
also owned by both PostgreSQL PID and `ProcNumber`, so operating-system PID
reuse cannot expose a session belonging to a departed worker.

Each worker executes one inference request at a time, while workers execute in
parallel. Query requests are always single-text and enter immediately;
build/rebuild uses batches of at most 32. The default pool has two workers.
Three workers are required for one build to execute both of its in-flight
document batches concurrently while retaining the query execution lane.
Document requests may occupy at most seven of the eight response slots, so
that execution lane also retains admission under build saturation.
The supported one-worker mode serializes document and query inference because
no physical worker lane can be reserved; response admission remains bounded.
`ii42.runtime_worker_count` is a postmaster capacity setting, not a query
deadline or queue-priority workaround.

With more than one worker and
`ii42.onnxruntime_intra_op_threads = 0`, ii42 reserves half of the online CPUs
for PostgreSQL and divides the other half across inference workers. An explicit
positive value overrides that automatic per-worker limit. This prevents nested
ONNX thread pools from erasing the throughput gained by request-level
parallelism.

Capacity-test worker count on the target model and hardware before opening a
large write or query pool. Every worker can retain its own model session, so
resident model memory grows with the configured pool size.
`ii42.onnxruntime_session_cache_size` is likewise a postmaster setting because
the cache belongs to these long-lived workers rather than caller backends.

Minimal server configuration:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '64MB'
ii42.sae_model_path = '/opt/ii42/models/p2'
ii42.control_database = 'ii42_control'
ii42.runtime_worker_count = 2
ii42.runtime_liveness_timeout = '5min'
```

Size the arena above 64 MB from measured worker/session memory, queue capacity,
and optional residency needs.
Create `ii42_control` as a stable, connectable, non-template database before
starting PostgreSQL. Runtime workers use it for catalog-safe manifest
validation, and the supervisor uses it to enumerate application databases.
The application databases themselves are not pinned by the shared workers.

## Generation Handoff

Query encoding returns the runtime-contract signature used for inference.
`ii42_search(...)` passes it to the native scorer, which opens only a semantic
root with the same signature under the relation lock. If the checkout or root
changes in between, the query fails
closed and must restart from encoding; old query atoms are never scored against
new document postings.

The shared arena accounts logical bytes separately from aligned physical
allocation capacity. Exact-root markers and optional projections therefore use
real bounded allocations, but they remain reconstructible and never replace
relation authority.

## Product SQL

```sql
CREATE INDEX docs_search_idx
ON docs USING ii42 (body)
WITH (sae = true, model_path = '/opt/ii42/models/p2');

SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT * FROM ii42_search('docs_search_idx'::regclass, 'query', 20);
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

Runtime diagnostics may inspect the shared worker pool globally, but applications
use only the index-bound status and search APIs.

## Failure Rules

Missing artifacts, checksum mismatch, unsupported ABI, invalid tensor output,
empty atom output, unavailable worker, canceled inference, or liveness expiry
produce a clear error or status blocker. An existing shared-memory segment
whose ABI does not match the loaded binary fails closed and requires a clean
postmaster restart; it is never reinitialized in place. None of these failures
creates a second query route.
