# Model Runtime Contract

The shared runtime converts text into sparse atoms for `sae = true` indexes.
Caller backends do not own ONNX sessions or load arbitrary model files.

## Ownership

- `shared_preload_libraries = 'ii42'` enables the shared runtime worker;
- a positive `ii42.shared_generation_cache_size` enables the mandatory shared
  mutable-posting arena;
- encode requests use a bounded FIFO queue;
- at most two document batches may wait in that queue, so concurrent builds or
  write-heavy ingestion apply backpressure to writers instead of filling all
  queue slots ahead of online queries;
- a crashed runtime worker is marked unavailable instead of accepting work
  behind a stale PID; PostgreSQL restarts it after five seconds;
- cancellation and worker restart resolve every in-flight request;
- unavailable runtime fails the advanced route instead of falling back;
- the source corpus is encoded only as part of index build or rebuild.

The runtime worker is the only product process that owns ONNX sessions.
Application backends submit bounded requests and never load a model. Mutable
unified-delta caches are likewise shared-arena objects. The durable base stays
in the PostgreSQL index relation rather than being copied into every backend or
duplicated in the arena.

The worker executes one inference request at a time. Query requests are always
single-text and enter immediately; build/rebuild uses batches of at most 32.
Capacity-test the shared worker on the target model and hardware before opening
a large write or query pool. The document queue limit bounds interference, but
does not turn one model session into unlimited inference throughput.

Minimal server configuration:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '64MB'
ii42.sae_model_path = '/opt/ii42/models/p2'
```

Size the arena above 64 MB for large or write-heavy deployments.

## Product SQL

```sql
CREATE INDEX docs_search_idx
ON docs USING ii42 (body)
WITH (sae = true, model_path = '/opt/ii42/models/p2');

SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT * FROM ii42_search('docs_search_idx'::regclass, 'query', 20);
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

Runtime diagnostics may inspect the shared worker globally, but applications
use only the index-bound status and search APIs.

## Failure Rules

Missing artifacts, checksum mismatch, unsupported ABI, invalid tensor output,
empty atom output, or unavailable worker produce a clear error or status
blocker. None creates a second query route.
