# Model Runtime Contract

The shared runtime converts text into sparse atoms for `sae = true` indexes.
Caller backends do not own ONNX sessions or load arbitrary model files.

## Ownership

- `shared_preload_libraries = 'ii42'` enables the shared runtime worker;
- encode requests use a bounded FIFO queue;
- a crashed runtime worker is marked unavailable instead of accepting work
  behind a stale PID; PostgreSQL restarts it after five seconds;
- cancellation and worker restart resolve every in-flight request;
- unavailable runtime fails the advanced route instead of falling back;
- the source corpus is encoded only as part of index build or rebuild.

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
