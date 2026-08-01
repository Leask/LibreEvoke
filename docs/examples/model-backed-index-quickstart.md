# Unified Model Index Quickstart

An II-42 model index is an ordinary PostgreSQL index with `sae = true`.
Creating the index encodes the source corpus into one merged lexical/model
posting payload plus its COW document authority. It does not retain a second
exact-BM25 payload. There is no registry, generation table, searchable
sidecar, debt table, or corpus-publication step.

## Configure The Model

Set a server default when most indexes use the same checkout:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '64MB'
ii42.sae_model_path = '/opt/ii42/models/p2'
```

`II42_SAE_MODEL_PATH` is the startup environment fallback. A per-index
`model_path` takes precedence. Both `shared_preload_libraries` and the positive
arena are required for `sae=true`; changing either is a restart-level
operation. Treat 64 MB as a development starter only. Size production shared
state from the model/runtime worker footprint, queue capacity, and measured
optional hot-root residency; relation pages remain PostgreSQL-buffer-managed.

## Create And Build

```sql
CREATE EXTENSION ii42;

CREATE TABLE docs (
    id bigint PRIMARY KEY,
    body text NOT NULL
);

INSERT INTO docs VALUES
    (1, 'postgresql inverted index maintenance'),
    (2, 'semantic retrieval with sparse postings');

CREATE INDEX docs_search_idx
ON docs
USING ii42 (body)
WITH (
    sae = true,
    model_path = '/opt/ii42/models/p2'
);
```

`CREATE INDEX` performs corpus encoding as part of the normal index build. The
operation succeeds only after the COW document authority and unified posting
payload are valid and atomically published. SAE is eventual-only; omitting
`consistency` selects `eventual`. Explicit SAE `realtime` and `manual`
definitions are rejected; pure BM25 keeps all three consistency policies.
Use `CREATE INDEX CONCURRENTLY` with the same definition when the populated
source table must remain writable during a long initial build.

## Search

```sql
SELECT docs.id, hit.score
FROM ii42_search(
    'docs_search_idx'::regclass,
    'semantic index maintenance',
    20
) AS hit
JOIN docs ON docs.ctid = hit.ctid
ORDER BY hit.score DESC, docs.id;
```

The call is identical for a BM25-only index. The named index decides the route.

## Inspect And Maintain

```sql
SELECT ii42_index_options('docs_search_idx'::regclass);
SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT ii42_index_maintain('docs_search_idx'::regclass);
```

`INSERT`, indexed-column `UPDATE`, `DELETE`, `VACUUM`, `REINDEX`, crash
recovery, and restart use the same relation-owned lifecycle as a BM25-only
index. An SAE write publishes exact lexical postings and a semantic-pending
identity without foreground model inference. Search may therefore be
lexical-first briefly; the ordinary worker completes semantic postings before
larger compaction and progressively converges the same unified index.
Operators can request deterministic progress with
`ii42_index_maintain(...)`; completion and compaction may be separate bounded,
committed maintenance phases.

## Drop

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

Dropping the relation removes the document authority and unified posting
payload.
The source table is unchanged.

For consistency choices, concurrent builds, model drift, crash recovery, and
physical standby deployment, continue with the
[Unified Semantic Index Operations](model-backed-operations-guide.md).
