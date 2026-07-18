# Unified Model Index Quickstart

An II-42 model index is an ordinary PostgreSQL index with `sae = true`.
Creating the index encodes the source corpus and writes both lexical and
semantic payloads into the same physical index relation. There is no registry,
generation table, overlay, debt table, or corpus-publication step.

## Configure The Model

Set a server default when most indexes use the same checkout:

```conf
shared_preload_libraries = 'ii42'
ii42.sae_model_path = '/opt/ii42/models/p2'
```

`II42_SAE_MODEL_PATH` is the startup environment fallback. A per-index
`model_path` takes precedence.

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
    model_path = '/opt/ii42/models/p2',
    consistency = realtime
);
```

`CREATE INDEX` performs corpus encoding as part of the normal index build. The
operation succeeds only after both payloads are valid and atomically
published.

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
recovery, and restart use the same lifecycle as the BM25 payload. Realtime
indexes publish after each committing write transaction. Eventual indexes use
the ordinary pending counters and maintenance worker; operators can request
deterministic convergence with `ii42_index_maintain(...)`.

## Drop

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

Dropping the relation removes both payloads. The source table is unchanged.
