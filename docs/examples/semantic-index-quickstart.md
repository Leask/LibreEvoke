# II-42 Quickstart

II-42 has one access method and two simple index modes:

- BM25-only is the default;
- `sae = true` adds semantic postings to BM25 in the same index.

Both modes use the same table, `ii42_search(...)` API, CRUD lifecycle, and
maintenance system.

## 1. Create A Table

```sql
CREATE EXTENSION ii42;

CREATE TABLE docs (
    id bigint PRIMARY KEY,
    body text NOT NULL
);

INSERT INTO docs VALUES
    (1, 'postgres index maintenance and transaction safety'),
    (2, 'semantic retrieval with sparse postings'),
    (3, 'cooking pasta with tomato sauce');
```

## 2. BM25-Only

No index options are required:

```sql
CREATE INDEX docs_bm25_idx
ON docs USING ii42 (body);

SELECT source.id, source.body, hit.score
FROM ii42_search(
    'docs_bm25_idx'::regclass,
    'database search',
    10
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

## 3. BM25 Plus Semantic Postings

Release packages include the default model checkout. Before starting
PostgreSQL, enable the shared runtime:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_runtime_size = '64MB'
```

Restart PostgreSQL, then create the unified index:

```sql
CREATE INDEX docs_semantic_idx
ON docs USING ii42 (body)
WITH (sae = true);

SELECT source.id, source.body, hit.score
FROM ii42_search(
    'docs_semantic_idx'::regclass,
    'database search',
    10
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

`sae = true` does not create a vector side index. Lexical and semantic
postings share one checked root and scorer. SAE is eventual-only: mutation is
lexical-first and semantic evidence is completed by shared workers.

Check readiness with:

```sql
SELECT ii42_index_status('docs_semantic_idx'::regclass);
```

Require `query_ready = true` before serving traffic.

Remove either index through the same lifecycle API:

```sql
SELECT ii42_index_drop('docs_semantic_idx'::regclass);
```

## Next Steps

- [Index Parameters](../index-parameters.md) explains runtime precision,
  posting precision, alpha profiles, model overrides, preload, memory, and
  other advanced index configuration.
- [Getting Started](../getting-started.md) covers multicolumn and field-aware
  indexes.
- [Semantic Index Operations](semantic-index-operations.md) covers CRUD,
  eventual completion, maintenance, rebuild, replication, and teardown.
- [Query Semantics](../query-semantics.md) covers natural ranked SQL,
  filtering, explicit-hit search, and current query limits.
- [Migration](../upgrading.md) covers the only historical product migration:
  `psql_bm25s` to current II42.
