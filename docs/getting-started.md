# Getting Started

## Build

If `pg_config` is on `PATH`:

```bash
make
make install
make installcheck
```

If not:

```bash
make PG_CONFIG=/path/to/pg_config
make install PG_CONFIG=/path/to/pg_config
make installcheck PG_CONFIG=/path/to/pg_config
```

You need PostgreSQL server development headers for the target major
version.

## Basic Example

```sql
CREATE EXTENSION psql_bm25s;

CREATE TABLE docs (
    id bigint primary key,
    tokens text[] not null
);

INSERT INTO docs (id, tokens) VALUES
    (1, ARRAY['black', 'cat']),
    (2, ARRAY['small', 'bird']),
    (3, ARRAY['cat', 'bird']);

CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (tokens)
    WITH (
        method = 'lucene',
        idf_method = 'lucene'
    );

SELECT d.id, h.score
FROM psql_bm25s_search_tokens_result(
    'docs_bm25_idx'::regclass,
    ARRAY['cat', 'bird'],
    10,
    NULL
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

## Canonical Retrieval APIs

Use these as the default exact BM25 entry points:

- `psql_bm25s_search_ids_result(...)`
- `psql_bm25s_search_tokens_result(...)`

These are the clearest semantic surface and the main benchmark path.

## Manual Refresh Mode

If you prefer explicit maintenance:

```sql
CREATE INDEX docs_bm25_idx
    ON docs USING psql_bm25s (tokens)
    WITH (
        method = 'lucene',
        idf_method = 'lucene',
        auto_maintain = false
    );

SELECT psql_bm25s_refresh_index('docs_bm25_idx'::regclass);
```

## Where To Go Next

- [API Reference](api-reference.md)
- [Query Semantics](query-semantics.md)
- [Mutable Index Maintenance](mutable-index-maintenance.md)
