# psql_bm25s

`psql_bm25s` is a PostgreSQL extension that ports the core `bm25s`
indexing and retrieval logic into a PostgreSQL-native package.

This first iteration preserves the upstream scoring semantics:

- BM25 methods: `robertson`, `lucene`, `atire`, `bm25l`, `bm25+`
- eager sparse scoring
- CSC-style postings layout
- top-k retrieval on precomputed scores
- optional non-occurrence correction for `bm25l` and `bm25+`

## Project Layout

- `src/psql_bm25s_core.c`
  Pure C implementation of the indexing and retrieval core.
- `src/psql_bm25s_storage.c`
  Stable little-endian binary format for persistence and replication.
- `src/psql_bm25s_pg.c`
  PostgreSQL wrapper functions and extension type bindings.
- `tests/test_main.c`
  Standalone unit tests for the core and storage layers.

## Build

Build the standalone unit tests:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Build the PostgreSQL extension against PostgreSQL 17:

```bash
make PG_CONFIG=/opt/homebrew/opt/postgresql@17/bin/pg_config
```

## SQL Surface

Current SQL entry points:

- `psql_bm25s_build_ids(jsonb, ...)`
- `psql_bm25s_build_tokens(jsonb, ...)`
- `psql_bm25s_topk_ids(psql_bm25s_index, int4[], ...)`
- `psql_bm25s_topk_tokens(psql_bm25s_index, text[], ...)`

The corpus builders currently accept `jsonb` arrays of arrays so variable-
length token lists can be passed without forcing rectangular PostgreSQL
arrays.

## Replication Notes

The index is stored as a PostgreSQL varlena value of type
`psql_bm25s_index`, backed by a stable binary format:

- It is safe for normal heap/TOAST persistence.
- It is copied by PostgreSQL WAL during physical replication.
- It is treated as regular table data for logical replication.

This avoids backend-local or process-local index state that would not
survive replication or restart.

## Next Step

The core and binary storage unit tests are in place. The next iteration
should add PostgreSQL-side integration tests that exercise:

- extension install and SQL wrappers
- round-trip storage in real tables
- search correctness from SQL
- replica behavior under actual PostgreSQL replication
