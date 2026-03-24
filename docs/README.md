# Documentation

This `docs/` tree is the detailed documentation workspace for
`psql_bm25s`.

The main repository README stays intentionally short. This directory
holds the longer-form project documentation: design, API behavior,
maintenance, testing, performance, and comparative research.

## What psql_bm25s Is

`psql_bm25s` is a PostgreSQL extension inspired by `bm25s` and
implemented as a PostgreSQL-native access method.

The core design goals are:

- preserve upstream BM25 semantics
- keep exact retrieval fast
- keep the hot query path in native C
- make the index durable and replicable as a PostgreSQL index relation
- make the index maintainable under database-style row churn

## Highlights

- exact BM25 retrieval stays on the native C path
- the index is stored as a real PostgreSQL index relation, with WAL and
  physical replication support
- automatic `INSERT` / `UPDATE` / `DELETE` maintenance is available
  without giving up exact canonical reads
- SQL-facing convenience features exist, but the canonical BM25
  contract stays explicit and benchmarkable

## Performance At a Glance

Current high-level read:

- public upstream BEIR baselines are cleared on both exact PostgreSQL
  query paths
- same-machine local comparison remains competitive, especially on the
  `ids` path
- deferred mutable maintenance keeps write cost low while preserving
  exact reads

For detailed benchmark results and raw reports, see
[Performance and Benchmarks](performance/README.md).

## Start Here

- [Getting Started](getting-started.md)
- [Architecture and Design](architecture-and-design.md)
- [API Reference](api-reference.md)
- [Query Semantics](query-semantics.md)
- [Mutable Index Maintenance](mutable-index-maintenance.md)
- [Performance and Benchmarks](performance/README.md)
- [Testing and Validation](testing-and-validation.md)

## Competitive Analysis

For design comparisons with nearby PostgreSQL BM25 projects, see
[Competitive Analysis](analysis/README.md).
