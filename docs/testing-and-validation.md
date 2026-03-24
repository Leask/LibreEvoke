# Testing and Validation

## Core Test Layers

### Unit tests

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

### PostgreSQL integration tests

```bash
make installcheck
```

## What Integration Tests Cover

- extension installation
- `CREATE INDEX USING psql_bm25s`
- `text[]` and `int4[]` indexing
- canonical BM25 search APIs
- raw-query retrieval
- `@@` predicate behavior
- `<=>` ordered scans
- `psql_bm25s_index` round-trip behavior
- automatic maintenance
- manual stale mode
- maintenance-state introspection
- maintenance-policy introspection
- maintenance-policy recommendation

## Mutable-Maintenance Smoke Tests

Dedicated scripts in the main repository cover:

- restart
- crash recovery
- local physical replication
- concurrent maintenance stability smoke
- broader concurrent stress
- broader family soak

The concrete smoke scripts live in `scripts/` in the main repository.
They cover restart, crash recovery, local physical replication,
concurrent maintenance stability, broader concurrent stress, and family
soak behavior.

## Benchmark Validation

Benchmark tooling is also part of validation because maintenance policy
is benchmark-backed.

Important benchmark harnesses also live in `scripts/` in the main
repository. They cover automatic maintenance, churn benchmarks, policy
sweeps, policy matrices, long-run profiles, and production-shaped trace
profiles.

## Practical Rule

For code changes:

- run unit and integration tests

For maintenance-path changes:

- run unit and integration tests
- run the dedicated smoke scripts
- rerun the relevant benchmark slice
