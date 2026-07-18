# Testing And Validation

Validation is layered so a green model or scorer test cannot hide an invalid
PostgreSQL lifecycle.

## Build

```bash
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config -j4
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config install
```

The build must complete without compiler warnings introduced by the change.

## Static Product Contract

```bash
python3 scripts/test_product_convergence_inventory.py
```

This gate requires:

- one public `ii42_search(...)` route;
- one `ii42_index_status(...)`, maintenance, and `ii42_index_drop(...)`
  lifecycle;
- no active sidecar reloptions or scheduler bridge;
- no product documentation that instructs applications to publish a corpus;
- retired split API families absent from a fresh catalog.

## Unified Lifecycle Smoke

```bash
python3 scripts/test_p2_mutable_lifecycle_smoke.py \
    --mixed-soak-cycles 10 \
    --soak-queries 100 \
    --output /tmp/ii42-unified-lifecycle.json
```

The smoke starts a fresh PostgreSQL 18 instance with `ii42` preloaded and uses
a real P2 model checkout. It validates:

1. `CREATE INDEX ... WITH (sae = true)` publishes lexical and semantic
   sections under one atomic generation manifest;
2. no generation, registry, overlay, debt, or identity relation is created;
3. an ordinary product role queries through `ii42_search(...)`, while the
   retired split functions are absent from the catalog;
4. realtime `INSERT` and indexed-column `UPDATE` advance the shared generation
   and are searchable;
5. committed `DELETE` is hidden immediately;
6. `VACUUM` removes dead semantic records;
7. `REINDEX` preserves the rounded ranking digest;
8. a failed semantic rebuild preserves the complete previous generation;
9. eventual writes converge both sections through `ii42_index_maintain(...)`;
10. BM25-only indexes use the same manifest with no semantic section;
11. a cold PostgreSQL restart preserves readiness and ranking for both modes;
12. `ii42_index_drop(...)` removes only the index and its payloads.

Any failed gate is a product failure, not a known-warning baseline.

## Core Regression

Run the repository's PostgreSQL regression suite against a temporary instance
when a long-lived local server may have an older preloaded library:

```bash
make PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config installcheck
```

If the default target reuses stale preload state, initialize a temporary PG18
cluster, set `shared_preload_libraries = 'ii42'`, and run `pg_regress` there.

## Python And Shell Checks

```bash
python3 -m py_compile \
    scripts/test_product_convergence_inventory.py \
    scripts/test_p2_mutable_lifecycle_smoke.py \
    scripts/run_product_maturity_suite.py

git diff --check
```

Run `bash -n` for every modified runner.

## Product Maturity Suite

```bash
python3 scripts/run_product_maturity_suite.py \
    --skip-benchmark \
    --output /tmp/ii42-product-maturity.json
```

The default suite uses the unified lifecycle smoke and runtime-service checks.
Historical generation-publication and sidecar tests are research archaeology,
not product acceptance.

## Performance

Performance validation must separate:

- BM25-only query throughput;
- `sae = true` query encoding and native posting traversal;
- `CREATE INDEX` and rebuild encoding cost;
- realtime commit latency;
- eventual convergence latency;
- resident and cold-start memory.

Use the same schema and `ii42_search(...)` call shape for both index types.
Avoid benchmark-only publication paths that applications cannot use.
