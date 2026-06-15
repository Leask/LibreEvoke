# II-42 SAE Productization Plan

Date: 2026-06-13

## Purpose

This file tracks the productization state for the II-42 BM25+SAE route.
Training reports decide which model is good enough. This document only tracks
the PostgreSQL extension, SQL API, model registry, runtime service, index
maintenance lifecycle, tests, operations, and remaining release work.

The product goal remains:

```text
string query -> shared text-to-atoms runtime -> unified BM25+SAE sparse index
```

The product value is not a late-fusion layer over dense vectors. Dense models
remain useful as teachers and evaluation baselines, but the user-facing query
path should eventually run without query-time dense retrieval.

## Current Decision

Productization may continue as a model-swappable engineering layer. A public
dense-removal claim is not approved until the selected BM25+SAE checkpoint
passes the official full-corpus quality and cost gates.

Current default interpretation:

- model quality is still owned by the M130/M150/M160/M190+ training line;
- the model-backed mutable lifecycle is the current API-facing engineering
  layer;
- model checkout metadata, generation storage, mutable overlay/debt handling,
  shared runtime-service encoding, and product text search wrappers exist;
- SAE maintenance now shares the ordinary ii42 sparse-posting lifecycle with
  BM25;
- the only SAE-specific lifecycle boundary is the shared-holder encoder queue,
  because product backends must not own model sessions.

## Current Engineering Snapshot

The current model-independent path is:

```text
model checkout + ii42 index reloptions
    -> precomputed or runtime-built document atom generation
    -> relation-owned overlay/debt tables for mutable updates
    -> normal ii42 maintenance worker/touch/due lifecycle
    -> shared-holder encoder queue for model work
    -> base + delta + tombstone sparse-posting query
```

Implemented and verified:

- model registry and manifest validation;
- product-facing index reloptions with model-backed reloptions;
- model/generation compatibility checks;
- generation publish/delete from bytea, server-local file, and precomputed atom
  tables;
- atom-table validation diagnostics before build/publish;
- non-throwing model index/runtime status helpers;
- ONNX Runtime C API loader/version discovery;
- CPU ONNX Runtime build wiring when the development package is available;
- shared runtime-service status, bounded FIFO queue diagnostics, and
  cancellation/restart recovery counters;
- tiny ONNX fixture execution through the shared runtime worker when ii42 is
  loaded with `shared_preload_libraries`;
- direct-debug ONNX session diagnostics for non-product testing only;
- `ii42_model_encode_text(...)` as the shared text-to-atoms boundary;
- `ii42_model_search(...)` as the string-first product search wrapper;
- mutable overlay, tombstones, semantic debt ledger, maintenance plan,
  maintenance lock integration, and shared generation delta materialization;
- foreground DML semantic debt recording for model-backed eventual indexes;
- VACUUM-assisted delete debt recording;
- shared-preload/manual-preload integration for eligible reusable deltas;
- mutable lifecycle medium lifecycle/performance smoke covering build, query, insert/update
  semantic debt, delete semantic debt, maintenance, reindex, and drop-index.

Current product invariants:

- BM25 tokens and SAE atoms are both sparse postings under one index lifecycle;
- the ii42 maintenance worker owns scheduling, locking, due ordering, fold
  pressure, and rebuild fallback for both lexical and semantic debt;
- the shared runtime holder owns model sessions and text-to-atoms execution;
- product query and maintenance backends use SQL/runtime-service boundaries and
  never retain model sessions locally.

Historical research documents may still describe earlier experiments. This
product plan is the canonical shape for the product path.

## Lifecycle Contract

BM25 and SAE share one index lifecycle.

### Build

Build creates the base sparse generation. BM25 token postings and SAE atom
postings are both weighted sparse postings under separate namespaces. Document
atoms may come from a precomputed table or from a runtime generation job. A
promoted model artifact will decide the final tokenizer/output decoding.

### Insert And Update

Eventual model-backed indexes record SQL semantic debt during foreground DML.
Foreground backends do not synchronously hold or execute the model. Maintenance
later encodes pending text through the shared runtime service and writes
ordinary delta postings into the same sparse lifecycle.

Realtime model-backed writes still fail fast until synchronous semantic posting
ownership is complete. They must not silently create BM25-fresh/SAE-stale state.

### Delete

Deletes are represented as tombstones until compaction/rebuild folds them into a
clean base generation. VACUUM exact-delete accounting can record semantic delete
debt. Query paths suppress deleted/replaced document identities through the same
base + delta + tombstone merge used by normal sparse maintenance.

### Query

`ii42_model_search(...)` is the product-facing string query wrapper. Text
encoding is routed through the shared runtime service. Query execution then uses
the same mutable sparse path:

```text
base generation + semantic delta generation + overlay delta rows + tombstones
```

Backends may inspect runtime/cache state, but product query model sessions live
only in the shared runtime holder.

### Maintenance

SAE debt is visible to the existing ii42 maintenance surfaces:

- `ii42_index_touch_maintenance()`;
- `ii42_index_try_maintain(...)`;
- `ii42_index_maintain_due(...)`;
- the background maintenance worker.

SAE-specific work is limited to selecting pending semantic debt and asking the
shared holder to encode text. Scheduling, per-index locking, due ordering,
delta publication, fold pressure, and rebuild fallback remain part of the
single sparse-posting lifecycle.

### Rebuild And Reindex

`REINDEX` and full rebuilds replace the base sparse generation and invalidate or
clear related semantic materialization through the same generation replacement
rules. The SQL debt ledger remains the authoritative semantic freshness state
until maintenance converges it into shared sparse-posting generations.

### Drop

`DROP INDEX` removes the index-owned lifecycle state. Relation-owned overlay or
debt helper tables are ordinary SQL objects and should be dropped by the
operator or setup/teardown helpers according to deployment policy.

## Productization Tracks

| Track | Status | Next Decision |
| --- | --- | --- |
| Model quality gate | Open | Promote a checkpoint only after official full-corpus BM25+SAE beats BM25+dense with acceptable cost |
| Model checkout contract | Usable contract | Fill final tokenizer/output/scoring manifest fields once the model is nominated |
| Built-in encoder runtime | Usable fixture | Replace tiny fixture semantics with promoted-model semantics |
| Shared runtime service | Usable resilient FIFO queue | Size worker and batching policy after real model latency and concurrency are known |
| Generation build | Usable resumable control path | Add real model batching/runtime amortization and stress the generation build job path on large corpora |
| Mutable lifecycle | mutable lifecycle aligned | Keep BM25 and SAE on the single sparse-posting lifecycle |
| Product query wrapper | Usable path | Keep `ii42_model_search(...)` stable while model artifacts evolve |
| Maintenance policy | mutable lifecycle aligned | Stress-test crash/restart/VACUUM/concurrency on larger corpora |
| Benchmark gate | Partial | Run official full-corpus quality/cost matrix after model nomination |
| Packaging | Open | Package CPU runtime by default and optional accelerator runtimes separately |

## Current Test Evidence

Core smoke coverage:

- `scripts/test_model_registry_smoke.py`
- `scripts/test_runtime_service_temp_pg.py`
- `scripts/test_runtime_service_required_smoke.py`
- `scripts/test_runtime_service_privilege_smoke.py`
- `scripts/test_model_lifecycle_medium_perf.py`
- `scripts/benchmark_ii42_product_path.py`
- `scripts/test_product_convergence_inventory.py`

Optional support/runtime ABI coverage:

- `scripts/test_onnxruntime_smoke.py`

The mutable lifecycle medium smoke verifies:

- contract/status expose one shared sparse-posting lifecycle;
- product query encoding uses the shared runtime service;
- direct-debug ONNX cache remains empty for product query;
- generation publish and search work on a 50k synthetic corpus;
- insert/update/delete semantic debt records and converges through maintenance;
- `REINDEX INDEX` works;
- `DROP INDEX` works.

This is lifecycle and performance evidence only. It is not a retrieval-quality
claim for the final model.

The product path benchmark runs BM25 indexes plus a tiny runtime-backed
BM25+SAE index in a shared-preload temporary cluster, routes text query through
`ii42_model_search(...)`, records query latency and explain output, and checks
concurrent product query behavior.

The optional ONNX smoke is deliberately not the shared-worker proof. It checks
manifest/runtime ABI decoding and the superuser direct-debug ONNX helper, then
asserts that product text query is unavailable without shared preload. The
shared-worker proof belongs to `test_runtime_service_temp_pg.py`, and ordinary
role/product entrypoint proof belongs to `test_runtime_service_privilege_smoke.py`.

## Remaining Engineering Work

1. Final model artifact contract:
   - tokenizer and normalizer semantics;
   - output decoder;
   - atom namespace and scoring manifest;
   - compatibility checks for model/index/generation.
2. Runtime service hardening after model nomination:
   - queue depth;
   - worker pool sizing;
   - timeout policy;
   - CPU/CUDA/CoreML provider fallback;
   - memory accounting and failure counters.
3. Production generation build:
   - model-runtime batching;
   - large-corpus stress coverage for the generation build resumable job path;
   - safe publish/rollback around previous generations under failure;
   - retention policy validation for staging atom tables and build artifacts.
4. Lifecycle stress testing:
   - crash/restart during debt processing;
   - concurrent writes and VACUUM;
   - shared-preload restart and warmup;
   - larger real corpora, not just synthetic fixtures.
5. Product benchmark gate:
   - BM25, BM25+dense, BM25+SAE full-corpus quality matrix;
   - latency/postings/candidate/memory matrix;
   - hard-dataset collapse report;
   - reproducible model/index/build artifact.

## Open Questions

- What is the first production latency target for `text query -> top-k`?
- Which model checkpoint should be packaged as the first engineering artifact?
- How much document-side generation should run inside PostgreSQL workers versus
  controlled external build tools?
- Should relation-owned overlay/debt helper tables be automatically dropped by a
  setup-owned teardown helper, or remain operator-owned SQL tables?
