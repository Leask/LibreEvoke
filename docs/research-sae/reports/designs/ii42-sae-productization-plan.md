# II-42 Unified Posting Productization Plan

Date: 2026-07-17

## Purpose

This document is the canonical product-engineering contract for the II-42
PostgreSQL extension. Research reports decide whether a model is good enough;
this document defines how either index type is created, queried, maintained,
packaged, and removed.

The product route is:

```text
text query -> shared encoder runtime -> one relation-owned sparse index
```

It is not an ANN plus BM25 late-fusion service. Dense models may remain
teachers and evaluation baselines, but the semantic-enabled product path uses
one PostgreSQL inverted index.

## Public Contract

There is one access method and one application API. The `sae` reloption chosen
at index creation is the only route selector.

| Operation | BM25S | BM25S + semantic postings |
| --- | --- | --- |
| Create | `CREATE INDEX ... USING ii42 ...` | `CREATE INDEX ... USING ii42 ... WITH (sae=true)` |
| Search | `ii42_search(...)` | `ii42_search(...)` |
| Status | `ii42_index_status(...)` | `ii42_index_status(...)` |
| Maintain | `ii42_index_maintain*` | `ii42_index_maintain*` |
| Drop | `DROP INDEX` or `ii42_index_drop(...)` | `DROP INDEX` or `ii42_index_drop(...)` |

`sae=false` is the default. For `sae=true`, the deployment default comes from
`ii42.sae_model_path`; `model_path` is an optional per-index override. Model
identity, atom space, output decoding, and scoring profile are read from the
checkout contract. Applications do not choose an internal scorer at query
time.

`ii42_query*` remains an exact-BM25 engine and diagnostic surface. It is not a
second application route. Direct ONNX and evidence-atom functions are
privileged diagnostics and are revoked from `PUBLIC`.

## Physical Architecture

Each physical ii42 relation owns one atomic generation containing:

```text
lexical posting pages
+ optional semantic posting pages
+ document/TID identity map
+ mutable delta and tombstone pages
```

The generation has one validity marker, one generation identity, one publish
boundary, and one rollback boundary. Lexical and semantic payloads are not
published independently.

There are no mutable semantic sidecars, external corpus-generation tables, or
separate semantic lifecycle. `CREATE INDEX` scans the source relation and
builds the complete generation. `CREATE INDEX CONCURRENTLY` uses PostgreSQL's
normal concurrent-build protocol. `REINDEX`, `REINDEX CONCURRENTLY`,
`VACUUM FULL`, `TRUNCATE`, crash recovery, and physical replication all retain
the same relation-owned contract.

The only separate process boundary is the shared encoder runtime. PostgreSQL
backends submit text and receive posting atoms through a bounded shared-memory
queue; caller backends never own model sessions.

## Lifecycle

### Build

Build writes lexical and optional semantic sections together and publishes
only a complete generation. Empty source relations produce valid empty
lexical and semantic sections rather than an invalid or partial index.
UNLOGGED indexes receive a complete INIT-fork generation.

### Write

`INSERT`, `UPDATE`, and `DELETE` follow the same consistency contract for both
index types:

- `realtime` makes the mutation searchable through relation-owned delta and
  tombstone state before the statement becomes visible;
- `eventual` records bounded maintenance debt and converges through the common
  maintenance scheduler;
- `manual` exposes the same debt to explicit maintenance calls.

Semantic encoding is the additional operation for `sae=true`; it does not
create a second publication or ownership system.

### Query

`ii42_search(index, query, k, ...)` reads the stored index contract and
dispatches automatically. BM25-only indexes execute exact lexical retrieval.
Semantic-enabled indexes encode query text through the shared runtime and
score the unified lexical and semantic posting generation. Source rows are
joined by physical TID only to filter heap visibility and return application
columns; no external ANN lookup or post-hoc vector fusion is involved.

### Maintenance

Both index types use:

- `ii42_index_touch_maintenance()`;
- `ii42_index_try_maintain(...)`;
- `ii42_index_maintain_due(...)`;
- the background maintenance worker.

Scheduling, per-index locks, due ordering, delta folding, rebuild fallback,
shared generation cache invalidation, and publication are common code paths.

### Rebuild And Rewrite

`REINDEX` and `REINDEX CONCURRENTLY` replace the entire relation-owned
generation. Heap rewrites retain valid index identity and query behavior.
`TRUNCATE` publishes a valid zero-document generation, after which realtime
writes remain searchable.

### Drop

PostgreSQL owns teardown. Plain `DROP INDEX`, `DROP INDEX CONCURRENTLY`, and the
JSON-returning `ii42_index_drop(...)` helper all remove the same relation and
therefore all lexical, semantic, identity, and delta pages. No sidecar cleanup
is required.

## Runtime And Packaging

- Release builds require ONNX Runtime and force runtime support on.
- `packaging/onnxruntime.version` pins the release ABI.
- `packaging/onnxruntime.sha256` pins the official archive digest for every
  supported release platform before extraction.
- Release zip files bundle the matching CPU shared library and license beside
  the extension, with a relative loader RPATH and explicit clean/dirty source
  provenance in `BUILD-INFO.txt`.
- The PostgreSQL 18 Docker image installs the same pinned runtime and preloads
  `ii42` so semantic query is ready after initialization.
- CPU is the built-in portable validation baseline. The per-index
  `runtime_precision` option is part of the semantic runtime contract and
  defaults to `fp16`; index-time document encoding and query-time text encoding
  must use the same precision. Provider selection is a separate placement
  policy: automatic selection prefers any usable GPU execution provider and
  falls back to CPU only when no accelerator is available. `fp16` prefers
  TensorRT, CoreML, CUDA, then CPU. `fp32` prefers CUDA, TensorRT, CoreML, then
  CPU. TensorRT enables FP16 mode only for `fp16`; CoreML enables low-precision
  accumulation only for `fp16`. CoreML and TensorRT may still partition
  unsupported graph fragments to ORT fallback execution, so active provider
  status is acceleration intent rather than proof that every operator ran on
  GPU. Provider attachment, session creation, runtime execution, and native
  build/parity gates fail closed when the selected precision or model checkout
  cannot be honored.
- Runtime status exposes provider choice, queue pressure, request failures,
  cancellations, orphan responses, and worker recoveries.

## Verified Engineering Surface

The following checks are release engineering evidence, not a claim about final
retrieval quality:

| Surface | Current evidence |
| --- | --- |
| Core C tests | normal, ASAN, and UBSAN builds pass; macOS leak scan reports zero leaks |
| PostgreSQL integration | isolated PG18 regression passes against the release artifact |
| Empty/UNLOGGED | valid zero-document build, query, mutation, and INIT-fork behavior pass |
| CRUD | BM25 and semantic realtime insert/update/delete pass through one API |
| Unified delta | semantic writes publish complete lexical-plus-semantic atom maps in the relation delta |
| Full text | deterministic windows remove silent truncation while one-window inputs retain parity |
| Online DDL | concurrent create, concurrent reindex, and concurrent drop pass |
| Relation rewrite | `VACUUM FULL` and `TRUNCATE` retain valid lifecycle behavior |
| Durability | restart, crash, and ranked primary/standby physical replication smokes pass |
| Shared preload | preload, standby auto-preload, cache, rollout, and 50k maintenance smokes pass |
| Runtime | ABI, CPU provider, privilege, required-preload, restart, and resource-soak smokes pass |
| Real model | P2 checkout build/query/mixed mutation soak passes |
| Medium lifecycle | 50k-document build/query/DML/maintenance/reindex/drop suite passes |
| Packaging | pinned runtime installer, release zip contents, relative RPATH, package identity binding, and extracted-artifact PG regression pass |

Canonical commands:

```bash
python3 scripts/run_product_maturity_suite.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --package-root /path/to/staged/package \
    --model-path /path/to/model-checkout \
    --include-restart-smoke \
    --skip-benchmark \
    --output /tmp/ii42-product-maturity.json

python3 scripts/test_concurrent_ddl_lifecycle_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --model-path /path/to/model-checkout \
    --output /tmp/ii42-concurrent-ddl.json

python3 scripts/benchmark_ii42_product_path.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --docs 75000 \
    --repeats 12 \
    --concurrency 96 \
    --model-path /path/to/model-checkout
```

The benchmark reports connection setup, per-backend first-use warmup,
synchronization-barrier wait, steady engine-query latency, and end-to-end
latency separately. This prevents client connection creation, model warmup, or
heap-column fetch SQL from being mislabeled as inverted-index execution cost.

## Current Decision

The engineering architecture is converged. The product path has one access
method, one create contract, one query entrypoint, one relation-owned
generation, and one lifecycle. No model- or SAE-prefixed application API is
installed.

The remaining release decisions are evidence gates rather than alternate
architectures:

1. deploy the P2.2 ABI-v2 package and model checkout on the target Linux host,
   then verify rollback;
2. run the held-out full-corpus quality and native-cost matrix;
3. finish latency, throughput, memory, and index-build SLOs on target Linux
   hardware;
4. validate the Docker image in CI and publish immutable artifacts;
5. package optional accelerator provider dependencies only after their target
   deployment contract is fixed.

Do not reopen sidecar generation, external corpus publishing, split model
lifecycle APIs, ANN+BM25 late fusion, or caller-backend model ownership as
product alternatives. New work must preserve the unified relation contract.
