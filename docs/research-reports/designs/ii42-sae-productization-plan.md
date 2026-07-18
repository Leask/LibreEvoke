# II-42 SAE Productization Plan

Date: 2026-06-15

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
- ONNX Runtime provider contract for `cpu`, `cuda`, `coreml`, and explicit
  `auto` selection, with active-provider diagnostics in direct and shared
  runtime paths;
- shared runtime-service status, bounded FIFO queue diagnostics, and
  cancellation/restart recovery counters;
- tiny ONNX fixture execution through the shared runtime worker when ii42 is
  loaded with `shared_preload_libraries`;
- direct-debug ONNX session diagnostics for non-product testing only;
- `ii42_model_encode_text(...)` as the shared text-to-atoms boundary;
- `ii42_search(...)` as the unified string-first product search wrapper;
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

## Engineering Maturity Status

The engineering track is in release-hardening, not architecture discovery.
Model quality remains outside this document. The remaining work is to prove the
same model-swappable path under larger scale, failure, packaging, and operation
conditions.

| Area | Current State | Productization Gap |
| --- | --- | --- |
| Product SQL entrypoint | `ii42_search(...)` dispatches ordinary and model-backed indexes | Keep stable while final model artifacts change |
| Shared runtime service | Resilient bounded FIFO queue with cancel/orphan/restart counters | Size queue, worker pool, and memory under real model latency |
| Backend model ownership | Caller backends do not own model sessions | Keep this invariant in every new runtime/provider path |
| Mutable lifecycle | BM25 and SAE share one sparse-posting lifecycle | Stress concurrent DML, VACUUM, restart, fold, rebuild, and shared-preload warmup |
| Generation build | Resumable control path exists | Add large-corpus stress, batching/amortization, publish/rollback, and artifact retention checks |
| Runtime implementation | Tiny ONNX fixture validates ABI, provider selection, and worker path | Replace fixture semantics with promoted model checkout semantics |
| Packaging | Build supports optional ONNX Runtime and provider diagnostics | Define default CPU package and optional CUDA/CoreML provider packages |
| Quality gate | Not an engineering prerequisite | Must pass before dense-removal product claims |

The release-hardening rule is simple: if a gap can be validated with fixtures,
synthetic corpora, or a replaceable model checkout, it belongs to engineering
and should be completed before model nomination.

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

`ii42_search(...)` is the product-facing string query wrapper. The stored
`sae=false/true` contract selects exact BM25 or the model route; model text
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

`ii42_index_drop(...)` is the product teardown for both index types. For an SAE
index it drops the relation and
atomically removes rows owned by the old index OID from shared overlay, debt,
and identity tables plus the derived semantic-delta generation. The immutable
base generation and shared sidecar containers remain available for rollback or
other indexes. Plain `DROP INDEX` removes relation pages but cannot provide this
complete cleanup contract.

## Productization Tracks

| Track | Status | Next Decision |
| --- | --- | --- |
| Model quality gate | Open | Promote a checkpoint only after official full-corpus BM25+SAE beats BM25+dense with acceptable cost |
| Model checkout contract | Usable contract | Fill final tokenizer/output/scoring manifest fields once the model is nominated |
| Built-in encoder runtime | Usable fixture | Replace tiny fixture semantics with promoted-model semantics |
| Shared runtime service | Usable resilient FIFO queue | Size worker and batching policy after real model latency and concurrency are known |
| Generation build | Usable resumable control path | Add real model batching/runtime amortization and stress the generation build job path on large corpora |
| Mutable lifecycle | mutable lifecycle aligned | Keep BM25 and SAE on the single sparse-posting lifecycle |
| Product query wrapper | Usable path | Keep `ii42_search(...)` stable while model artifacts evolve |
| Maintenance policy | mutable lifecycle aligned | Stress-test crash/restart/VACUUM/concurrency on larger corpora |
| Benchmark gate | Partial | Run official full-corpus quality/cost matrix after model nomination |
| Packaging | Open | Package CPU runtime by default and optional accelerator runtimes separately |

## Current Test Evidence

Core smoke coverage:

- `scripts/run_product_maturity_suite.py`
- `scripts/test_p2_mutable_lifecycle_smoke.py`
- `scripts/test_runtime_service_temp_pg.py`
- `scripts/test_runtime_service_required_smoke.py`
- `scripts/test_runtime_service_privilege_smoke.py`
- `scripts/test_runtime_service_restart_smoke.py`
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
- lifecycle-aware `ii42_index_drop(...)` cleans owned sidecar rows when SAE is
  enabled and performs ordinary teardown otherwise.

This is lifecycle and performance evidence only. It is not a retrieval-quality
claim for the final model.

The product path benchmark runs BM25 indexes plus a tiny runtime-backed
BM25+SAE index in a shared-preload temporary cluster, routes text query through
`ii42_search(...)`, records query latency and explain output, and checks
concurrent product query behavior.

The optional ONNX smoke is deliberately not the shared-worker proof. It checks
manifest/runtime ABI decoding and the superuser direct-debug ONNX helper, then
asserts that product text query is unavailable without shared preload. The
shared-worker proof belongs to `test_runtime_service_temp_pg.py`, and ordinary
role/product entrypoint proof belongs to `test_runtime_service_privilege_smoke.py`.

## Product Maturity Stress Matrix

These checks are the current engineering release surface. They intentionally do
not assert final retrieval quality.

| Surface | Command | Release Meaning |
| --- | --- | --- |
| Product maturity suite | `python3 scripts/run_product_maturity_suite.py --pg-bin /opt/homebrew/opt/postgresql@18/bin --output /Volumes/Betty/Tmp/ii42_product_maturity_suite.json` | One command checks the model-independent engineering release surface |
| Static convergence inventory | `python3 scripts/test_product_convergence_inventory.py` | Active product docs, SQL, C, and smokes still use the converged shape |
| Runtime service without preload | `python3 scripts/test_runtime_service_required_smoke.py --pg-bin /opt/homebrew/opt/postgresql@18/bin` | Product text query fails cleanly instead of loading a model in caller backend |
| Runtime service with preload | `python3 scripts/test_runtime_service_temp_pg.py --pg-bin /opt/homebrew/opt/postgresql@18/bin` | Shared worker, FIFO queue, product query, semantic maintenance, and privilege boundaries work |
| Runtime privilege boundary | `python3 scripts/test_runtime_service_privilege_smoke.py --pg-bin /opt/homebrew/opt/postgresql@18/bin` | Ordinary roles can use granted product search but cannot submit arbitrary model paths |
| Runtime worker restart | `python3 scripts/test_runtime_service_restart_smoke.py --pg-bin /opt/homebrew/opt/postgresql@18/bin --restart-wait-seconds 80` | Shared runtime worker can be restarted by PostgreSQL and product search still uses shared ownership |
| Generation build job | `python3 scripts/test_model_generation_build_job_smoke.py --pg-bin /opt/homebrew/opt/postgresql@18/bin --docs 1024 --chunk-rows 257` | Chunk resume, publish, product query, and explicit staging cleanup are coherent |
| Generation build restart | `python3 scripts/test_model_generation_build_job_restart_smoke.py --pg-bin /opt/homebrew/opt/postgresql@18/bin --docs 2048 --chunk-rows 257` | Partial progress and staging data survive PostgreSQL restart and resume to publish |
| Mutable lifecycle medium smoke | `python3 scripts/test_model_lifecycle_medium_perf.py --docs 50000` | Build/query/DML/debt/maintenance/reindex/drop lifecycle is coherent |
| Product path benchmark | `python3 scripts/benchmark_ii42_product_path.py --pg-bin /opt/homebrew/opt/postgresql@18/bin --bm25-docs 250000 --sae-docs 10000 --repeats 12 --concurrency 8` | Engineering latency, EXPLAIN, and concurrent product query behavior are measurable |

Minimum maturity target before release candidate:

- all runtime-service smokes pass on a runtime-enabled build;
- generation build job smoke passes with chunk resume and explicit cleanup;
- medium lifecycle smoke passes at `50k` synthetic documents;
- product path benchmark passes at baseline settings and at one high-concurrency
  stress point;
- no product convergence inventory regression;
- no caller-backend model session ownership in product query paths;
- all final artifact-contract failures are explicit SQL errors or readiness
  JSON, not backend crashes.

Latest local maturity run, 2026-06-15:

| Check | Result |
| --- | --- |
| Static convergence inventory | Pass |
| Product scripts `py_compile` | Pass |
| Runtime service required smoke | Pass |
| Runtime service privilege smoke | Pass |
| Runtime service temp PostgreSQL smoke | Pass |
| Runtime service restart smoke | Pass, worker PID changed and product search recovered |
| Generation build job smoke | Pass at `1024` source docs with `257`-row chunks |
| Generation build restart smoke | Pass at `2048` source docs with `257`-row chunks |
| Generation build medium stress | Pass at `20k` source docs with `1000`-row chunks |
| Mutable lifecycle medium smoke | Pass at `50k` synthetic documents |
| Product benchmark stress | Pass at `75k` BM25 docs, `12k` SAE docs, `96` concurrent product queries |
| Product maturity suite | Pass, default nine steps with benchmark, `29.9 s` |
| Product maturity restart suite | Pass, eight steps with restart smoke and no benchmark, `75.7 s` |

Stress output:

- maturity suite JSON:
  `/Volumes/Betty/Tmp/ii42_product_maturity_suite_20260615_v2.json`;
- suite benchmark JSON:
  `/Volumes/Betty/Tmp/ii42_product_maturity_suite_20260615_v2.benchmark.json`;
- restart suite JSON:
  `/Volumes/Betty/Tmp/ii42_product_maturity_suite_20260615_restart.json`;
- benchmark JSON:
  `/Volumes/Betty/Tmp/ii42_product_maturity_20260615_c96.json`;
- ONNX Runtime build: `enabled:api=26`;
- local provider matrix, 2026-06-16:
  `CPUExecutionProvider` and `CoreMLExecutionProvider` available; `cpu`,
  `coreml`, and explicit `auto -> coreml` passed direct-debug and shared-worker
  product-query checks for 5 iterations each; `cuda` skipped on local Mac
  because `CUDAExecutionProvider` is unavailable;
- `asa` CUDA provider matrix, 2026-06-16:
  - Proxmox VMID `106` on `pve-rio` was changed from `x86-64-v2-AES` to
    `x86-64-v3`, exposing `avx`, `avx2`, and `fma` to the guest;
  - NVIDIA PyTorch container smoke passed on RTX 3090 after the CPU flag fix;
  - Debian's `libonnxruntime-dev` package provides only
    `CPUExecutionProvider`, `DnnlExecutionProvider`, and
    `XnnpackExecutionProvider`;
  - official `onnxruntime-linux-x64-gpu-1.21.0` plus local Python wheel cuDNN
    runtime exposed `CUDAExecutionProvider`;
  - `scripts/test_onnxruntime_provider_matrix.py --providers cuda auto cpu
    --iterations 3 --strict` passed direct-debug and shared-worker checks on
    ASA, with explicit `cuda -> cuda` and `auto -> cuda`.
  - a follow-up `--iterations 20 --strict` stability smoke also passed on ASA:
    `cuda`, `auto -> cuda`, and `cpu` completed 60 shared-worker requests with
    `0` failures and queue max depth `1`;
- build/link-order fix, 2026-06-16: ONNX Runtime `-L...` paths are now placed
  in `PG_LDFLAGS` before PostgreSQL's default library search path, preventing
  accelerator builds from accidentally linking against a distribution
  CPU-only `libonnxruntime` under `/usr/lib`;
- runtime requests after concurrency: `101`;
- runtime successes after concurrency: `101`;
- runtime failures: `0`;
- FIFO queue max depth: `6` to `15` across stress runs;
- FIFO queue waits: `94` to `96` across stress runs;
- FIFO max wait: `8 ms` to `23 ms` across stress runs;
- busy rejections: `0`;
- canceled requests: `0`;
- orphan responses: `0`;
- worker recoveries: `0`;
- product query backend model loading: disabled.

## Remaining Engineering Work

1. Final model artifact contract:
   - tokenizer and normalizer semantics;
   - output decoder;
   - atom namespace and scoring manifest;
   - compatibility checks for model/index/generation.
2. Runtime service hardening after model nomination:
   - queue depth;
   - worker pool sizing;
   - cancellation and response-failure policy;
   - release-grade CUDA package validation that avoids manual
     `LD_LIBRARY_PATH` assembly and ships the required provider runtime
     dependencies cleanly;
   - memory accounting and failure counters.
3. Production generation build:
   - real model-runtime batching and amortization;
   - larger real-corpus stress beyond the current `20k` synthetic build job
     run;
   - safe publish/rollback around previous generations under failure;
   - retention policy validation for old published generations and build
     artifacts.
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
- What retention period should apply to preserved immutable base generations
  after lifecycle-aware index teardown?
