# Testing and Validation

For source-build commands and release workflow notes, see
[Contribution](contribution.md).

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
- `CREATE INDEX USING ii42`
- `text[]`, `varchar[]`, `text`, `varchar`, and `int4[]` indexing
- canonical BM25 search APIs
- raw-query retrieval
- `@@` predicate behavior
- `<=>` ordered scans
- table-index diagnostics through supported SQL helpers
- automatic maintenance
- manual stale mode
- maintenance-state introspection
- maintenance-policy introspection
- maintenance-policy recommendation
- shared generation cache diagnostics and invalidation checks

## Mutable-Maintenance Smoke Tests

Dedicated scripts in the main repository cover:

- restart
- crash recovery
- local physical replication
- concurrent maintenance stability smoke
- query-first eventual clean-but-stale tail convergence smoke
- query-first eventual staged-maintenance cancellation smoke
- query-first eventual self-triggered background maintenance smoke
- payload-health corruption and repair smoke
- non-public extension schema wrapper smoke
- broader concurrent stress
- broader family soak

The concrete smoke scripts live in `scripts/` in the main repository.
They cover restart, crash recovery, local physical replication,
concurrent maintenance stability, query-first eventual clean-but-stale tail
convergence, staged-maintenance cancellation, payload-health corruption repair,
broader concurrent stress, non-public extension-schema wrapper resolution, and
family soak behavior.

Focused extension schema smoke:

```bash
python3 scripts/test_extension_schema_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql
```

This script verifies fresh install and `0.2.0` to current-version upgrade when the
extension is created in a non-`public` schema. It also verifies that
`ALTER EXTENSION ... SET SCHEMA` is rejected, because SQL helper functions
capture the extension schema for safe wrapper resolution.

Hybrid search coverage is part of the main regression test. It uses
synthetic vector-like candidates so the test suite does not require
`pgvector` or VectorChord:

- RRF fusion
- score fusion with `minmax`, `zscore`, `rank`, and `inverse_distance`
- mixed BM25-like and vector-distance-like candidates
- BM25 adapter output from `ii42_query(...)`

The schema smoke test also calls the hybrid fusion API from a non-`public`
extension schema, including the `0.2.0` to current-version upgrade path.

Focused model-backed index smoke:

```bash
python3 scripts/test_model_registry_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql
```

This script verifies the model-backed product surface: model registry creation,
manifest validation, model reloption round-trip, generation publish and delete,
runtime status, deterministic mock text queries, and clear runtime preflight
errors. It also checks the runtime contract and `bm25sae_v1` scoring contract
helper, including scoring-profile artifact compatibility, ONNX Runtime
build/probe diagnostics, and top-level deployment readiness status.

Focused model-backed parity suite:

```bash
python3 scripts/test_model_parity_suite.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql
```

This script builds a deterministic EATMH001 generation in SQL with
`ii42_model_generation_upsert_from_table(...)` and compares Python reference
ranking with direct C bytea query, resident by-id query, product atom query,
and deterministic mock text query paths. It also verifies
`ii42_evidence_atom_table_status(...)` accepts a valid atom table and reports a
length mismatch for an invalid one without building a payload. The same suite
checks `ii42_model_generation_build_plan(...)` before publishing, including
scoring artifact readiness.

Optional direct-debug ONNX Runtime ABI smoke:

```bash
brew install onnxruntime
python3 -m pip install --user onnx
make install II42_ENABLE_ONNXRUNTIME=1 \
    PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
python3 scripts/test_onnxruntime_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql
```

This script generates a tiny constant-output ONNX text-to-atoms fixture, calls
`ii42_onnxruntime_query_atoms(...)` as a superuser diagnostic, and verifies the
manifest runtime ABI, tokenizer, output decoder, and direct-debug session cache
behavior. It also verifies that product text query reports the shared runtime
service as required when `shared_preload_libraries = 'ii42'` is not active.
This smoke does not validate the shared runtime worker path; use the
runtime-service smokes below for that. Default builds without
`II42_ENABLE_ONNXRUNTIME=1` skip this optional smoke.

ONNX Runtime provider matrix and shared-service stability smoke:

```bash
python3 scripts/test_onnxruntime_provider_matrix.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --providers cpu coreml cuda auto \
    --iterations 5
```

This script starts a temporary PostgreSQL cluster with
`shared_preload_libraries = 'ii42'`, generates provider-specific tiny ONNX
model checkouts, and runs both `ii42_onnxruntime_query_atoms(...)` and product
`ii42_model_search(...)` through the shared runtime worker. It asserts the
requested and active ONNX Runtime provider for each run. Unavailable providers
are skipped by default; pass `--strict` when validating a deployment where a
provider must exist, for example CUDA on a GPU host.

On a CUDA host, run the same matrix with the deployment ONNX Runtime GPU
libraries first in `LD_LIBRARY_PATH` and use `--strict`:

```bash
LD_LIBRARY_PATH=/path/to/onnxruntime-gpu/lib:/path/to/cudnn/lib:$LD_LIBRARY_PATH \
python3 scripts/test_onnxruntime_provider_matrix.py \
    --pg-bin /usr/lib/postgresql/17/bin \
    --providers cuda auto cpu \
    --iterations 3 \
    --strict
```

This catches two deployment-specific errors that CPU/CoreML hosts cannot see:
linking against a distribution CPU-only `libonnxruntime` before the accelerator
package, and missing CUDA provider dependencies such as cuDNN.

Focused runtime-service smokes:

```bash
python3 scripts/test_runtime_service_required_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_runtime_service_temp_pg.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin
python3 scripts/test_runtime_service_privilege_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin
```

These scripts cover the shared-runtime product boundary. The required smoke
checks that ONNX-backed text query is unavailable without shared preload
instead of loading a model in the caller backend. The temp-cluster smoke starts
ii42 through `shared_preload_libraries`, validates shared runtime execution,
and checks that product query does not populate the direct-debug backend cache.
The privilege smoke confirms ordinary SQL roles can use granted
`ii42_model_search(...)` indexes but cannot send arbitrary server-local model
paths to the runtime service.
The runtime service exposes a bounded FIFO queue: full queues wait for the next
slot rather than failing on a queue timeout, while worker response failures
remain observable through runtime status counters and SQL errors.
Queue waits call PostgreSQL interrupt checks, so deployments should use an
appropriate `statement_timeout` or explicit cancellation policy as their
end-to-end request deadline rather than layering another runtime-worker timer.
Runtime status also reports cancellation, orphan-response, and worker-recovery
counters so high-pressure deployments can distinguish ordinary FIFO waiting
from abandoned callers or worker restart recovery.

Focused runtime-service restart smoke:

```bash
python3 scripts/test_runtime_service_restart_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --restart-wait-seconds 80
```

This script starts a shared-preload temporary PostgreSQL cluster, creates a
model-backed product index, terminates the shared runtime worker, waits for
PostgreSQL to restart the worker, and verifies that `ii42_model_search(...)`
still works after restart without enabling caller-backend model loading. It is
intentionally not part of the fast default maturity suite because PostgreSQL's
background-worker restart interval is slow by design.

Product maturity suite:

```bash
python3 scripts/run_product_maturity_suite.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --output /Volumes/Betty/Tmp/ii42_product_maturity_suite.json
```

This is the engineering release-hardening entrypoint. It runs the static
convergence inventory, product script compilation, runtime-service smokes,
generation build-job smoke, mutable lifecycle medium smoke, and the product
path benchmark. Use the individual focused scripts below to isolate a failure,
but use this suite when validating whether the model-independent product
engineering path is still coherent.

For slower release-hardening checks that wait for PostgreSQL background-worker
restart, add:

```bash
python3 scripts/run_product_maturity_suite.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --output /Volumes/Betty/Tmp/ii42_product_maturity_suite_restart.json \
    --include-restart-smoke \
    --skip-benchmark
```

Focused real-P2 mutable lifecycle and bounded mixed soak:

```bash
python3 scripts/test_p2_mutable_lifecycle_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --model-path /path/to/p2/model-checkout \
    --soak-queries 100 \
    --mixed-soak-cycles 20 \
    --output /tmp/ii42_p2_mutable_lifecycle.json
```

This is the authoritative product-route closure for a promoted P2 checkout.
It verifies the public `ii42_model_search(...)` path, least-privilege mutable
reads, current source-CTID mapping, relation-page versus generation fallback
score parity, stale payload rejection, CRUD/VACUUM/reinsert convergence,
periodic cold `REINDEX` fallback and republish, clean/crash restart, concurrent
read/write behavior, generation rotation, bounded retries, worker RSS, central
`ii42_model_mutable_contract_status(...)` fail-closed behavior, stable-ID
constraints, malformed sidecars, and lifecycle-aware index teardown through
`ii42_model_drop_index(...)`.
The mixed soak is a release gate; it does not replace a multi-day production
fault/load soak or per-corpus latency qualification.

Focused mutable lifecycle medium lifecycle/performance smoke:

```bash
python3 scripts/test_model_lifecycle_medium_perf.py \
    --docs 50000
```

This script verifies the current shared lifecycle shape for model-backed
indexes: build, publish, text query through the shared runtime service,
semantic debt recording for insert/update/delete, maintenance convergence,
`REINDEX INDEX`, lifecycle-aware `ii42_model_drop_index(...)`, sidecar cleanup,
and the no caller-backend semantic generation contract. It is lifecycle and
performance evidence, not a final retrieval quality claim. Plain `DROP INDEX`
is intentionally not the product teardown because it cannot clean rows keyed
by the old index OID in shared lifecycle relations.

Focused generation build-job lifecycle smoke:

```bash
python3 scripts/test_model_generation_build_job_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --docs 1024 \
    --chunk-rows 257
```

This script starts a shared-preload temporary PostgreSQL cluster, creates a
model-backed index, starts a chunk-resumable text-table generation build job,
runs chunk/batch workers until publish, validates product search against the
published generation, verifies unfinished jobs cannot be cleaned up without
`force`, and drops the staging table through explicit cleanup. It is the
focused release-hardening check for generation build job progress, resume,
publish, and retention behavior.

Focused generation build-job restart/resume smoke:

```bash
python3 scripts/test_model_generation_build_job_restart_smoke.py \
    --pg-bin /opt/homebrew/opt/postgresql@18/bin \
    --docs 2048 \
    --chunk-rows 257
```

This script starts a generation build job, runs one partial chunk, stops and
restarts PostgreSQL, verifies that partial progress and the staging atom table
survive restart, resumes the job to publish, validates product search, and then
explicitly cleans up the staging table. It is the focused check for resumable
generation build jobs across database restarts.

Focused product path benchmark:

```bash
make install II42_ENABLE_ONNXRUNTIME=1 \
    PG_CONFIG=/opt/homebrew/opt/postgresql@18/bin/pg_config
python3 scripts/benchmark_ii42_product_path.py
```

This benchmark starts a shared-preload temporary PostgreSQL cluster, builds
BM25 and model-backed indexes, runs `ii42_model_search(...)` through the
shared runtime service, records `EXPLAIN (ANALYZE, BUFFERS)` output, and checks
concurrent product text queries. It is an engineering latency and lifecycle
benchmark, not a final retrieval-quality matrix. Use `--skip-sae` only when
you intentionally want the BM25-only benchmark surface on a non-ONNX build.

Focused product convergence inventory:

```bash
python3 scripts/test_product_convergence_inventory.py
```

This static guard checks that active product docs, SQL, C code, and smoke tests
use the converged product shape: `ii42_model_search(...)` for string-first
product queries, shared-runtime status keys, no caller-backend model loading,
and no retired milestone/API wording outside explicit archive references or
negative regression checks.

The generation build SQL helpers expose resumable text-table generation control through
`ii42_model_generation_build_job_start_text_table(...)`,
`ii42_model_generation_build_job_run_text_chunk(...)`,
`ii42_model_generation_build_job_run_text_batch(...)`, and
`ii42_model_generation_build_job_cleanup(...)`. The remaining production work
is large-corpus stress coverage, real model batching/runtime amortization, and
safe publish/rollback/retention validation.

Shared generation diagnostics are covered by the main integration regression.
The regression checks that small indexes stay off the shared-cache descriptor
path, that `cache_epoch` advances after explicit refresh, and that
maintenance/REINDEX paths produce a new observable generation key.

The cache deployment model and connection-pool benchmark requirements are
documented in [Shared Generation Cache](shared-generation-cache.md). Runtime
memory sizing, workspace retention, and active warmup guidance are documented
in [Connection Memory and Index Prewarming](connection-memory.md).

Focused generation cache lifecycle smoke:

```bash
python3 scripts/test_generation_cache_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql \
    --dbname contrib_regression
```

This script verifies that operational cache clear removes corrupt descriptor
files, interrupted descriptor temp files, stale lock files, and failure
markers. It also uses independent psql backends to verify that maintenance
publishes a new observable generation key and that the new generation is
searchable.

Focused shared-preload generation cache smoke:

```bash
python3 scripts/test_shared_preload_generation_cache.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

This script starts a temporary PostgreSQL cluster with
`shared_preload_libraries = 'ii42'`, configures
`ii42.shared_generation_cache_size`, creates a BM25 index, prewarms it,
queries it from independent `psql` backends, and verifies that the main
shared-memory arena has one ready resident generation.

Focused shared-preload automatic preload smoke:

```bash
python3 scripts/test_shared_preload_auto_preload.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

This script verifies the `auto_preload` reloption validation, priority order,
background preload through the shared-preload worker, and the no-op behavior for
unmarked indexes.

Focused shared-preload standby smoke:

```bash
python3 scripts/test_shared_preload_standby_auto_preload.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

This script starts a temporary primary/standby pair, verifies that the standby
auto-preloads a marked index without performing maintenance, then rebuilds the
index on the primary and verifies that the standby reloads the replicated
current generation.

Focused generation cache connection-churn benchmark:

```bash
python3 scripts/benchmark_generation_cache_churn.py \
    --dataset webis-touche2020 \
    --max-cases 50 \
    --connections 4 \
    --parallelism 4 \
    --cases-per-connection 1
```

This benchmark prepares a large enough index to use the DSM generation cache,
clears volatile cache state, then launches fresh PostgreSQL backends against
the same index. The expected DSM V2 behavior is single-flight publish,
serialized attach, and a valid descriptor after the run.

Focused query-first eventual maintenance smoke:

```bash
python3 scripts/test_query_first_eventual_tail_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql \
    --dbname contrib_regression
```

This script verifies that query-first eventual maintenance can tolerate
concurrent tail inserts by publishing a complete clean-but-stale generation,
then retrying maintenance to converge the index to a clean state with the
inserted documents searchable.

Focused cancellation smoke:

```bash
python3 scripts/test_query_first_eventual_cancel_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql \
    --dbname contrib_regression
```

This script terminates a backend during the long staged-build phase, before the
final publish. It verifies the old base index remains readable with retryable
debt, then reruns maintenance to converge the index.

Focused self-triggered background maintenance smoke:

```bash
python3 scripts/test_query_first_eventual_background_smoke.py \
    --psql /opt/homebrew/opt/postgresql@18/bin/psql \
    --dbname contrib_regression
```

This script verifies that committed pending debt can wake a dynamic background
worker and converge without an explicit pg_cron call.

Focused payload-health corruption smoke:

```bash
python3 scripts/test_payload_health_corruption_smoke.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

This script truncates a temporary index relation after build, verifies cheap
payload-health diagnostics report `corrupt/rebuild_required`, verifies query
fails fast instead of cold-loading a bad payload, then verifies maintenance can
rebuild a new generation from the heap.

Focused compact maintenance builder smoke:

```bash
python3 scripts/test_compact_maintenance_builder.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin \
    --builder compact
```

This script starts a temporary shared-preload cluster, creates an eventual
`text[]` index, sets a rebuild memory budget that rejects the standard builder
under the `60%` headroom rule but admits the compact builder under the `75%`
headroom rule, runs due-index maintenance, and verifies the result reports
`builder=compact` with the new row searchable after publish.

Focused spill maintenance builder smoke:

```bash
python3 scripts/test_compact_maintenance_builder.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin \
    --builder spill
```

This runs the same online maintenance path with a tighter memory budget that
rejects standard and compact builders under their headroom rules but admits the
spill builder. It verifies `builder=spill` and confirms the streamed
segmented generation is searchable.

Focused segmented generation storage bloat smoke:

```bash
python3 scripts/test_segmented_generation_storage_bloat.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

This script starts a temporary shared-preload cluster, repeatedly writes new
rows, runs online maintenance, preloads the active generation, and verifies the
index remains searchable while relation size stays bounded by active generation
size instead of growing by one full retired generation per rebuild.

Focused shared-preload generation rollout smoke:

```bash
python3 scripts/test_shared_preload_generation_rollout.py \
    --bindir /opt/homebrew/opt/postgresql@18/bin
```

This script starts a temporary shared-preload cluster, pins the current resident
generation with open cursors, warms multiple long-lived idle connections,
publishes a new online-maintained generation, and verifies the new generation
becomes resident while the old generation stays usable until each cursor
releases its ref. It also checks warmed idle connections and former holder
connections can query the new generation after rollout, then confirms the
obsolete shared entry is reclaimed after all cursors close.

## Benchmark Validation

Benchmark tooling is also part of validation because maintenance policy
is benchmark-backed.

Important benchmark harnesses also live in `scripts/` in the main
repository. They cover automatic maintenance, churn benchmarks, policy
sweeps, policy matrices, long-run profiles, and production-shaped trace
profiles.

For query-first eventual backfill behavior, use:

```bash
II42_BENCH_DSN='dbname=postgres user=leask' \
python3 scripts/benchmark_query_first_eventual_backfill.py \
    --output /tmp/ii42_eventual_backfill.json
```

This benchmark compares eager exact maintenance with query-first eventual
maintenance while a non-indexed text column is backfilled and concurrent
queries hit the indexed title-token column.

Recent query-first eventual background-maintenance validation:

- [`performance/reports/query-first-eventual-background-maintenance.md`](performance/reports/query-first-eventual-background-maintenance.md)

## Filtered Ranked SQL Validation Gate

For SQL-surface changes that affect filtered/ranked query composition,
validation should include all of the following:

- unit tests and `make installcheck`
- at least one integration case for:
  - `@@` plus `<=>`
  - `@@@` plus `<=>`
  - `ii42_ranked_query(...)`
- `EXPLAIN (FORMAT JSON)` inspection through:
  - `ii42_fast_path_plan(...)`
  - or `ii42_fast_path_explain(...)`

The goal is not just functional correctness. The goal is to confirm
that the intended SQL shape still uses a `ii42` index-aware plan
instead of silently degrading into a broader executor path.

If a new helper only wraps an existing exact surface, the benchmark gate
can stay narrow. At minimum it should cover:

- one canonical `rowset` case
- one combined filter/rank SQL case

If a new helper changes how filtered/ranked SQL is composed, it should
also be checked against a representative benchmark slice before the
surface is treated as stable.

## Field-Aware Helper Validation Slice

The structured field-aware helpers have one focused benchmark slice:

- [`../scripts/benchmark_sql_field_helpers.py`](../scripts/benchmark_sql_field_helpers.py)

It validates:

- result equivalence against explicit `ii42_fusion(...)`
- latency overhead for:
  - `ii42_fusion_query_weighted(...)`
  - `ii42_fusion_query_fields(...)`
  - `ii42_fusion_query(...)`

Current benchmark summary:

- all helper variants matched the explicit baseline exactly
- all variants stayed sub-millisecond on the focused synthetic slice

Report and raw data:

- [`performance/reports/sql-field-helpers-benchmark.md`](performance/reports/sql-field-helpers-benchmark.md)
- [`performance/data/diagnostics/sql-field-helpers-2026-03-26.json`](performance/data/diagnostics/sql-field-helpers-2026-03-26.json)

## Practical Rule

For code changes:

- run unit and integration tests

For maintenance-path changes:

- run unit and integration tests
- run the dedicated smoke scripts
- rerun the relevant benchmark slice
