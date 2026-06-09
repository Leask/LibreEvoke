# II-42 SAE Productization Plan

Date: 2026-06-04

## Purpose

This is the productization tracker for the II-42 BM25+SAE route.

The research goal remains:

```text
string query -> built-in text-to-atoms encoder -> unified BM25+SAE sparse index
```

The product value is not another late-fusion layer over dense vectors. The product
path should remove query-time dense retrieval from the user-facing API while
keeping dense models available as training and evaluation teachers.

This document is intentionally separate from M130/M150/M160 training plans. Those
plans decide which model checkpoint is strong enough. This file tracks what the
PostgreSQL extension, SQL API, model registry, generation storage, tests,
operations, and release path still need before the SAE route can be shipped.

## Current Decision

Productization may proceed as a model-swappable read-only engineering skeleton,
but a public dense-removal claim is not approved until the selected BM25+SAE
checkpoint passes the official full-corpus quality and cost gates.

Current default interpretation:

- `M130 Stage C doc64/query80` is the completed historical product-shaped
  baseline.
- `M160A` is the active replacement candidate because it trains on a broader
  BEIR + Wikipedia + arXiv + PubMed PPLX surface.
- `A150/A160/A170` is the current API-facing engineering layer. It supports
  model checkout metadata, model-backed index reloptions, read-only generation
  publishing from bytea/files/precomputed atom tables, deterministic query
  parity, runtime manifest validation, ONNX Runtime C API discovery, shared
  runtime-service status, and tiny fixture ONNX execution through the runtime
  worker when ii42 is loaded with `shared_preload_libraries`. It does not yet
  execute a real promoted text-to-atoms model inside PostgreSQL.
- Native read-only SAE/evidence-atom SQL functions exist as research/runtime
  harnesses. The model-backed product helpers can now route through them when
  query atoms are supplied directly or by deterministic mock runtime fixtures.

## Current Engineering Snapshot

The model-independent read-only path is now usable for precomputed atom tables:

```text
model checkout + ii42 index reloptions
    -> precomputed document atom table
    -> atom-table validation status
    -> EATMH generation build
    -> model-backed generation publish
    -> resident evidence-atom query
    -> product atom/text wrapper parity
```

Implemented and verified:

- model registry and manifest validation;
- product-facing index reloptions with A150 compatibility aliases;
- model/generation compatibility checks;
- generation publish/delete from bytea, server-local file, and precomputed atom
  table;
- atom-table validation diagnostics before build/publish;
- generation metadata snapshots that record builder and atom-table status;
- non-throwing model index/runtime status helpers;
- ONNX Runtime C API loader/version discovery;
- default `II42_ENABLE_ONNXRUNTIME=auto` build wiring through
  `pkg-config libonnxruntime`, so CPU ONNX Runtime is compiled in when the
  development package is available;
- A172 tiny ONNX text-to-atoms fixture and runtime-enabled smoke tests;
- A172c shared runtime-service worker contract. Product `text -> atoms` paths
  require `shared_preload_libraries = 'ii42'`; ordinary backends do not own
  model sessions and call the runtime service instead;
- backend-local ONNX session cache diagnostics and clear helper for direct
  runtime debugging only;
- A172b runtime ABI/decode contract and `bm25sae_v1` scoring contract SQL
  helpers;
- limited artifact-driven ONNX tokenizer/output decoding through
  `ii42_token_hash_v1` and `runtime_output`;
- `ii42_model_import_plan(...)` and `ii42_model_import(...)` for
  model-swappable checkout import with runtime provider/address/parameters;
- A180b scoring artifact reader, deployable scoring-config extraction, and
  `bm25sae_v1` artifact compatibility checks;
- A190 generation build job table and status/update helpers for resumable
  builder control-plane tracking;
- `ii42_model_encode_text(...)` as the shared text-to-atoms runtime boundary;
- `ii42_model_search(...)` as the product-facing string-first model-backed
  search wrapper, while preserving the existing BM25-only `ii42_search(...)`;
- row-by-row `ii42_model_generation_build_from_text_table(...)` worker for
  model-runtime-backed generation builds;
- A190 job-visible text-table generation runner that records lifecycle state
  and publishes a runtime-built generation;
- A190d chunk-resumable text-table generation job runner with a persistent
  staging atom table, explicit per-chunk progress, job-level advisory locking,
  and batch-control/failure/cleanup policy metadata;
- explicit A190 generation job cleanup helper for finished job staging tables;
- A200f mutable hybrid maintenance, overlay, semantic debt, and hardening
  helpers:
  `ii42_model_mutable_maintenance_contract(...)` and
  `ii42_model_mutable_maintenance_status(...)`, plus relation-owned delta,
  tombstone, overlay status, semantic debt ledger, configured reloptions, and
  worker-facing semantic debt consumption, semantic maintenance plan helpers,
  configured foreground-debt bridge, and retired-generation finalizer;
- bounded `ii42.onnxruntime_session_cache_size` policy retained for direct
  ONNX debug helpers; product text query sessions are owned by the shared
  runtime worker;
- manifest-driven ONNX Runtime input/output tensor names through
  `runtime_io`;
- top-level model deployment readiness summary for atom/text query paths;
- precomputed atom-table generation build planning diagnostics;
- deterministic mock `ii42_model_query_text(...)` path;
- Python/C/PostgreSQL parity suite for direct bytea, resident by-id, product
  atom wrapper, and mock text wrapper query paths.

Not implemented yet:

- production tokenizer/normalizer semantics beyond the limited
  `ii42_token_hash_v1` engineering contract;
- ONNX cache memory accounting and final sizing for promoted model artifacts;
- production-scale generation worker scheduling beyond SQL batch-control wrappers
  for large corpora;
- native physical mutable model-backed maintenance implementation beyond the
  A200f SQL overlay/debt/compaction bridge; A200 design is captured in
  `ii42-mutable-hybrid-index-plan.md`;
- public string-first query API freeze beyond the current
  `ii42_model_search(...)` wrapper;
- official model promotion and product benchmark gate.

## Non-Goals Before Product Freeze

- Do not expose raw atom arrays as the primary user API.
- Do not claim dense vector removal until the promoted model passes the gate.
- Do not require application code to run the encoder for normal product use.
- Do not freeze mutable SAE index maintenance until read-only generation
  publishing is stable.
- Do not merge training-only scripts or transient run reports into the product
  release surface.

## Product Surface Target

The intended product API should look like ordinary SQL over text:

```sql
CREATE EXTENSION ii42;

SELECT ii42_model_register(
    'public.ii42_models'::regclass,
    'pplx_sae_m160_candidate',
    '/opt/ii42/models/pplx_sae_m160_candidate',
    '{"stage": "candidate"}'::jsonb
);

CREATE INDEX docs_body_idx
ON docs
USING ii42 (body)
WITH (
    model = 'pplx_sae_m160_candidate',
    model_path = '/opt/ii42/models/pplx_sae_m160_candidate',
    generation_table = 'public.ii42_generations',
    generation_id = 'docs_body_v1',
    consistency = 'eventual',
    auto_preload = 1
);

SELECT *
FROM ii42_model_search(
    'docs_body_idx'::regclass,
    'neural retrieval for RAG',
    20
);
```

The exact names can still change. The important shape is:

- users pass strings;
- the extension owns encoder loading, tokenization, atom extraction, BM25 scoring,
  SAE scoring, fusion, and final ordering;
- model checkout and generation metadata are explicit and inspectable;
- fallback debug APIs may accept atoms, but they are not the primary route.

## Productization Tracks

| Track | Status | Next Decision |
| --- | --- | --- |
| Model quality gate | Open | Promote M160A/M160B only after official full-corpus matrix beats BM25+dense and cost is acceptable |
| A150 model registry | Usable | Keep compatibility aliases but document generic product names as canonical |
| Model checkout contract | Partial | Required manifest fields, A170 runtime ABI and runtime IO whitelist, runtime provider/address/parameter import plan, artifact path/checksum validation, and model/generation compatibility checks exist |
| Built-in encoder runtime | Partial | ONNX Runtime CPU is the selected first runtime; A172b exposes tokenizer/output/batch decode contracts and A172c routes product text encoding through a shared runtime worker, while promoted-model tokenizer semantics remain pending |
| Document generation build | Partial | Low-level EATMH builder, precomputed-atom table builder, row-by-row runtime text builder, job-visible text runner, and A190d chunk/batch-control runner exist; native batch ABI and external-scale scheduler remain pending |
| Query-time text-to-atoms | Partial | `ii42_model_search(...)` is the current product-facing wrapper over `ii42_model_query_text(...)`; deterministic mock fixtures work without runtime service, and ONNX text encoding requires the A172c shared runtime worker |
| Unified BM25+SAE scoring | Partial | `bm25sae_v1` contract and A180b scoring-config extraction exist; learned constants remain model-artifact data rather than SQL code |
| Read-only generation storage | Usable | Product helpers publish/delete model-backed generations from `bytea`, server-local files, and precomputed atom tables |
| Main index integration | Open | Wire model-backed generations into `CREATE INDEX USING ii42` instead of sidecar-only calls |
| Cache and preload | Partial | Extend shared generation cache/preload policy to model and SAE generation payloads |
| Maintenance model | A200f bridge implemented | Follow `ii42-mutable-hybrid-index-plan.md`: contract/status plus base+delta+tombstone SQL overlay query, configured overlay/debt/threshold reloptions, SQL semantic debt ledger, semantic maintenance plan, direct debt maintain, due-helper integration, C worker semantic-only fallback, configured foreground debt bridge, and retired-generation finalizer exist; next step is native semantic page storage |
| Regression tests | Usable | A150/A160 smoke and parity suite cover registry, manifest failures, metadata round-trip, table status, publish helpers, direct/resident/product/text parity, and installcheck |
| Benchmark gate | Open | Produce official full-corpus quality, latency, postings, memory, and payload matrix |
| Packaging | Open | Bundle model runtime dependencies and document server-local model installation |
| Documentation | Partial | Quickstart, runtime fixture, query API, scoring, and operations docs exist; manifest, generation-build, packaging, and benchmark-methodology docs remain |

## Milestone Plan

### A150: Registry And Metadata Baseline

Goal: make model checkout metadata explicit and testable.

Current state:

- `ii42_a150_model_create_table(...)` exists.
- `ii42_a150_model_register(...)` exists.
- `ii42_a150_model_list(...)` exists.
- `ii42_a150_index_options(...)` exists.
- Generic wrappers `ii42_model_create_table(...)`,
  `ii42_model_register(...)`, `ii42_model_list(...)`, and
  `ii42_index_model_options(...)` exist.
- Product-facing reloption aliases are available:
  - `model`
  - `model_path`
  - `generation_table`
  - `generation_id`
  - `atom_space`
  - `scoring_profile`
- A150 model checkout example exists under `docs/examples/`.
- A150 registry smoke test exists under `scripts/`.
- `ii42_model_generation_options(...)` validates model id, atom-space, and
  scoring-profile compatibility before model-backed generation queries.
- `ii42_model_generation_upsert(...)` and
  `ii42_model_generation_delete(...)` publish/delete the generation attached to
  an index using product compatibility metadata.
- `ii42_model_generation_upsert_file(...)` publishes a server-local generation
  artifact without forcing operators to inline raw `bytea`.
- `ii42_evidence_atom_table_status(...)` provides non-throwing diagnostics for
  precomputed document atom tables before payload build/publish.
- `ii42_model_generation_upsert_from_table(...)` builds and publishes a
  generation from a table of precomputed document atom arrays and records the
  atom-table status snapshot in generation metadata.
- `ii42_model_encode_text(...)` exposes the model-agnostic text-to-atoms
  runtime boundary for query and document paths.
- `ii42_model_generation_build_from_text_table(...)` provides the first
  encoder-backed generation worker skeleton: it encodes rows through the
  configured runtime, builds a document atom table, and publishes a generation.
- `ii42_model_generation_build_job_run_text_table(...)` records and runs a
  job-visible text-table build using the same runtime boundary. It is useful for
  lifecycle/status integration but is not chunk-resumable yet.
- `ii42_model_generation_build_job_start_text_table(...)`,
  `ii42_model_generation_build_job_run_text_chunk(...)`, and
  `ii42_model_generation_build_job_run_text_batch(...)` provide the A190d
  chunk-resumable worker path: a persistent staging atom table is created once,
  chunks resume by document id, duplicate workers are skipped by a job-level
  advisory lock, and the final chunk can publish the generation.
- `ii42_model_generation_build_job_cleanup(...)` explicitly drops staging
  resources for finished jobs and records cleanup metadata.
- `ii42_model_search(...)` provides the current product-facing string-first
  model-backed query wrapper without changing the existing BM25-only
  `ii42_search(...)` behavior.
- `ii42_model_index_status(...)` provides non-throwing deployment diagnostics
  for index metadata, generation row state, compatibility errors, and cache
  state.
- `ii42_model_runtime_options(...)` and `ii42_model_runtime_status(...)`
  validate model runtime metadata and expose the A170 runtime boundary.
- `ii42_runtime_loader_status()` probes optional ONNX Runtime C API
  availability and reports structured library/version/error fields without
  making the extension hard-link to ONNX Runtime.
- `ii42_runtime_contract()` describes supported runtime ABI contracts.
- `ii42_scoring_profile_contract(...)` and
  `ii42_model_scoring_status(...)` expose the product scoring contract boundary.
- `ii42_model_artifact_json(...)` reads declared server-local JSON artifacts,
  and scoring status verifies `bm25sae_v1` artifact compatibility.
- `ii42_model_import_plan(...)` validates a checkout and reports runtime
  provider, address, parameters, and execution readiness before registration.
- `ii42_model_import(...)` imports a checkout by reading `model_id` and runtime
  config from the manifest, then registers it in the model table.
- `ii42_model_generation_build_plan(...)` checks index/scoring/runtime/table
  readiness before publish.
- `ii42_model_deployment_status(...)` summarizes generation, scoring, runtime,
  atom-query, and text-query readiness for operators.

Remaining:

- Promote the current row-by-row
  `ii42_model_generation_build_from_text_table(...)` worker into a batched,
  resumable encoder-backed document-generation builder.
- Add manifest compatibility fields:
  - `ii42_schema_version`
  - `atom_space_id`
  - `scoring_profile_id`
  - `query_active_default`
  - `doc_active_default`
  - `max_df_policy`
- Add negative tests for missing manifest fields and incompatible atom spaces.

Acceptance:

- Fresh install can register a model checkout and attach it to an index.
- Smoke test proves options round-trip through PostgreSQL.
- No model execution is required yet.

Current verdict: accepted for the read-only skeleton. Further work should build
on the generic product names and keep A150 names as compatibility aliases.

### A160: Read-Only Model-Backed Query Skeleton

Goal: connect a registered model checkout to the existing read-only
evidence-atom generation query path.

Scope:

- Keep the generation read-only.
- Use a precomputed generation table.
- Accept query atoms directly until the built-in encoder runtime is ready.
- Preserve model-swappability: changing models means registering a new checkout
  and building a new generation.

Tasks:

- Add a canonical generation table name and schema contract.
- Use the current low-level `ii42_evidence_atom_build_generation(...)` helper
  for deterministic payload parity and small generated payloads.
- Use `ii42_evidence_atom_build_generation_from_table(...)` for tables that
  already contain precomputed document atom arrays.
- Use `ii42_model_generation_build_from_text_table(...)` as the first
  model-runtime-backed builder above the current precomputed-atom table helper.
- Use `ii42_model_generation_upsert_file(...)` for offline-builder deployment
  paths until table build is production-ready.
- Add query helper that resolves:
  - index regclass;
  - attached model metadata;
  - generation table and generation id;
  - query atoms;
  - top-k.
- Route through existing evidence-atom / unified payload C query functions.
- Return `ii42_result_hit` or a product-specific superset with scores and
  diagnostics.

Acceptance:

- A user can run one SQL call with query atoms and receive ranked rows.
- Python/C/PostgreSQL parity passes for the same generation and query atoms.
- The path works without pgvector or VectorChord.

Current verdict: accepted for precomputed atom tables. The remaining A160/A190
gap is streaming document encoding/build, not the resident query path.

### A170: Built-In Encoder Runtime

Goal: PostgreSQL can turn query text into SAE atoms without application-side
embedding.

Runtime options to evaluate:

| Runtime | Pros | Risks |
| --- | --- | --- |
| ONNX Runtime | Stable C API, production-friendly | Extension packaging and CPU/GPU provider complexity |
| TorchScript / libtorch | Direct PyTorch export path | Heavy dependency, harder PostgreSQL packaging |
| GGML-style runtime | Small deployable runtime | More conversion work, model architecture constraints |
| External helper process | Operationally flexible | Violates the strongest “inside SQL” product goal unless treated as optional |

Initial recommendation:

- Start with ONNX Runtime for the first product skeleton.
- Keep a manifest field that allows future runtime replacement.
- Add a hard separation between training artifacts and deployable model checkout.

Tasks:

- Define encoder input normalization, tokenizer files, and max length.
- Keep `ii42_model_search(...)` as the stable public SQL entrypoint, with
  `ii42_model_query_text(...)` retained as the lower-level runtime boundary.
- Load model sessions only inside the shared runtime worker for product
  `text -> atoms`; ordinary backends must not hold model sessions.
- Convert output to top-k query atoms and weights.
- Add runtime diagnostics:
  - model id;
  - atom count;
  - encoder latency;
  - query fanout estimate;
  - selected scoring profile.
- Current runtime-loader diagnostics expose ONNX Runtime C API availability and
  structured library/version/error fields; real model cache diagnostics come
  after the runtime-enabled loader is linked.

Acceptance:

- Query text reaches the SAE scorer without external dense retrieval.
- Encoder latency is measurable and cache behavior is explicit.
- Model failures produce clear SQL errors, not backend crashes.

### A180: Product Scoring Contract

Goal: freeze the BM25+SAE scoring policy for product use.

Current research evidence:

- SAE-only can outperform dense on some staged surfaces.
- BM25 can improve recall and MAP but can also hurt top-rank ordering if
  over-weighted.
- Fixed global BM25/SAE weights are too blunt for all datasets.
- Fanout is a first-order product constraint, not only an implementation detail.

Tasks:

- Promote one scoring profile format into the model manifest.
  Current status: `bm25sae_v1` artifact shape is validated by
  `ii42_model_scoring_status(...)`, but learned constants still come from the
  eventual promoted model artifact.
- Support query-level scale parameters from the model or profile.
- Define exact normalization:
  - BM25 score normalization;
  - SAE impact normalization;
  - rank/admission policy;
  - max-DF / high-fanout atom policy;
  - final tie-breaks.
- Add diagnostics that explain top-k sources:
  - BM25-only hit;
  - SAE-only hit;
  - shared hit;
  - pruned high-DF atom;
  - rerank contribution.

Acceptance:

- Same query/generation produces deterministic top-k.
- Product scoring matches the benchmark scorer bit-for-bit or within documented
  floating tolerance.
- No hidden dense score is used at query time.

### A190: Index Build And Generation Publish

Goal: build production generations from table data and publish them safely.

Tasks:

- Decide whether model-backed index build writes SAE generations into:
  - the index relation;
  - an auxiliary generation table;
  - or a hybrid relation-owned sidecar.
- Add build-time document encoding.
- Add resumable generation build for large corpora.
- Add generation publish transaction:
  - build new generation;
  - validate;
  - publish active generation id;
  - keep old generation until no backend references it.
- Integrate `auto_preload` with model-backed generation payloads.

Acceptance:

- Rebuild does not block ordinary text BM25 queries longer than necessary.
- A failed generation build leaves the previous generation active.
- Shared preload can warm the active generation.

### A200: Mutable Hybrid Maintenance

Goal: make model-backed BM25+SAE indexes operational for real mutable tables
without introducing a second semantic scheduler.

Canonical plan:

- `ii42-mutable-hybrid-index-plan.md`

Core decision:

- model-backed BM25+SAE indexes use the same `CREATE INDEX USING ii42` lifecycle
  as normal BM25 indexes;
- `manual`, `eventual`, and `realtime` are whole-index consistency policies, not
  split lexical/semantic policies;
- `eventual` is recommended for large model-backed workloads, but it is not a
  hidden default until we make a separate product decision;
- SAE mutable state adds semantic debt and semantic postings to the existing
  stale/debt/worker model;
- no independent SAE scheduler is introduced.

Current implementation:

- `ii42_model_mutable_maintenance_contract()` returns the A200e contract:
  whole-index consistency semantics, no separate SAE scheduler, and the planned
  base/delta/tombstone/debt/worker/threshold segment model;
- `ii42_model_mutable_maintenance_status(index)` combines
  `ii42_index_details(...)`, model deployment status, lexical debt, SQL overlay
  API availability, and optional semantic-debt ledger counters;
- `ii42_model_mutable_overlay_create_table(...)` creates the relation-owned
  A200b delta/tombstone overlay table;
- `ii42_model_mutable_delta_upsert(...)` and
  `ii42_model_mutable_tombstone(...)` mutate the overlay;
- `ii42_model_semantic_debt_create_table(...)`,
  `ii42_model_semantic_debt_record(...)`,
  `ii42_model_semantic_debt_resolve(...)`, and
  `ii42_model_semantic_debt_status(...)` provide the A200c semantic debt ledger;
- `ii42_model_semantic_maintenance_plan(...)` exposes A200e threshold, batch,
  WAL-backed relation, compaction, and failure-safety diagnostics;
- `ii42_model_semantic_debt_maintain(...)` provides the A200e worker-facing
  debt processor, derives batch size from the index plan when omitted, and
  `ii42_index_maintain_due(...)` now attempts semantic debt after lexical
  maintenance does not emit useful work;
- the C background worker falls back to the SQL due helper when the lexical C
  path has no completed work, preserving one scheduler for semantic-only debt;
- `semantic_overlay_table`, `semantic_debt_table`,
  `semantic_maintenance_max_rows`, `auto_rebuild_semantic_pending_docs`, and
  `auto_rebuild_semantic_delta_bytes` index reloptions bind a model-backed index
  to its mutable overlay/debt relations and threshold policy;
- `ii42_model_mutable_query_atoms(...)` and
  `ii42_model_mutable_query_text(...)` query immutable base generation plus
  overlay through one model-backed ranking surface;
- A150 smoke tests verify that the contract does not introduce a separate SAE
  scheduler, does not hide an `eventual` default, keeps one consistency policy
  for lexical and semantic postings, exposes lexical debt from existing ii42
  details, and validates base/delta/tombstone query behavior.

Design shape:

- base segment: immutable lexical BM25 postings and semantic SAE atom postings;
- delta segment: append-only lexical and semantic postings when available;
- semantic encode debt: rows that need model encoding before semantic postings
  are complete;
- tombstone segment: deletes and replaced document identities;
- maintenance worker: existing ii42 worker discovers, prioritizes, encodes,
  compacts, validates, and publishes one index under the existing worker limits.

Acceptance:

- Large knowledge-base workloads can run in recommended `eventual` mode without
  foreground encoder/build stalls.
- Queries keep using the last valid base segment plus documented visible delta
  while maintenance catches up.
- `realtime` never silently degrades into BM25-fresh/SAE-stale hybrid results.
- Semantic freshness debt is exposed through status and diagnostics.
- VACUUM/delete/restart/crash recovery tests prove stale generations and
  tombstones remain safe until compaction.

## Model Promotion Gate

Before public dense-removal positioning, the promoted checkpoint must pass an
official product gate:

| Gate | Requirement |
| --- | --- |
| Quality | BM25+SAE beats BM25+dense on official full-corpus Recall@100, NDCG@10, and MAP@100 |
| Robustness | No single hard dataset collapse hidden by macro average |
| Cost | SAE postings, accumulator entries, memory, and p95 latency are within production budget |
| Reproducibility | Run artifacts, manifest, checkpoint, and scoring profile are reconstructible |
| Independence | Query-time path does not call dense retrieval or pgvector |
| Diagnostics | Miss taxonomy and fanout taxonomy are available for failures |

If a checkpoint improves quality but fails cost, it can become a research
candidate but not the product default.

## Engineering Validation Matrix

Every product milestone should report:

- SQL install smoke:
  - `CREATE EXTENSION ii42`
  - model table creation
  - model registration
  - index creation with model reloptions
- Query smoke:
  - A160: query atoms return rows through the model-backed generation path;
  - A170+: text query returns rows through the built-in text-to-atoms runtime;
  - no dense extension required;
  - explain output identifies model-backed path.
- Parity:
  - Python reference scorer
  - C scorer
  - PostgreSQL SQL function
- Reliability:
  - restart
  - crash smoke
  - shared preload warm/cold
  - generation cache eviction
  - `ii42_model_index_status(...)` before and after publish/query/delete
- Performance:
  - encoder latency
  - postings/query
  - candidate docs/query
  - rerank terms/query
  - p50/p95 query latency
  - resident memory
  - payload size

## Documentation Deliverables

Required product docs:

- Model checkout contract.
- A170 runtime contract.
- A180 scoring profile reference.
- Model-backed index quickstart.
- Manifest reference.
- Generation build and publish guide.
- Query API reference.
- Scoring profile reference.
- Operations guide:
  - preload;
  - maintenance;
  - rebuild;
  - model upgrade;
  - rollback.
- Benchmark methodology for BM25, dense, BM25+dense, SAE, and BM25+SAE.

Research reports should stay under `docs/research-reports/` unless they are
rewritten into product-facing guidance.

## Immediate Next Steps

Current completed slice:

1. A150 generic product names exist for model registry and index metadata.
2. A150 manifest validation rejects incomplete model checkouts.
3. A160 `ii42_model_query_atoms(...)` resolves generation metadata from the
   index and enters the existing read-only evidence-atom query path.
4. `ii42_model_generation_upsert(...)`,
   `ii42_model_generation_upsert_file(...)`, and
   `ii42_model_generation_delete(...)` cover the deployment lifecycle for
   prebuilt generations.
5. `ii42_model_runtime_options(...)` and
   `ii42_model_runtime_status(...)` expose the runtime contract.
6. `ii42_model_search(...)` is present as the current product-facing
   string-first model-backed entrypoint. It wraps `ii42_model_query_text(...)`,
   which remains the lower-level text-to-atoms query boundary. Current builds
   support deterministic mock fixtures and fail ONNX execution with a clear
   runtime-enabled-build error when ONNX support is not compiled in.
7. Smoke tests cover registry setup, invalid manifest rejection, reloption
   round-trip, missing generation rejection, direct bytea query, resident by-id
   query, product atom wrapper, mock text wrapper, and file publish.
8. `ii42_evidence_atom_build_generation(...)` builds EATMH001 payloads from
   flat arrays in SQL for generated-payload smoke/parity checks.
9. `ii42_evidence_atom_build_generation_from_table(...)` builds EATMH001
   payloads from a table of precomputed document atom arrays.
10. `ii42_evidence_atom_table_status(...)` reports document/posting counts and
   common atom-table validity failures before build/publish.
11. `ii42_model_generation_upsert_from_table(...)` combines table-backed
   generation build with model-backed compatibility metadata publishing.
12. `scripts/test_a160_model_parity_suite.py` compares Python reference scoring,
   direct C query, resident by-id query, product atom wrapper, and mock text
   wrapper over a deterministic table-built payload.
13. `ii42_runtime_contract()`, `ii42_scoring_profile_contract(...)`,
   `ii42_model_artifact_json(...)`, `ii42_model_scoring_status(...)`, and
   `ii42_model_generation_build_plan(...)` expose deployable runtime/scoring
   and publish-readiness status.
14. `ii42_model_deployment_status(...)` summarizes atom-query and text-query
   readiness across generation, runtime, and scoring layers.
15. `scripts/create_a171_runtime_fixture.py` creates a minimal server-local
   checkout fixture that follows the A172 runtime ABI layout.
16. Product docs now include quickstart, runtime fixture, scoring profile,
   query API, and operations guide pages for the read-only model-backed path.
17. `II42_ENABLE_ONNXRUNTIME=1` enables ONNX Runtime C API headers/link flags
   through `pkg-config libonnxruntime`, and loader status reports whether the
   build was compiled with that support.
18. `scripts/create_a171_runtime_fixture.py --tiny-onnx` creates an executable
   A172 constant-output ONNX fixture, and
   `scripts/test_a172_onnxruntime_smoke.py` verifies that a runtime-enabled
   PostgreSQL build can run it and route returned atoms through the scorer.
19. `ii42_model_generation_build_job_create_table(...)`,
   `ii42_model_generation_build_job_start(...)`,
   `ii42_model_generation_build_job_update(...)`, and
   `ii42_model_generation_build_job_status(...)` provide the A190a
   operator-visible job/status surface for streaming/resumable builders.
20. `ii42_model_generation_build_job_run_text_table(...)` provides the A190b
   job-visible text-table build runner. It records `planned`, `running`, and
   `published` states around a runtime-backed build and keeps the later
   chunk/resume worker API shape explicit.
21. `ii42_model_generation_build_job_start_text_table(...)`,
   `ii42_model_generation_build_job_run_text_chunk(...)`, and
   `ii42_model_generation_build_job_run_text_batch(...)` provide the A190d
   chunk-resumable text-table builder with job-level advisory locking and
   batch-control metadata. Smoke tests cover two one-row chunks, batch runner
   publish, and `ii42_model_search(...)` over the published generation.
22. `ii42_model_generation_build_job_cleanup(...)` provides explicit cleanup
   for finished job staging tables, with smoke coverage for staging-table drop
   and cleanup metadata.
23. `ii42_model_mutable_maintenance_contract()` and
   `ii42_model_mutable_maintenance_status(...)` provide the A200f mutable
   hybrid maintenance contract/status surface. Smoke tests cover no separate
   SAE scheduler, no hidden `eventual` default, unified consistency semantics,
   lexical-debt source wiring, overlay API availability, semantic-debt ledger
   attachment, debt counters, worker-facing debt readiness, the A200e semantic
   maintenance plan, configured foreground debt bridge, and retired-generation
   finalizer.
24. `ii42_model_mutable_overlay_create_table(...)`,
   `ii42_model_mutable_delta_upsert(...)`,
   `ii42_model_mutable_tombstone(...)`,
   `ii42_model_mutable_overlay_status(...)`,
   `ii42_model_mutable_query_atoms(...)`, and
   `ii42_model_mutable_query_text(...)` provide the A200b base+delta+tombstone
   overlay prototype. Smoke tests cover base-only query, delta insertion,
   base replacement merge, tombstone skip, and text-query parity.
25. `ii42_model_semantic_debt_create_table(...)`,
   `ii42_model_semantic_debt_record(...)`,
   `ii42_model_semantic_debt_resolve(...)`, and
   `ii42_model_semantic_debt_status(...)` provide the A200c semantic debt
   ledger. Smoke tests cover pending encode/replace rows, maintenance status
   aggregation, encoded/failed resolution, and latest error reporting.
26. `ii42_model_semantic_maintenance_plan(...)` and
   `ii42_model_semantic_debt_maintain(...)` provide A200e worker-facing debt
   processing. They derive batch size from index reloptions, lock pending rows
   with `FOR UPDATE SKIP LOCKED`, encode text through the configured runtime,
   write semantic delta/tombstone rows, resolve debt, and are called from
   `ii42_index_maintain_due(...)`. Smoke tests cover direct maintain, due-helper
   convergence, threshold due, failed encode safety, delete tombstones, and
   `VACUUM` safety.
27. Runtime-enabled builds expose `ii42_onnxruntime_cache_state()` and
   `ii42_onnxruntime_cache_clear()` for direct ONNX debug helpers. The A172
   smoke verifies first-query miss/load, second-query hit behavior, and
   multi-model LRU eviction for tiny ONNX fixtures.
28. A172c adds `ii42_runtime_service_status()` and
   `ii42_runtime_service_query_atoms(...)`. The temp-PostgreSQL smoke starts a
   cluster with `shared_preload_libraries = 'ii42'` and verifies that
   `ii42_model_query_text(...)` executes through the shared runtime worker.
29. `ii42.onnxruntime_session_cache_size` remains a direct-debug cache policy:
   `0` disables retained sessions for cold-load/debug tests, while positive
   values retain a bounded backend-local LRU. Product text query does not use
   backend-owned model sessions.

Next engineering work:

1. Keep M160A/M160B training and official gate work separate from product code.
2. Complete the deployable model checkout format for promoted ONNX inference:
   - final tokenizer/normalizer semantics;
   - model-specific runtime tensor semantics if they exceed
     `ii42_token_hash_v1`;
   - scoring/runtime ABI versioning for the nominated checkpoint.
3. Replace the limited A172 fixture execution path with promoted-model
   semantics:
   - final tokenizer/normalizer;
   - final output decoder;
   - model-specific diagnostics beyond the current limited contract.
4. Expand the A172c runtime service after the real model size and query
   concurrency are known:
   - request queue depth and worker-pool sizing;
   - memory accounting;
   - provider fallback from CUDA/CoreML packages to CPU;
   - load failure counters.
5. Extend the A190d text-table generation worker for production-scale corpora:
   - native runtime batch ABI and runtime call amortization;
   - external-scale worker scheduling policy beyond SQL job-level locking;
   - publish transaction with previous generation preserved on failure;
   - retention policy for staging atom tables and build artifacts after
     large-corpus operational testing.
6. Implement native semantic page storage after A200f:
   - move configured foreground semantic debt from SQL bridge into index-AM pages;
   - compact SQL overlay/debt into native index-AM storage after rebuild/publish
     finalization is proven;
   - add crash, WAL, VACUUM, and large-corpus latency tests.
7. Finalize promoted scoring artifact constants once the model line nominates a
   checkpoint:
   - learned BM25/SAE normalization constants;
   - query-level scale;
   - high-fanout atom policy;
   - source contribution diagnostics.
8. Package a real engineering model artifact once the training line nominates a
   candidate. Until then, keep using mock runtime and precomputed atom tables
   for PostgreSQL integration tests.
9. Run the official product gate after model nomination:
   - BM25, BM25+dense, BM25+SAE full-corpus quality matrix;
   - latency/postings/candidate/memory matrix;
   - hard-dataset collapse report;
   - reproducible manifest/checkpoint/build artifact.

Near-term recommended order:

1. Finish promoted-model tokenizer/output semantics on top of the A172b decode
   contract.
2. Add a native batch runtime ABI or external-scale controlled scheduler on top
   of the A190d job lock/batch-control path.
3. Replace the A200f SQL bridge/finalizer with native semantic page storage once
   the index-AM layout is frozen.
4. Fill A180b scoring artifact constants from the promoted model and verify
   benchmark-scorer parity.

## Open Questions

- Should the first generation live in an auxiliary table or be embedded into the
  index relation?
- Is ONNX Runtime acceptable as a release dependency for the first product
  skeleton?
- What is the first production latency target for text query -> top-k?
- Which model checkpoint should be packaged as the first engineering artifact if
  M160A is still moving?
- How much of the document-side generation build should be allowed to run inside
  PostgreSQL workers versus a controlled external/offline build tool?
