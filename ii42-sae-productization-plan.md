# II-42 SAE Productization Plan

Date: 2026-06-10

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
  runtime-service status/queue diagnostics, and tiny fixture ONNX execution
  through the runtime worker when ii42 is loaded with
  `shared_preload_libraries`. It does not yet execute a real promoted
  text-to-atoms model inside PostgreSQL.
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
- A173 shared runtime-service worker contract. Product `text -> atoms` paths
  require `shared_preload_libraries = 'ii42'`; ordinary backends do not own
  model sessions and call the runtime service instead. Concurrent callers now
  wait on a bounded shared request slot instead of failing with immediate
  busy-rejection errors, and status exposes queue wait/timeout counters. The
  A172 runtime-service smoke also records ONNX-backed semantic debt and proves
  direct semantic maintenance plus the automatic `ii42_index_maintain_due(...)`
  helper and committed `ii42_index_touch_maintenance()` worker wakeup advance
  through the shared runtime service. It also holds the per-index maintenance
  lock from another backend and proves direct semantic maintenance returns
  `maintenance_lock_busy` without touching the shared runtime or a backend-local
  ONNX session, then converges the same debt after the lock is released. The
  same lock-busy probe now covers the automatic path too: maintain-due emits no
  progress while the lock is held, touch wakeup stays non-blocking, and the
  background worker converges the same debt after the lock is released. It also
  proves `realtime` model-backed INSERT/UPDATE and configured mutable text query
  freshness guards fail before shared-runtime or backend-local ONNX work, and
  repeats both the DML fail-fast boundary and pending-debt text-query preflight
  boundary for the native semantic page index. It
  commits real eventual model-backed `INSERT`, indexed-text `UPDATE`, and
  `DELETE` plus `VACUUM` operations, proves a non-indexed update does not create
  semantic debt, mutable overlay rows, or shared-runtime model work, and proves
  the post-commit/post-VACUUM background worker materializes DML semantic deltas
  and tombstones without creating a backend-local ONNX session in the foreground
  backend. It also checks query semantics for those maintained DML rows: INSERT
  and indexed UPDATE are returned as delta hits, and the post-VACUUM DELETE
  tombstone suppresses the updated doc. The same probe verifies aborted
  model-backed DML leaves no heap row,
  semantic debt, or mutable overlay residue after rollback and does not send the
  aborted row to the shared runtime service. It also runs an
  independent `native_semantic_delta_maintenance=true` index through the same
  shared runtime service and verifies both explicit semantic-debt maintenance
  and automatic `ii42_index_try_maintain(...)` publish native semantic pages
  without generation-table delta rows, SQL overlay rows, or backend-local ONNX
  sessions, then verifies mutable text queries can see those native-page delta
  docs. The same fixture now runs real INSERT, indexed UPDATE, DELETE, and
  VACUUM against that native-route index, proving DML-driven native pages are
  query-visible and delete tombstones suppress the updated doc without falling
  back to generation-table or SQL-overlay semantic deltas;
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
- set-based `ii42_evidence_atom_build_generation_from_table(...)` builder for
  precomputed atom tables, replacing the old row-by-row/atom-loop bottleneck
  for the current product benchmark path;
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
- A200g native semantic index-AM primitives for durable semantic payload pages
  and opaque semantic debt log pages. The payload path can mirror compact
  EATMH002 semantic deltas into the index and serve validated fallback/native
  semantic queries; the debt-log path can store, validate, load, and clear
  native debt bytes with restart-crash coverage. SQL debt ledgers remain
  authoritative, but A210 now includes guarded empty-tail and append/merge
  direct native semantic apply paths plus C/SPI row preflight and batch
  debt-state resolution. These store compact payloads and native doc/tombstone
  maps without a generation-table semantic-delta row while keeping the SQL
  ledger authoritative;
- A210 shared-holder convergence for issue #18: shared-preload foreground text
  and field-aware queries avoid backend-local large delta rebuilds, uncovered hot
  debt wakes bounded maintenance, append-only lexical/text deltas and delete
  tombstones can be published as reusable shared generations, manual preload and
  auto-preload attempt eligible shared text/tombstone publication, full rebuild
  fold clears debt and retires old shared lexical/tombstone entries, and
  semantic overlay rows can be published into reusable generation-table compact
  payloads by maintenance, foreground touch, manual preload, and auto-preload.
  The shared-holder status surface now separates query-complete covered deltas
  from threshold-driven fold pressure, so hot queries and background compaction
  are visible as distinct states;
- A210 mutable DML lifecycle smoke now proves the ordinary PostgreSQL-facing
  eventual path across insert, non-indexed update, indexed update, delete,
  MVCC-visible query filtering, VACUUM-assisted delete accounting, and blocking
  maintenance convergence. This keeps lexical/TID freshness debt separate from
  semantic encode debt while proving that the index remains queryable before
  convergence and clean after explicit maintenance. The same smoke now also
  lets `ii42_index_maintain_due(...)` consume insert-origin and changed-update
  semantic encode debt rows and verifies the resulting delta overlay plus clean
  native debt-log mirror, while non-indexed updates do not create semantic
  debt. Foreground INSERT/changed-UPDATE encode debt and VACUUM-origin delete
  debt both have automatic maintenance convergence coverage without expanding
  semantic maintenance pressure for unrelated updates. The same fixture checks
  that eventual-mode INSERT, changed UPDATE, and non-indexed HOT-style UPDATE
  rows remain SQL-visible through the BM25/SRF path before semantic convergence,
  while deleted rows are already filtered by the SQL SRF path before VACUUM
  records semantic delete debt and stay hidden after tombstone convergence. The
  native path now also has rollback symmetry coverage: a transaction-local
  native INSERT records semantic debt while open, then rollback leaves no heap
  row, SQL debt, SQL overlay/generation bridge row, native debt-log counter
  drift, or shared-runtime maintenance work. The SQL ledger is the only
  foreground DML authority; native debt-log page sync is deferred to the
  post-commit/maintenance path because native page writes are not MVCC
  rollback-aware;
- Query SRF result TIDs now follow the same HOT/MVCC visibility boundary used
  by PostgreSQL index scans. The visibility helper returns the currently visible
  heap tuple TID for SQL-facing SRF results, so non-indexed HOT updates do not
  disappear from `JOIN table ON table.ctid = hit.ctid` result shapes;
- bounded `ii42.onnxruntime_session_cache_size` policy retained for direct
  ONNX debug helpers; product text query sessions are owned by the shared
  runtime worker;
- A173 runtime-service requirement smoke proves that an ONNX-backed product
  index without `shared_preload_libraries = 'ii42'` reports the shared runtime
  as unavailable and rejects string-first product search instead of falling
  back to backend-local model loading. The smoke also clears and checks the
  backend-local ONNX cache around that rejected product query, proving that the
  failure path does not silently instantiate a per-backend model session;
- manifest-driven ONNX Runtime input/output tensor names through
  `runtime_io`;
- top-level model deployment readiness summary for atom/text query paths;
- precomputed atom-table generation build planning diagnostics;
- deterministic mock `ii42_model_query_text(...)` path;
- Python/C/PostgreSQL parity suite for direct bytea, resident by-id, product
  atom wrapper, and mock text wrapper query paths.
- product-path benchmark harness
  `scripts/benchmark_ii42_product_path.py` for synthetic and JSONL corpora,
  including BM25, field-aware BM25, runtime-backed SAE fixture query,
  concurrency, EXPLAIN, cold/warm latency, relation sizes, runtime queue
  counters, and generation build timing.

Not implemented yet:

- production tokenizer/normalizer semantics beyond the limited
  `ii42_token_hash_v1` engineering contract;
- ONNX cache memory accounting and final sizing for promoted model artifacts;
- production-scale generation worker scheduling beyond SQL batch-control wrappers
  for large corpora;
- promoted-model tokenizer/output decoding beyond the current tiny fixture and
  deterministic mock contracts;
- native mutable query/fold integration is still SQL-led for some control-plane
  steps, but the main native lifecycle is now closed: bounded native semantic
  debt batches can be encoded into native payload pages, delete/replace
  visibility is stored in first-class native tombstone pages, foreground native
  queries suppress those identities, and a converged native semantic tail can be
  folded into the active base generation without scanning the heap. Fold apply
  clears the consumed native payload/tombstone/debt-log segments and deletes the
  corresponding SQL overlay/debt rows. Remaining work is implementation
  hardening and optimization: the native append/merge and tail-fold surfaces now
  expose `native_execution_profile` diagnostics that explicitly identify the
  current PL/pgSQL native-page route, append/merge payload builder route, tail-fold
  payload builder route, payload rows/bytes, and the next C/index-AM migration
  step. Append/merge publication now stores the rebuilt semantic delta and
  tombstone segment through one C native tail-store primitive, and append/merge
  payload construction now uses a deterministic SQL CTE plus C EATMH002 compact
  generation-builder bridge instead of PL/pgSQL temp tables. Tail-fold payload
  construction uses the matching SQL CTE plus C EATMH001 generation-builder
  bridge and now reads native delta/tombstone input through one C tail-payload
  bundle load. Direct native page apply now also resolves consumed SQL debt rows
  through a C/SPI batch updater instead of PL/pgSQL per-row loops. The remaining
  migration is direct semantic posting ingestion, query-time encoder
  invocation/failure accounting, and base/native/tombstone fold merge execution
  in C/index-AM code; finish
  native C storage migration and tune production memory/latency behavior.
  Shared-resident EATMH001 folded active bases now return document ids directly
  from resident bytes without forcing backend cache parsing.
  Native tail fold plan/apply also emit and persist
  `A210.native_tail_fold_manifest.v1`, which binds the base generation, native
  tail, tombstone source, debt-log snapshot, and folded payload hashes. That
  manifest is the current no-regression contract for the remaining C fold-builder
  migration.
  Base-generation replacement now clears native semantic delta, debt-log, and
  tombstone tail segments through one C maintenance primitive, so fold cleanup no
  longer performs separate SQL-visible clear calls for each segment.
  Native semantic tail folds now also require the native debt-log snapshot to be
  consistent with the authoritative SQL ledger before folding semantic delta and
  tombstone pages into the active base generation.
  Counter-only, stale, corrupt, or incomplete delta states still fall back to
  the heap-backed online rebuild path, with a machine-readable blocker reason;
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
| Built-in encoder runtime | Partial | ONNX Runtime CPU is the selected first runtime; A172b exposes tokenizer/output/batch decode contracts and A173 routes product text encoding through a bounded shared runtime worker, while promoted-model tokenizer semantics remain pending |
| Document generation build | Partial | Low-level EATMH builder, set-based precomputed-atom table builder, row-by-row runtime text builder, job-visible text runner, and A190d chunk/batch-control runner exist; native batch ABI and external-scale scheduler remain pending |
| Query-time text-to-atoms | Partial | `ii42_model_search(...)` is the current product-facing wrapper over `ii42_model_query_text(...)`; deterministic mock fixtures work without runtime service, and ONNX text encoding requires the A172c shared runtime worker |
| Unified BM25+SAE scoring | Partial | `bm25sae_v1` contract and A180b scoring-config extraction exist; learned constants remain model-artifact data rather than SQL code |
| Read-only generation storage | Usable | Product helpers publish/delete model-backed generations from `bytea`, server-local files, and precomputed atom tables |
| Main index integration | Open | Wire model-backed generations into `CREATE INDEX USING ii42` instead of sidecar-only calls |
| Cache and preload | Partial | Extend shared generation cache/preload policy to model and SAE generation payloads |
| Maintenance model | A200f/A210 bridge implemented; A200g native semantic payload and debt-log page primitives added; A210 native semantic tombstone page primitive added; native semantic debt counter mirror added; payload-complete lightweight fold execution added; guarded empty-tail native semantic direct apply added; native append/merge apply handles encode/delete/replace batches with native tombstone pages; append/merge publication now uses a combined C native tail-store primitive for semantic delta plus tombstone segments; append/merge payload construction uses a SQL CTE plus C EATMH002 compact generation-builder bridge; converged native semantic tails can now fold into the active base generation through a SQL CTE plus C EATMH001 generation-builder bridge; shared-resident EATMH001 folded active bases now return document ids without backend cache parsing | Follow `ii42-mutable-hybrid-index-plan.md`: contract/status plus base+delta+tombstone SQL overlay query, configured overlay/debt/threshold reloptions, SQL semantic debt ledger, semantic maintenance plan, direct debt maintain, due-helper integration, C worker semantic-only fallback, configured foreground debt bridge, shared-preload text-delta worker wakeup/offload counters, append-only shared text-delta mini-index publication/attach, shared tombstone negative generation attach, reusable semantic delta generation publish/query bridge, native-only semantic delta page publication, native semantic debt log store/load/status/validate/clear, native semantic tombstone store/load/status/validate/clear, stale native debt-log repair before shared semantic maintenance consumption, manual preload and auto-preload lexical/tombstone/semantic delta publication for resident hot bases, full rebuild fold/retire smoke, retired-generation finalizer, native semantic payload page store/load/status/clear, semantic-publish mirroring into native pages, native semantic debt counter mirror/status sync, lifecycle counter resync on generation upsert/delete/finalize, combined C native-tail clear for semantic delta/debt-log/tombstone segments, combined C native-tail store for semantic delta/tombstone publication, native debt-log consistency gating before native semantic tail fold, native tail reuse/truncation after shrink/clear, finalize-time orphan native tail cleanup, fallback native semantic query, semantic query-source diagnostics, explicit SQL-ledger vs native-counter-mirror vs native-payload-mirror vs native-debt-log vs native-tombstone vs native-ingestion status fields, lightweight fold execution-ready/blocker diagnostics, payload-complete lightweight fold execution, empty-tail native semantic apply, native append/merge apply, native execution profiles for append/merge and tail-fold routes, foreground native tombstone suppression, semantic native-tail fold into active base generation, CTE/C-builder append/merge and tail-fold payload construction, and shared-resident folded doc-id query support exist; next step is C-level semantic posting ingestion plus base/native/tombstone fold merge optimization and production-scale memory/latency hardening |
| Regression tests | Usable | A150/A160 smoke and parity suite cover registry, manifest failures, metadata round-trip, table status, publish helpers, direct/resident/product/text parity, and installcheck |
| Benchmark gate | Partial | Product-path synthetic/JSONL harness exists for BM25/field-aware BM25/SAE fixture latency, generation timing, queue behavior, sizes, and EXPLAIN; official full-corpus quality/cost gate remains open |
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
  WAL-backed relation, compaction, priority, and failure-safety diagnostics.
  Its `maintenance_priority` object explicitly reports whether the current
  maintenance pressure is shared-resident repair and whether the C worker
  comparator and SQL due helper are expected to use the same ordering;
- `ii42_model_semantic_debt_maintain(...)` provides the A200e worker-facing
  debt processor, derives batch size from the index plan when omitted, and
  `ii42_index_maintain_due(...)` now prioritizes shared-resident semantic
  republish pressure ahead of ordinary stale lexical catch-up, then orders
  urgent semantic pressure, stale lexical debt, and hot shared-holder work. The
  due helper filters out indexes with no lexical or semantic pressure before
  attempting work, then attempts semantic debt after lexical maintenance does
  not emit useful work;
- the C `ii42_index_try_maintain(...)` path also attempts the same bounded
  semantic debt bridge before falling through to online/full base maintenance.
  Semantic-only debt can therefore converge through the normal worker path with
  `reason=semantic_delta`, avoiding a base rebuild for a reusable semantic delta
  publish;
- C background candidate discovery now probes
  `ii42_model_semantic_maintenance_plan(...)` for model-backed indexes that have
  configured semantic overlay/debt tables, so semantic-only debt participates in
  the same hot/stale/debt priority queue as lexical delta work;
- `ii42_index_touch_maintenance()` exposes the same non-blocking foreground
  touch path used by text-delta offload. Mutable semantic queries call it before
  a local semantic-delta fallback when no current materialized semantic delta
  generation is available, but a SQL touch inside an active transaction only
  records a pending background wakeup. The worker is launched after commit so it
  cannot observe newly appended native index pages before the authoritative SQL
  overlay/debt rows are visible; later pooled backends can then attach the
  reusable generation instead of rebuilding it independently;
- manual/auto preload also attempts semantic delta publish/delete and shared
  republish as a best-effort bridge. A semantic bridge error is visible in
  preload diagnostics but does not abort base/text/tombstone preload,
  preserving the shared-holder hot path for lexical indexes and partially
  configured model-backed indexes. Auto-preload candidate ordering now promotes
  `shared_resident_publish_due` and other semantic maintenance pressure within
  the same `auto_preload` priority before falling back to relation size.
  Manual preload and shared-delta maintenance now also report text-delta and
  tombstone-delta publication separately, making it clear whether append and
  delete tails are both resident in the shared holder;
- `ii42_generation_cache_state_json(...)` exposes the cache/debt/shared-holder
  view as structured JSON, including shared delta/tombstone entry counts and
  foreground offload wakeups, so scheduler automation can avoid fragile parsing
  of `ii42_generation_cache_state(...)`;
- `ii42_model_mutable_maintenance_status(...)` exposes
  `shared_holder_readiness`, a compact operator/scheduler view that reports
  whether the base generation is ready, whether the semantic delta generation is
  current, whether publish is due, whether lexical/tombstone covered deltas are
  query-complete or fold-due, whether shared-resident repair is the active
  priority, whether the C/SQL maintenance ordering is aligned, and whether
  backend-local semantic delta rebuilds are avoided;
- the C background worker, explicit try-maintain helper, and SQL due helper use
  the same semantic maintenance contract. The C candidate comparator and SQL
  due helper both rank shared-resident semantic republish before ordinary
  lexical catch-up, preserving one scheduler for semantic-only debt and
  restart/eviction repair;
- `semantic_overlay_table`, `semantic_debt_table`,
  `semantic_maintenance_max_rows`, `auto_rebuild_semantic_pending_docs`, and
  `auto_rebuild_semantic_delta_bytes` index reloptions bind a model-backed index
  to its mutable overlay/debt relations and threshold policy;
- `ii42_model_mutable_query_atoms(...)` and
  `ii42_model_mutable_query_text(...)` query immutable base generation plus
  overlay through one model-backed ranking surface;
- `ii42_sae_generation_cache_state()` exposes parsed generation `loads`,
  `revision_checks`, `stale_reloads`, `serialized_bytes`,
  `query_resident_bytes`, `metadata_bytes`, and `shared_resident`. A150/A210
  smoke now verifies that reusable materialized semantic deltas avoid per-query
  delta payload rebuilds and avoid copying SQL overlay delta rows into backend
  temp storage until a shared-resident or explicit local fallback path needs
  them; tombstone rows are likewise copied only when the overlay signature shows
  delete debt. Shared-resident materialized semantic delta queries score from
  the shared generation first and only map returned doc ordinals back to overlay
  identities, so the foreground backend does not copy full delta atom arrays.
  Unpublished or shared-holder-miss foreground reads use lightweight overlay
  row counters, not full posting/byte status, and skip the full atom-array
  signature until a matching materialized semantic delta could actually be
  queried.
  Shared-holder readiness separates semantic freshness from backend-local work:
  `semantic_delta_query_complete=false` can coexist with
  `semantic_delta_foreground_offload_active=true` and
  `avoids_backend_local_semantic_delta_rebuild=true`. That state means the hot
  holder is intentionally serving an eventual base+tombstone read and waking
  maintenance, rather than letting each backend build a private semantic delta.
  The smoke opens multiple fresh backend connections in this resident-miss
  state and verifies that none builds a backend-local semantic delta cache or
  temp delta table, fixing the connection-pool amplification risk called out by
  issue #18.
  The semantic delta status probe itself is counts-first: it computes the full
  atom-array overlay signature only when an existing materialized semantic
  delta needs an exact currentness comparison. Unpublished deltas and empty
  overlays expose a lightweight incomplete signature with
  `signature_skipped_reason`, keeping scheduler/status polling cheap.
  Aggregate mutable maintenance and compaction status reuse
  `ii42_model_semantic_maintenance_plan(...)` sub-status instead of rescanning
  debt, overlay, and semantic delta state separately, so observability does not
  reintroduce per-backend overlay/signature work.
  The same due/worker path now owns semantic delta cleanup: once overlay delta
  rows disappear, `semantic_delta_generation_delete_due` removes the stale
  materialized generation and retires its shared-resident entry. The
  generation-specific shared-resident probe returns `false` for a deleted
  generation row, which keeps lifecycle checks idempotent after cleanup.
  Failed semantic delta publication preserves the previous valid materialized
  generation: the A210 smoke injects a corrupt overlay row, verifies publish
  failure does not delete or replace the current compact semantic delta, then
  removes the bad row and republishes the valid shared-resident generation.
  In shared-preload deployments, compact `EATMH002`
  generation bytes can now be published into the shared arena and attached by
  `(generation_table, generation_id, revision, payload_kind)`. The parsed
  cache remains the fallback and diagnostics surface, but by-id evidence-atom
  queries can now traverse compact resident bytes directly without rebuilding
  backend-local arrays;
- generic generation-table resident bytes now use a conservative shared-arena
  pressure policy. If publishing a new semantic/evidence blob would fail only
  because old unreferenced generic blobs occupy the arena, the publisher may
  evict those generic blobs from any generation table in the current database
  and retry. This policy does not evict BM25 base/text-delta/tombstone entries,
  and durable generation-table rows remain authoritative, so eviction only
  drops a republishable shared-memory copy;
- relation-backed BM25 generations have priority over optional generic model
  blob cache entries under shared-arena pressure. A BM25 base/text-delta or
  tombstone preload may evict unreferenced generic blobs before giving up, so
  hot shared-preload indexes do not lose residency merely because model/evidence
  blobs were cached earlier;
- generation-cache diagnostics expose generic blob pressure separately through
  `shared_preload.generic_blob_entries`,
  `shared_preload.generic_blob_ready_entries`,
  `shared_preload.generic_blob_refcounted_entries`,
  `shared_preload.generic_blob_bytes`, and
  `shared_preload.generic_blob_unref_bytes`;
- the built-in C worker and `ii42_index_maintain_due(...)` now carry the same
  shared-holder convergence priority signals: semantic shared-resident repair,
  lexical delta publish due, tombstone delta publish due, and covered-delta
  fold due. Cheap shared-delta publication is no longer treated as generic
  stale/debt catch-up, which keeps hot resident generations useful before the
  system falls back to full catch-up. Lexical/tombstone publish-due is only
  raised when the base generation is already shared-holder resident, so cold
  eventual indexes do not consume worker slots merely because they have small
  pending debt;
- generation-cache diagnostics now separate foreground shared-holder offload
  from backend-local delta materialization through
  `maintenance.foreground_delta_offload_wakeups` and
  `maintenance.foreground_delta_local_builds`. This lets operators verify that
  connection-pooled hot indexes are staying on shared holder paths instead of
  privately rebuilding text delta overlays in each backend;
- A172's temp PostgreSQL smoke now includes the connection-pool field-aware text
  path: a backend with a shared-resident base but unpublished append debt returns
  a base-only eventual result without increasing local-build counters, and the
  fresh row becomes visible only after maintenance publishes the shared text
  delta. This keeps issue #18's "do not build backend-local deltas just because a
  pooled backend missed the first publish" behavior covered by regression tests;
- maintenance launch diagnostics now also expose
  `maintenance.pending_maintenance_worker_launches`, and model-backed
  `shared_holder_readiness` mirrors it. Dynamic touch wakeups reserve worker
  capacity in shared memory before registering a background worker, release the
  reservation on registration failure, slot claim, slot miss, or early worker
  exit, and keep the shared-preload smoke checking both the legacy and
  structured status surfaces. Transactional touch wakeups are explicitly
  commit-deferred: A172 now verifies that `ii42_index_touch_maintenance()` returns
  `mode=background_wakeup_deferred` inside an open transaction and that the
  shared runtime service cannot consume the corresponding semantic debt until
  after commit;
- `ii42_sae_generation_publish_shared(...)` is the explicit maintenance/operator
  hook for moving a compact generation-table row into the shared holder before
  a pooled backend query sees it. A210 semantic delta publish uses this hook
  after upsert, so shared-holder deployments do not need a first-query
  backend-local parse just to seed shared memory;
- `ii42_sae_generation_shared_resident(...)` is the matching readiness probe:
  it attaches and immediately releases a generation-table payload from the
  shared holder without parsing it. `ii42_model_mutable_semantic_delta_status`
  exposes `shared_resident_holder_available`, `shared_resident_current`, and
  `shared_resident_publish_due`, keeping materialized-generation state
  separate from shared-holder residency. Generation-table status/list helpers
  read the upserted `generation_bytes` metadata instead of detoasting the
  durable generation bytea just to report size. If a compact semantic delta remains
  current in the durable generation table but is absent from shared memory after
  restart or eviction, preload/auto-preload and maintenance can call
  `ii42_model_mutable_semantic_delta_publish_shared(...)` to republish that row
  without rebuilding it. Shared-resident repair is only due after the
  corresponding ii42 base index is already shared-holder resident, so cold
  model-backed indexes do not steal shared arena capacity or worker priority;
- `ii42_unified_payload_query_by_id(...)` now follows the same generation-table
  shared-resident policy for UBMX `block_max` payloads. If a unified payload has
  already been published into the holder, by-id queries attach those resident
  bytes before falling back to the durable generation-table row. This keeps the
  experimental unified BM25+SAE payload path aligned with the A210 shared
  holder contract while the deeper direct-resident UBMX traversal remains a
  later optimization;
- `ii42_evidence_atom_build_compact_generation(...)` and
  `ii42_evidence_atom_build_compact_generation_from_table(...)` build
  `EATMH002` compact generations. They keep the same query contract but remove
  variable-length doc/atom metadata from the payload, making the hot evidence
  arrays a cleaner target for shared-memory residency and reducing backend
  parse/cache pressure for materialized semantic deltas. A210 semantic delta
  publish and foreground fallback paths now use `EATMH002` compact payloads by
  default;
- the future native resident payload should be generation-table keyed rather
  than forced through the BM25 relation/metapage shared-preload identity. The
  required key is `(database_oid, generation_table_oid, generation_id,
  revision, payload_kind)`. A210 implements this as a leased shared raw-byte
  view over validated `EATMH002` bytes with a backend-local fallback when
  shared memory is not available. By-id evidence-atom queries now use a direct
  offset-based resident query view over those bytes;
- mutable atom/text query helpers expose
  `allow_local_semantic_delta_fallback`. The default `NULL` value is now the
  production policy: a C-level `ii42_index_shared_preload_resident(index)` probe
  checks whether the shared holder is resident without constructing the full
  text diagnostics string. If resident, foreground queries avoid backend-local
  semantic delta rebuilds and wake maintenance instead; standalone/debug paths
  retain immediate correctness-preserving overlay visibility. Explicit
  `true`/`false` remains available for controlled tests;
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
   `ii42_model_mutable_overlay_signature(...)`,
   `ii42_model_mutable_semantic_delta_generation_id(...)`,
   `ii42_model_mutable_semantic_delta_publish(...)`,
   `ii42_model_mutable_semantic_delta_status(...)`,
   `ii42_index_touch_maintenance()`,
   `ii42_model_mutable_query_atoms(...)`, and
   `ii42_model_mutable_query_text(...)` provide the A200b base+delta+tombstone
   overlay prototype. Smoke tests cover base-only query, delta insertion,
   base replacement merge, tombstone skip, materialized semantic delta
   generation publish/status/reuse, and text-query parity.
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
   write semantic delta/tombstone rows, publish a reusable semantic delta
   generation when useful, resolve debt, and are called from both
   `ii42_index_try_maintain(...)` and `ii42_index_maintain_due(...)`. Smoke
   tests cover direct maintain, C try-maintain convergence, due-helper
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
30. A172d/A173 hardens the shared runtime service path:
   - ONNX runtime results are copied out of transaction-local memory before the
     worker commits, preventing a regression where the query path could read
     freed memory after `CommitTransactionCommand()`;
   - concurrent product text queries wait on a bounded shared request slot
     instead of returning immediate `busy` failures;
   - `ii42_runtime_service_status()` now reports `api_version = A173`,
     `queue_waits`, `queue_timeouts`, `queue_total_wait_ms`, and
     `queue_max_wait_ms`;
   - temp-PostgreSQL smoke now runs repeated plus concurrent text queries and
     asserts zero busy rejections;
   - the privilege boundary is explicit: direct
     `ii42_runtime_service_query_atoms(model_path, text)` calls remain
     superuser-only, while `ii42_model_encode_text(...)` is the controlled
     security-definer product seam for granted ordinary SQL roles querying a
     superuser-owned ONNX-backed model index. The privilege smoke also rejects
     an ordinary-owned index with a `model_path` reloption before model
     execution.
31. A174/A176 adds `scripts/benchmark_ii42_product_path.py`, a product-path
   benchmark harness that starts a temporary ii42-enabled PostgreSQL cluster,
   builds BM25/field-aware BM25 indexes, optionally loads JSONL corpora, builds
   a tiny model-backed SAE generation, records EXPLAIN output, measures
   cold/warm latency, and verifies concurrent runtime-service queries.
32. The precomputed atom-table builder
   `ii42_evidence_atom_build_generation_from_table(...)` is now set-based for
   the benchmark/product skeleton path. In local validation, 10k synthetic SAE
   docs dropped from about 51.8 seconds to about 0.29 seconds for generation
   build/publish.
33. A172d-A176 local benchmark evidence:
   - 250k BM25 docs + 10k SAE fixture docs: BM25 body index build about 6.0s,
     field-aware BM25 index build about 9.7s, SAE generation about 0.29s,
     SAE query p50 about 4.6ms and p95 about 7.6ms;
   - runtime concurrency smoke on that run had `busy_rejections = 0`,
     `queue_timeouts = 0`, and bounded queue wait counters;
   - 1M BM25-only synthetic docs: body index build about 25.3s, field-aware
     build about 40.9s, warm body-query p50 about 2-4ms depending on query,
     with cold first-query outliers recorded separately in the JSON output.
34. A210 makes the semantic delta bridge observable:
   `ii42_sae_generation_cache_state()` reports parsed generation
   `loads`, `revision_checks`, `stale_reloads`, `serialized_bytes`,
   `query_resident_bytes`, `metadata_bytes`, and `shared_resident`; mutable
   semantic smoke coverage checks first-load and second-query hit behavior for
   the materialized semantic delta generation. Compact `EATMH002` by-id
   evidence queries can now traverse shared resident bytes directly, while the
   parsed cache remains the fallback and diagnostic surface. The byte split
   separates the hot traversal target from metadata/query-fixture memory so the
   next native layout can be scoped precisely.
35. A210 adds automatic foreground policy for mutable semantic queries:
   `allow_local_semantic_delta_fallback = NULL` checks
   the C-level `ii42_index_shared_preload_resident(index)` helper.
   Shared-holder reads stay agile by returning base+tombstone eventual results
   and waking maintenance instead of materializing a semantic delta payload
   or copying semantic delta rows inside the querying backend;
   standalone/debug paths keep the local fallback.
   Smoke tests cover both the non-shared false result and a shared-preload
   resident true result.
36. A210 shared-preload smoke now covers semantic restart repair: it publishes
   a compact semantic delta, restarts the temporary PostgreSQL cluster so the
   durable generation remains current while shared memory is empty, verifies
   `semantic_delta_shared_resident_publish_due`, and confirms both manual
   preload and `ii42_model_semantic_debt_maintain(...)` can republish the
   existing generation through
   `ii42_model_mutable_semantic_delta_publish_shared(...)` without rebuilding
   the generation row.
37. A210 generation-table shared residency now retires resident bytes on
   `ii42_sae_generation_upsert(...)` and `ii42_sae_generation_delete(...)`.
   The shared-preload smoke verifies that compact evidence generation entries
   disappear from the shared registry after upsert/delete, preventing stale
   revision bytes from occupying the hot holder after durable generation rows
   are replaced or removed.
38. A210 aligns the built-in C worker comparator with the SQL maintain-due
   helper for shared-holder convergence. The worker candidate now records
   lexical delta publish due, tombstone delta publish due, and covered-delta
   fold due in addition to semantic shared-resident repair, so internal
   timer/touch maintenance does not let cheap shared-delta publication sit
   behind ordinary stale/hot/debt work.
39. A210 adds a foreground local-build counter next to the existing offload
   counter. Smoke tests now prove that shared-holder resident counter-only
   debt increments offload wakeups without increasing local delta builds.
40. A210 throttles dynamic maintenance-worker launch bursts with shared-memory
   pending launch reservations. Touch wakeups still stay non-blocking, but a
   connection pool cannot register more workers than the shared maintenance
   limit while newly launched workers are still initializing. The reservation
   is released on worker slot claim, worker slot miss, registration failure, or
   early worker exit, and both generation-cache JSON and model-backed status
   expose the pending launch count for operators.
41. A210 extends the generation-table shared-resident attach path to the
   experimental UBMX unified payload by-id query. The research smoke publishes a
   `block_max` generation when a holder is available, probes residency, and
   keeps by-id ranking parity with the direct payload path.
42. A210 aligns C background due detection with the SQL maintain-due contract
   for manually warmed and query-warmed shared-holder entries. Hot uncovered
   lexical/tombstone debt is keyed by actual shared base residency, not by
   `auto_preload` priority: `auto_preload` remains a proactive warmup hint, but
   it does not suppress convergence for an already resident hot holder entry.
   The shared-preload smoke covers this `auto_preload = 0` convergence path on a
   normal shared cache while preserving the constrained 1 MiB generic-eviction
   pressure path.
43. A210 applies the same hot-index rule to semantic shared-resident repair:
   a materialized semantic delta can be current in the durable generation table
   without being shared-publish due until the related ii42 base generation is
   actually shared-holder resident. Automatic semantic publish now only attempts
   shared-resident publication for hot base indexes, while explicit durable
   materialization still works for cold indexes. The shared-preload smoke covers
   both sides: cold semantic deltas stay durable-only and out of
   `ii42_index_maintain_due(...)`, while hot resident semantic misses still
   outrank a competing stale lexical index and republish without rebuilding.
44. A210 strengthens the field-aware shared-holder smoke for issue #18 drift:
   after an `auto_preload = 0` resident field-aware index records uncovered
   foreground debt, the test now requires either `ii42_index_maintain_due(...)`
   to select that index or the dynamic worker to have already converged the
   debt. This guards the exact production failure shape: a hot shared holder
   must not wait for proactive preload priority before publishing or folding
   foreground delta debt.
45. A210 extends publish-on-load behavior to `block_max` and UBMX
   generation-table payloads. If a compact row is first loaded from durable
   storage while the shared holder is available, the backend publishes the
   serialized generation bytes into shared memory after successful parse. Later
   pooled backends can attach those bytes directly instead of independently
   fetching and parsing the generation row. The block-max and unified payload
   smokes now run both no-holder and shared-holder modes and verify automatic
   shared-resident publish for autoloaded rows. Explicit shared publish also
   validates payload-kind magic before admitting bytes to the holder, so corrupt
   or wrong-format rows cannot poison the resident generation cache.
46. A210 closes the raw complex-query delta/tombstone gap for scalar text and
   varchar indexes. Phrase/boolean raw queries now reuse the existing raw
   verifier against a shared text-delta mini-index, suppress recursive delta
   merging inside that nested verifier, merge the offset delta hits back into
   the base result state, and apply the shared tombstone delta before returning
   top-k. Hot shared-holder queries still offload when delta debt is not yet
   published, avoiding connection-pool-wide backend-local rebuilds. The
   shared-preload smoke proves both sides with `"shared fresh"` and
   `"shared doomed"` phrase queries.
47. A210 keeps low-memory full-fold maintenance on the shared-holder path.
   Standard in-memory rebuilds already publish the just-built `ii42_index`
   directly into the shared holder. Compact and spill rebuilds now publish from
   the serialized replacement bytes they already produced, so a large hot index
   does not require the next pooled backend to cold-read and parse the folded
   base from disk. The shared-preload smoke forces a spill rebuild with a low
   maintenance memory budget and requires `shared_preload_published=true` plus
   a resident base after the fold.
48. A210 fixes the `weight_mask` shared-holder exception. A mask is scoped to
   the leased base generation's doc ids, so masked queries still cannot merge
   fresh write-delta docs without inventing weights outside the mask. They now
   still attach/apply shared tombstone layers and wake maintenance for pending
   writes instead of returning before the shared-holder path. The smoke covers
   masked token and raw phrase queries in a covered text+tombstone state.
49. A210 aligns the built-in C maintenance worker with the SQL due helper on
   `auto_preload` priority. Shared-resident repair, lexical/tombstone publish,
   covered fold, urgent/stale/hot state still come first; after that both paths
   prefer indexes with proactive preload intent before falling through to
   semantic delta publish/delete, record/byte debt, and exact preload priority.
   This prevents the timer/touch worker from drifting away from external
   schedulers when multiple hot indexes are due at once.
50. A210 now has explicit covered-delta fold regression coverage. A resident
   shared lexical delta is first verified to be query-complete and not selected
   by `ii42_index_maintain_due(...)` while below fold thresholds. The same
   state is then made threshold-due, selected by the SQL due helper, folded by
   maintenance, and verified to clear pending write and delta-record debt. This
   guards the convergence side of the shared-holder contract: reusable deltas
   keep pooled queries fast, but they still fold when policy says the tail
   should be absorbed into a clean base.
51. A210 keeps global maintenance candidate scans cheap for pure lexical
   indexes. `ii42_index_maintain_due(...)` and the auto-preload candidate query
   now check semantic bridge reloptions before calling
   `ii42_model_semantic_maintenance_plan(...)`; unconfigured BM25/field-aware
   indexes stay on lexical shared-holder debt paths and do not pay semantic
   JSON/status planning cost. The smoke covers a pure field-aware lexical index
   maintained through `ii42_index_maintain_due(10)`, which would previously
   risk falling into semantic debt maintenance after the lexical step.
52. A210 applies the same semantic-bridge gate to operator status.
   `ii42_model_mutable_maintenance_status(...)` now reports a lightweight
   `semantic_bridge_unconfigured` maintenance plan for pure lexical indexes
   instead of calling the full semantic plan. This keeps dashboards and
   scheduler probes aligned with the cheap query/worker path: BM25-only hot
   indexes expose shared-holder lexical readiness without paying model-backed
   overlay/debt status cost.
53. A210 also keeps pure lexical status off the model deployment path. When an
   index has neither model nor generation reloptions, mutable maintenance
   status returns lightweight unconfigured deployment/runtime/scoring objects
   instead of calling model deployment status. Model-backed indexes still use
   the full A150/A170/A180 readiness checks, but BM25-only shared-holder
   dashboards stay cheap and do not parse model checkout state they cannot use.
54. A210 gates the C semantic-debt maintain helper itself. Even if future code
   calls the helper directly instead of going through the SQL due-helper or
   global candidate scanner, pure BM25/field-aware/id indexes return before
   `SPI_connect()` and never enter semantic bridge maintenance unless the
   semantic overlay/debt reloptions are configured.
55. A210 keeps auto-preload semantic ordering hot-index scoped. The timer
   candidate scan now checks whether a semantic index base is already
   shared-holder resident before computing the semantic maintenance plan used
   only for candidate ordering. Cold auto-preload indexes still warm normally,
   but they no longer pay semantic overlay/debt planning cost before the base
   holder is useful.
56. A210 makes auto-preload semantic publication hot-holder-only. A single-index
   auto-preload attempt now publishes lexical/tombstone and semantic reusable
   deltas only after the base generation is confirmed resident in shared memory.
   If base preloading is skipped or not yet resident, the worker does not spend
   that cycle materializing a semantic generation that foreground backends
   cannot reuse through the holder.
57. A210 also gates explicit semantic shared publication with the same
   hot-holder rule. `ii42_model_mutable_semantic_delta_publish_shared(...)`
   now refuses to publish a current durable semantic delta into shared memory
   when the base model generation is not already shared-resident. Low-level
   generation-table debug APIs remain explicit, but the mutable semantic bridge
   cannot bypass product hot-index policy.
58. A210 keeps the C try-maintain semantic helper off pure lexical indexes.
   `ii42_index_try_maintain(...)` now returns before `SPI_connect()` when the
   index lacks the semantic overlay/debt reloptions, matching the SQL due helper
   and the C semantic publish helper. Hot BM25, field-aware, and id/atom
   indexes still get shared-holder lexical/tombstone convergence without paying
   model-backed semantic planning cost.
59. A210 closes the issue #18 standby delta/tombstone replay check. The
   shared-preload standby smoke now takes a base backup from a primary with a
   resident base, an append-only text delta, and a delete tombstone; the standby
   publishes shared text/tombstone generations from replicated index pages,
   serves the fresh delta row, suppresses the tombstoned row, and still reports
   all maintenance entrypoints as `reason=recovery`. This verifies that standby
   readers can benefit from shared base+delta residency without running
   primary-side rebuild work.
60. A200g introduces native semantic delta page storage inside the ii42 index
   relation. The first slice adds metapage semantic segment fields, a dedicated
   `II42_AM_PAGE_SEMANTIC_DELTA` page kind, SQL-visible
   `ii42_index_native_semantic_delta_status/store/load/clear(...)`, restart
   persistence, immediate-stop store/shrink/clear crash recovery smoke coverage,
   `VACUUM (INDEX_CLEANUP ON)` preservation coverage, full-refresh and
   `REINDEX INDEX` clearing, and `ii42_generation_cache_state(...)` native
   semantic counters.
   A210 semantic delta publish now mirrors compact EATMH002 delta bytes into
   those native pages as a self-describing native bundle with payload bytes plus
   base generation / overlay-signature metadata,
   and delete/no-delta maintenance clears the native pointer. The native page
   writer also reuses the previous semantic segment when a non-blocking fence
   proves it is safe, and truncates the unused tail after shrink or clear.
   Mutable semantic queries can read the native payload when local fallback is
   allowed, when the shared resident path is not active, or when a hot
   shared-preload index explicitly sets
   `allow_native_semantic_hot_fallback = true`. The hot shared-preload default
   still avoids backend-local semantic parses and prefers base eventual reads
   plus worker wakeup until shared resident semantic delta is available, except
   when the generation-table materialization is no longer current and the
   native bundle can prove currentness by itself. Generation-table currentness
   now requires the compact semantic payload bytea to pass the same
   `ii42_evidence_atom_validate(...)` parser check used for native payloads, so
   a metadata-current but corrupt generation-table row no longer blocks a valid
   native mirror from serving the foreground semantic delta. In that native-only
   current case, native pages become the default semantic source because they
   are the only durable current materialization, and maintenance no longer
   reports shared-resident publish due because there is no current
   generation-table row to publish.
   `ii42_index_native_semantic_delta_validate(...)` checks the native metapage
   and payload-page headers; status/query fallback requires that validation to
   pass before treating native pages as query-eligible. Native bundle metadata is
   also decoded defensively and checked against the live overlay signature, so
   native pages can prove currentness even if the generation-table semantic
   delta row is missing. The native bundle now records a SHA-256 digest of the
   embedded payload, and the embedded EATMH payload is parser-validated before
   native pages become query-eligible. A malformed native bundle, checksum
   mismatch, or invalid embedded payload is no longer allowed to break
   status/query inspection; it is surfaced as invalid native mirror debt with
   `native_semantic_bundle_valid = false`,
   `native_semantic_payload_checksum_valid = false`, or
   `native_semantic_payload_valid = false`, then repaired by the same semantic
   publish path when the generation-table materialization is current.
   `ii42_model_mutable_maintenance_status(...)` now exposes the same native
   mirror health as `native_semantic_lifecycle`, so workers and operators can
   see page, bundle, checksum, payload, query-eligibility, and repair/clear
   state without parsing the raw semantic-delta status object.
   `ii42_generation_cache_state(...)` and
   `ii42_generation_cache_state_json(...)` now expose native semantic
   present/valid/reason/page-count diagnostics, so operators and the maintenance
   scheduler can distinguish a missing native mirror from invalid native page
   storage. Semantic maintenance now also repairs current materialized
   generations whose native page mirror is missing/invalid, and clears native
   orphan pages after the overlay/generation is retired. Native mirror
   repair/clear is now an explicit maintenance priority in both the SQL due
   helper and C worker comparator, immediately after semantic shared-resident
   repair and before ordinary lexical/tombstone fold or rebuild work. The
   shared-preload lifecycle smoke covers missing native pages, malformed native
   bundles, and orphan native pages so all three native mirror maintenance modes
   are regression-checked. The aggregate mutable maintenance status now also
   mirrors native semantic query policy fields, including query source,
   native-query use, shared-resident publish due, foreground offload, and
   generation-table/native currentness, so operators can diagnose why a
   model-backed index is using native pages or waiting for shared-resident repair.
   `ii42_model_mutable_compaction_plan(...)` now marks native index-AM semantic
   pages as attached and reports finalize-time orphan-tail cleanup support.
   `ii42_model_mutable_compaction_finalize(...)` uses the same semantic-delta
   publish/delete path to clear native semantic pages when retired generation
   cleanup leaves the active generation with no semantic overlay, so compaction
   handoff no longer leaves a stale native tail for a later maintenance cycle.
   `ii42_model_generation_delete(...)` now applies the same lifecycle rule for
   direct/operator cleanup: deleting the base generation also deletes the
   deterministic semantic-delta generation, clears native semantic tail pages,
   and resynchronizes the native semantic debt counter mirror from the current
   configured SQL debt ledger.
   `ii42_model_generation_upsert(...)` invalidates the same semantic
   materialization after publishing a replacement base generation, so file,
   table, and job-based generation builders cannot leave a stale semantic delta
   attached to the new base payload. The retired-generation finalizer also
   resynchronizes the native debt counter mirror after deleting retired debt
   rows, so generation handoff cannot leave stale metapage debt pressure.
   Semantic debt maintenance now also exposes native mirror convergence as
   top-level result fields: publish attempted, native tail present/cleared after
   publish, native status text, and the chosen materialization source.
   `ii42_model_mutable_semantic_delta_publish_native(...)` now provides a
   native-first materialization path: it builds the same compact EATMH002 delta,
   stores it in native semantic pages, deletes the reusable generation-table
   semantic delta row, and verifies that foreground mutable queries can use the
   native pages as the current semantic source. The explicit
   `ii42_model_semantic_debt_maintain_native(...)` wrapper now drives the same
   native-only materialization from pending semantic debt, proving the
   maintenance lifecycle. The `native_semantic_delta_maintenance` reloption now
   lets the normal C worker, SQL due-helper, and public manual
   `ii42_model_semantic_debt_maintain(...)` entrypoint opt in to the same
   native-only materialization route while keeping the default hot
   shared-resident bridge unchanged. This is still fed by the SQL overlay/debt bridge, so direct native
   semantic debt ingestion remains the next storage step. Native mutable query
   execution now consumes the already validated native payload captured during
   query planning, rather than reloading/extracting native bytes inside the
   dynamic SQL call. That closes the lifecycle gap between status validation and
   native-only foreground semantic scoring. Manual
   `ii42_generation_cache_preload(...)` and auto-preload now also prewarm valid
   native semantic page segments, and the manual preload result reports
   `native_semantic_prewarmed_pages`. Lightweight lexical/tombstone folds now
   run that same native semantic validation/prewarm step after publishing the
   clean folded base, and the fold maintenance result reports the warmed native
   semantic page count plus before/after preservation diagnostics. The
   model-backed A150 smoke also covers the native-only case where the
   generation-table semantic-delta row has been deleted: after a lexical
   lightweight fold, foreground mutable queries still use
   `native_semantic_delta_pages` and return the same semantic top-k. Maintenance
   status now also marks native semantic repair/clear debt as a lightweight-fold
   blocker, keeping semantic mirror repair ahead of lexical fold convergence.
   The native storage primitive now also covers semantic debt log pages:
   `II42_AM_PAGE_SEMANTIC_DEBT_LOG`, metapage debt-log segment fields, and
   SQL-visible
   `ii42_index_native_semantic_debt_log_status/validate/store/load/clear(...)`.
   The regression smoke stores an opaque debt-log body, validates page headers,
   reloads the exact bytes, verifies coexistence with native semantic payload
   pages, preserves the log across normal and immediate-stop restart, keeps it
   independent from semantic-payload clear, preserves it through
   payload-complete lightweight lexical/tombstone fold and semantic-tail
   relocation, and clears it through refresh and `REINDEX INDEX`. This is still
   a page/lifecycle foundation for the future direct ingestion path. A210 now
   also syncs a deterministic SQL debt-ledger snapshot into the native debt log
   during normal semantic debt record/resolve/maintain lifecycle and clears the
   native log when no pending debt remains; SQL debt ledgers remain authoritative
   and `native_semantic_debt_ingestion_attached=false` is intentionally
   preserved. Manual preload, auto-preload, and lightweight fold execution now
   also validate/prewarm structurally valid native debt-log pages and report
   `native_semantic_debt_log_prewarmed_pages`; lightweight fold additionally
   refuses structurally invalid native debt-log tails and reports whether the
   debt-log segment was preserved. This keeps maintenance-facing native pages on
   the same lifecycle path as native semantic payload pages. The
   SQL-visible snapshot/consistency helpers expose the deterministic ledger
   contract stored in native pages, giving operators and regression tests a
   stable consumer surface before direct native semantic ingestion is promoted.
   Semantic debt status now embeds that consistency result, and mutable
   maintenance status treats a native debt-log mismatch as
   `native_semantic_debt_log_repair_due` so lightweight folds do not run across
   a stale maintenance-facing native log. The record-stream helper
   `ii42_model_semantic_debt_native_log_records(...)` now expands that validated
   native page snapshot into pending encode/replace/delete rows, providing the
   SQL-visible staging contract for the future direct native ingestion worker.
   Native-only semantic maintenance now consumes that stream for row selection
   and encode input before locking and resolving the matching SQL ledger row, so
   the worker path exercises native debt-log pages without dropping the current
   SQL authority boundary. `ii42_model_semantic_native_ingestion_plan(...)` now
   packages that boundary into one readiness/control-plane surface: native
   record-stream consistency, current worker input source, SQL-ledger authority,
   materialized semantic target, and the explicit fact that only the guarded
   empty-tail direct native posting apply path is attached.
   `ii42_model_semantic_native_ingestion_batch(index, max_rows)` now exposes the
   corresponding bounded data-plane staging surface: deterministic native
   records, operation counts, input byte totals, input-completeness checks,
   current materialization target, and a non-mutating batch ABI. Direct native
   storage is handled by the stricter empty-tail apply helper, while general
   append/merge ingestion still keeps SQL debt rows authoritative.
   `ii42_model_semantic_native_ingestion_payload_plan(index, max_rows,
   head_size)` now advances that staging path one step further by encoding the
   native batch directly into an `EATMH002` compact payload and reporting
   validation, bytes, checksum, and the native doc map needed to translate
   payload doc ordinals back to document identity without the SQL overlay. It
   deliberately does not store that payload into native pages by itself, because
   the safe product path still needs an append/merge-fold native semantic layout
   instead of replacing the whole semantic tail with one partial batch.
   `ii42_model_semantic_native_ingestion_apply_empty_tail(index, max_rows,
   head_size)` is the first direct store path on top of that plan: it only runs
   when the native semantic tail and SQL overlay are empty, the batch covers all
   pending encode records, and there are no delete/replace records. It stores
   the compact payload and doc map in native pages, resolves the SQL debt rows,
   and lets foreground query serve the native-only delta without a
   generation-table semantic-delta row. The ingestion plan, batch plan, payload
   plan, and maintenance status now expose this empty-tail capability separately
   from general native append/merge ingestion so operators can tell a safe
   direct apply case from the still-incomplete semantic fold path. The
   native-route `ii42_model_semantic_debt_maintain(...)` path now tries this
   direct empty-tail apply before falling back to the SQL overlay plus native
   publish bridge, so worker and manual maintenance use the same safe direct
   storage route when the preconditions are met.
   `ii42_evidence_atom_dump_docs(generation)` now provides the read-side
   reconstruction primitive for native append/merge: it dumps compact
   EATMH001/EATMH002 document vectors as SQL arrays so the next storage slice
   can merge existing native semantic tails with newly encoded batches without
   depending on the SQL overlay as the source of truth.
   `ii42_model_semantic_native_ingestion_merge_payload_plan(index, max_rows,
   head_size)` builds that merged compact payload as a non-mutating plan for
   bounded encode/delete/replace batches on non-empty native tails. It proves
   the read/rebuild path and carries delete/replace identities as tombstones.
   `ii42_model_semantic_native_ingestion_apply_merge(index, max_rows,
   head_size)` stores the rebuilt compact payload in native semantic pages,
   persists the tombstones in native tombstone pages, and resolves the consumed
   SQL debt rows. Foreground native queries load those tombstones and suppress
   matching base identities before scoring the final merged result. The
   native-route
   `ii42_model_semantic_debt_maintain(...)` entrypoint now tries this merge
   route after the empty-tail route and before the SQL overlay fallback. The
   matching follow-up now exists as native semantic tail fold into the active
   base generation, so this area is no longer blocked on basic delete/replace
   visibility, tombstone storage, or fold correctness.
   The maintenance and shared-holder readiness status objects report
   `native_semantic_repair_or_clear` as both current and target strategy in that
   state, matching the C worker's priority order. Native storage smoke now also
   proves the physical segment boundary needed by direct ingestion: when a
   native semantic segment sits at the relation tail, later lexical delta growth
   relocates behind that semantic segment, spans multiple delta pages, native
   semantic repair can republish while lexical debt is still pending, and fold
   completes without corrupting or clearing the native semantic payload.
61. A210 now executes the first lightweight multi-delta fold slice.
   `ii42_model_mutable_maintenance_status(...)` reports
   `current_fold_strategy = lightweight_multi_delta_fold`,
   `target_fold_strategy = lightweight_multi_delta_fold`, and
   `next_implementation_step = run_lightweight_multi_delta_fold` when shared
   lexical/tombstone deltas are query-covered, threshold policy says they should
   fold, and every pending counter has a durable delta record. The C worker and
   SQL due helper now try that fold before the heap-backed online rebuild.
   Counter-only, corrupt/stale, or incomplete delta states remain explicit
   `full_rebuild_fallback` cases, with
   `lightweight_multi_delta_fold_blocker` showing whether the blocker is
   counter-only/unrecorded payload, incomplete delta payload, rebuild-required
   state, or simply not fold-due. The status now also exposes
   `lightweight_multi_delta_fold_payload_state` with pending totals, durable
   delta-record counts, payload completeness, and lexical rebuild-due
   diagnostics; focused smoke coverage verifies counter-only and incomplete
   payload states choose heap-backed rebuild instead of lightweight fold.
   Native semantic payload pages now have an explicit lifecycle regression
   across this path: a lexical/tombstone
   lightweight fold publishes a clean base generation without clearing,
   truncating, or invalidating the existing native semantic segment, then
   validates/prewarms that segment as part of the fold result. The same
   invariant is now regression-checked through the model-backed native-only
   semantic query path, not only through raw payload load/validate tests. If the
   native semantic segment or native semantic debt-log segment is structurally
   invalid, the C lightweight-fold helper refuses the fold and leaves the
   existing rebuild/repair path to handle it.
   If the native semantic mirror is logically repair/clear due, SQL status keeps
   the fold strategy pointed at semantic repair before fold convergence. The
   native semantic storage smoke additionally checks lexical-delta relocation
   after a semantic tail, native semantic republish with lexical debt still
   pending, and multi-page delta fold preservation.
62. A210 hardens online publish concurrency for native semantic side pages.
   Heap-backed online swap and compatible lexical-tail carry now require the
   native semantic payload, native debt-log, and native tombstone metapage fields
   to match the build-start snapshot before publishing. This keeps lexical base
   rebuild/fold lifecycle from racing across semantic side-page drift; changed
   semantic lifecycle state must converge through its own repair/publish path or
   a later maintenance pass. The observable online-maintenance result is
   `reason=native_semantic_meta_changed`. This result, and the lightweight-fold
   `reason=meta_changed` result, are now treated as non-progress by both the C
   background worker result counter and `ii42_index_maintain_due(...)`, so
   scheduler loops retry them later instead of reporting a converged maintenance
   cycle.
63. A210 promotes converged native semantic tail fold into the normal mutable
   maintenance lifecycle. For indexes using
   `native_semantic_delta_maintenance = true`, the semantic maintenance plan now
   reports `native_semantic_tail_fold_due` when the native direct tail is
   materialized, SQL semantic debt has converged, and native tail rows, native
   tombstones, or native generation bytes cross the existing semantic rebuild
   thresholds. `ii42_model_semantic_debt_maintain(...)`,
   `ii42_index_maintain_due(...)`, and the C background worker comparator now
   share the same priority slot: after native mirror repairs and covered
   lexical folds, before ordinary stale/hot/debt catch-up. A successful worker
   pass returns `reason = native_semantic_tail_fold_converged`, folds the native
   semantic tail into the active base generation, clears native semantic,
   tombstone, and debt-log side pages, and resynchronizes native semantic debt
   counters. This keeps the native-only route lifecycle-driven instead of
   relying on an operator to call the explicit fold helper.
64. A210 separates native semantic lifecycle readiness from the remaining
   C/index-AM posting-writer migration in every public status surface. The
   mutable maintenance contract, overlay status, native ingestion plan, native
   ingestion batch plan, and aggregate maintenance status now keep
   `native_semantic_index_am_ingestion_attached` /
   `native_semantic_c_index_am_posting_ingestion_attached` false, while
   explicitly reporting the lifecycle-integrated helpers that are available:
   empty-tail direct apply, append/merge direct apply, and native tail-fold
   maintenance. The same status surfaces now mark
   `native_semantic_encoded_worker_data_plane_attached = true`, because
   pre-encoded batches can drive both empty-tail and append/merge native-page
   apply without invoking the SQL row-by-row encoder. This prevents operators
   and tests from confusing the completed encoded native-page data plane with
   the unfinished C-level posting writer. The remaining scope is now named as
   final index-AM semantic debt ownership, query-time encoder
   invocation/failure accounting inside index-AM, single-call semantic posting
   storage, and the final single-call base/native/tombstone fold merge. Bounded
   worker-facing record selection is already native-debt-log-driven, C/SPI
   posting-writer bridges are attached, and maintenance-time encoder failure
   accounting is attached through the guarded debt worker path.
65. A210 extends the same lifecycle/C-primitive split to the lower-level native
   payload planners. `ii42_model_semantic_native_ingestion_payload_plan(...)`
   and `ii42_model_semantic_native_ingestion_merge_payload_plan(...)` now
   surface append/merge helper readiness, tail-fold lifecycle availability, the
   current lifecycle route, and the still-false C/index-AM posting-ingestion
   flag directly in their top-level JSON. This makes debugging direct apply and
   merge/fold blockers possible without manually traversing nested batch-plan
   state.
66. A210 exposes direct native semantic materialization as a first-class
   maintenance strategy. `ii42_model_mutable_maintenance_status(...)` now keeps
   lexical/tombstone fold strategy separate from semantic materialization
   strategy, and reports whether the next semantic worker pass can use
   `native_semantic_empty_tail_apply` or
   `native_semantic_append_merge_apply`. The status includes the direct apply
   candidate flag, mode, blocker, native-route readiness, record-stream
   readiness, and tail-present/tail-valid state. This matches the worker
   execution order: native repair/debt-log repair first, direct empty-tail or
   append/merge apply when eligible, tail fold when thresholds require it, and
   SQL bridge/rebuild fallbacks only when the native lifecycle cannot safely
   converge.
67. A210 aligns direct native semantic apply with global maintenance ordering.
   `ii42_model_semantic_maintenance_plan(...)` now reports
   `native_semantic_direct_apply_due` with either
   `native_semantic_empty_tail_apply` or
   `native_semantic_append_merge_apply` mode. `ii42_index_maintain_due(...)`
   and the C background worker comparator use the same priority slot: after
   shared-resident/native mirror repairs and native debt-log repair, before
   lexical/tombstone shared-holder publication, payload-complete lightweight
   fold, native semantic tail fold, and ordinary stale/debt catch-up. This keeps
   native semantic debt convergence cheap and deterministic when multiple
   indexes are waiting for maintenance.
68. A210 tightens the direct native semantic apply gate to match what the
    execution helpers can actually run. Empty-tail direct apply is advertised
    only when the full pending batch is encode-only and fits the worker batch
    limit; replace/delete debt on an empty native tail now stays on the normal
    maintenance route and exposes an explicit blocker. Append/merge direct
    apply remains available only after a valid native semantic tail exists.
    `ii42_model_mutable_maintenance_status(...)` now reports the same
    direct-apply blocker as the maintenance plan. Smoke coverage includes both
    non-encode debt and encode-only pending batches that exceed the worker
    batch limit.
69. A210 distinguishes direct-apply blockers from worker progress blockers.
    Empty-tail replace/delete and over-batch encode debt are not advertised as
    direct apply, but they are still eligible for native debt-log fallback
    maintenance: the worker consumes validated native debt records through the
    SQL bridge encoder path and publishes the result into native semantic pages
    instead of forcing a generation-table semantic delta. Operator status now
    reports this as `native_semantic_debt_fallback_publish` with
    `run_native_semantic_debt_fallback_maintenance`. Smoke coverage now verifies
    that these blocked-direct cases are not merely reported correctly: the
    worker-facing maintain path consumes native debt-log records, publishes
    native semantic pages, and then resumes direct append/merge once a valid
    native tail exists.
70. A210 removes the last temp-table payload builder from the empty-tail direct
    native semantic route. `ii42_model_semantic_native_ingestion_build_payload(...)`
    now builds an `EATMH002` payload and native doc map directly from the
    validated native debt-log batch using SQL CTEs plus the compact C generation
    builder. Both `ii42_model_semantic_native_ingestion_payload_plan(...)` and
    `ii42_model_semantic_native_ingestion_apply_empty_tail(...)` reuse that
    helper and report `uses_sql_temp_tables=false` in their native execution
    profile. This aligns empty-tail apply with append/merge and tail-fold payload
    construction while leaving the explicit
    `native_semantic_c_index_am_posting_ingestion_attached=false` boundary intact.
71. A210 adds a C-level native semantic tail status surface.
    `ii42_index_native_semantic_tail_status(...)` reads the ii42 metapage under
    `AccessShareLock`, validates native semantic delta, debt-log, and tombstone
    segments in one call, and returns aggregate pages/bytes/records plus per
    segment present/valid/reason counters. `ii42_model_mutable_semantic_delta_status(...)`
    now includes that status line so append/merge, tail-fold, and worker
    diagnostics can share one lifecycle view while the remaining direct posting
    ingestion and C fold-builder migration stays explicit.
72. A210 adds a C-level native semantic tail payload load surface.
    `ii42_index_native_semantic_tail_payload_load(...)` returns one `II42NST1`
    bundle containing the native semantic delta bundle and native tombstone
    payload. The read verifies that the ii42 metapage is unchanged across the
    load, and native tail-fold plan/apply now consume this bundle instead of
    loading delta and tombstone side pages independently. The native debt-log is
    intentionally not bundled because it remains a consistency gate checked
    before fold, not payload input for the folded generation.
73. A210 fixes the native tail-fold input identity contract.
    `ii42_native_semantic_tail_metadata(...)` exposes bundle bytes/checksum and
    split delta/tombstone bytes/checksums for the `II42NST1` payload bundle.
    Native tail-fold plan/apply persist those values in
    `A210.native_tail_fold_manifest.v1` and report them in
    `native_execution_profile`, so the future C fold-merge implementation has a
    stable input contract to match before replacing the current SQL/C-builder
    bridge.
74. A210 adds a C-level encoded native handoff validator.
    `ii42_model_semantic_native_ingestion_encoded_handoff_profile(...)` checks
    pre-encoded worker rows against the bounded native debt-log batch manifest
    and reports expected, encoded, delete, replace, invalid, unmatched,
    duplicate, and missing row counts from C. Empty-tail and append/merge
    encoded page-apply payload builders now consume this shared profile before
    handing arrays to the compact EATMH002 builders. This reduces duplicated
    PL/pgSQL validation and creates the direct-posting writer handoff boundary,
    while `native_semantic_c_index_am_posting_ingestion_attached` remains false
    until final semantic posting storage and query-time encoder
    invocation/failure accounting move fully into the index AM/worker path.
75. A210 moves native semantic debt-row preflight/lock accounting into C/SPI.
    `ii42_model_semantic_native_ingestion_resolve_preflight(...)` keeps its
    public API but now delegates row matching, missing-record reporting, and
    optional `FOR UPDATE` locking to
    `ii42_model_semantic_native_ingestion_resolve_preflight_c(...)`. The result
    shape stays compatible and carries
    `resolver = c_semantic_debt_resolve_preflight`, giving the future direct
    posting writer a C-owned row-accounting boundary while SQL still owns
    model-option lookup.
76. A210 moves the final direct-apply debt transition into C/SPI.
    `ii42_model_semantic_native_ingestion_resolve_batch(...)` keeps a
    SQL-visible wrapper but delegates the batch `encoded`/`cleared` update to
    `ii42_model_semantic_native_ingestion_resolve_batch_c(...)`. Empty-tail and
    append/merge direct page apply now report
    `resolver = c_semantic_debt_resolve_batch` in `resolve_batch` and expose the
    same route in `native_execution_profile`, so the remaining product gap is
    semantic encoder invocation/failure handling and final posting storage, not
    row-by-row SQL debt transition.
77. A210 moves worker-facing single-row debt resolve into C/SPI as well.
    `ii42_model_semantic_debt_resolve(...)` still validates state and resolves
    the current generation in SQL, but it now delegates the guarded update,
    attempt/error accounting, and native counter sync to
    `ii42_model_semantic_debt_resolve_c(...)`. This keeps fallback maintenance,
    failed encodes, cleanup, and direct native apply on the same C-owned row
    transition primitive.
78. A210 locks the native apply metadata/result timing invariant. Direct
    empty-tail and append/merge encoded apply results still expose the actual
    `resolve_batch` after the consumed rows are resolved, but persisted
    `metadata.source_batch` is limited to preflight/lock/input-contract facts.
    The smoke suite now asserts that late resolve results are not written into
    metadata before the transition has occurred.
79. A210 adds a native semantic authority-handoff readiness profile.
    `ii42_model_semantic_native_ingestion_authority_handoff_plan(...)` combines
    the bounded native debt-log batch state with the C/SPI SQL-ledger preflight
    and reports whether native selection, SQL preflight, and native page/fold
    lifecycle preconditions are ready. With
    `native_semantic_delta_maintenance=true`, the native debt-log batch state is
    now the worker selection authority when the log is consistent; SQL ledger
    rows still own resolve preflight, repair, and row-lock correctness. The SQL
    product helper path now reports query-time encoder invocation and
    non-mutating failure accounting through `ii42_model_query_text(...)`,
    `ii42_model_mutable_query_text(...)`, and
    `ii42_model_try_encode_text(...)`; the profile still leaves the embedded
    index-AM query encoder and `final_c_index_am_posting_storage_attached=false`
    until those product pieces land. This gives the remaining authority handoff
    a concrete gate without over-claiming final C/index-AM posting writer
    completion. Aggregate mutable maintenance status now embeds the same profile
    and mirrors handoff-ready/blocker fields in the delta and maintenance sections; it
    defers full SQL-ledger preflight until a model generation exists.
80. A210 adds a native posting-writer readiness contract.
    `ii42_model_semantic_native_posting_writer_plan(...)` is a non-mutating
    profile over the current bounded native debt-log batch, C/SPI preflight,
    encoded handoff validator, compact payload builders, native page stores, and
    query-time encoder status. It reports
    `current_c_primitives_attached=true` when the existing C primitives are
    present, but still keeps
    `single_call_c_index_am_posting_writer_attached=false` and
    `writer_blocker=single_call_c_index_am_posting_writer_not_attached` until
    SQL orchestration is replaced by one C/index-AM writer call. Aggregate
    mutable maintenance status now embeds this writer plan in the top-level,
    delta, maintenance, and raw sections so operators can distinguish completed
    native page lifecycle work from the final writer migration.
81. A210 defers SQL touch-triggered semantic maintenance until commit.
    `ii42_index_touch_maintenance()` no longer starts a background worker from
    inside the caller transaction. It still records native/SQL delta offload
    pressure immediately, but the real worker wakeup is routed through the
    transaction callback. This prevents a worker from seeing uncommitted native
    semantic pages before the SQL overlay/generation rows that describe them are
    visible, and keeps query foreground fallback from racing the background
    maintainer. The C `try_maintain` path now also separates semantic-only
    wakeups from lexical online/base rebuilds, so semantic debt pressure does
    not clear native semantic side pages through an unrelated base-maintenance
    fallthrough.
82. A210 moves the native posting-writer entrypoint into C/SPI.
    `ii42_model_semantic_native_posting_writer_apply(...)` is now the
    migration seam for the final C/index-AM writer. It takes the normal
    maintenance lock via native semantic debt maintenance, runs the existing
    native debt-log selection, C/SPI preflight/resolve, compact payload builder,
    and native page-store path as one C/SPI call, then returns the before/after
    writer plan. The status contract now reports
    `single_call_c_spi_native_posting_writer_attached=true` while still keeping
    `single_call_c_index_am_posting_writer_attached=false`; this makes the
    remaining work narrower and explicit: replace the C/SPI entrypoint body
    with the final C/index-AM posting writer without changing caller semantics.
83. A210 makes the active native tail-fold builder contract explicit.
    Native tail-fold plan/apply execution profiles now report
    `fold_visibility_merge_route=c_evidence_atom_fold_generation`,
    `sql_projection_scope=jsonb_doc_map_tombstones_to_typed_arrays_only`, and
    `legacy_sql_cte_fold_builder_active=false`. This records that the active
    maintenance path is the C evidence-atom fold-generation builder fed by
    typed SQL projections, while the older SQL/CTE fold builder remains only as
    a parity helper. The smoke test now asserts these fields for both plan and
    apply, so lifecycle status cannot accidentally regress to the legacy fold
    path without failing validation.
84. A210 makes the C/SPI posting-writer data-plane handoff observable.
    `ii42_model_semantic_native_posting_writer_plan(...)` now exposes the
    native record stream authority, current worker input source, lifecycle
    route, and semantic posting materialization target at the writer-plan level.
    `ii42_model_semantic_native_posting_writer_apply(...)` also reports the
    SQL-ledger authority scope, C/SPI preflight resolver, native stream
    authority, consumed native debt-log batch manifest, and actual native-only
    materialization route. The smoke test now asserts the default SQL-ledger
    bridge and native-only worker cases separately. This gives the future
    C/index-AM writer one stable result contract to preserve while its body
    stops delegating through C/SPI SQL orchestration.
85. A210 routes pre-encoded worker rows through the posting-writer seam.
    `ii42_model_semantic_native_posting_writer_apply_from_encoded(...)` now
    takes the normal maintenance lock, derives the bounded native debt-log
    batch from the SQL ledger, and applies the batch through the guarded
    empty-tail or append/merge `*_from_encoded` native page helpers. It reports
    `A210.native_posting_writer_apply_from_encoded.v1`,
    `A210.encoded_native_page_apply.v1`, the consumed batch manifest, and the
    selected native materialization route. This closes the worker-facing
    encoded data-plane gap without changing the remaining truth:
    `single_call_c_index_am_posting_writer_attached=false` until the wrapper
    body is replaced by the final C/index-AM posting writer.
86. A210 makes SQL encoder output an explicit native ingestion contract.
    `ii42_model_semantic_native_ingestion_encode_batch(...)` now converts a
    bounded native debt-log batch into
    `A210.native_ingestion_encoder_batch.v1` and
    `A210.native_ingestion_encoded_records.v1` rows before any native page
    payload is built. The existing payload builder now consumes this contract
    before entering the `_from_encoded` data-plane builder. This keeps the
    current SQL encoder/failure accounting behavior intact while removing one
    hidden coupling between per-row encoder loops and native posting payload
    construction.
87. A210 hardens the ordinary native posting-writer C/SPI wrapper.
    `ii42_model_semantic_native_posting_writer_apply(...)` now validates that
    the supplied relation is an owned ii42 index before it starts SPI
    orchestration, and wraps the C-side SPI work in explicit cleanup. This makes
    the non-encoded writer seam match the stricter pre-encoded writer path while
    preserving the current boundary:
    `single_call_c_index_am_posting_writer_attached=false` until the C/SPI body
    is replaced by the final index-AM posting writer.
88. A210 makes pre-encoded native worker rows batch-manifest-bound.
    `ii42_model_semantic_native_ingestion_encode_batch(...)` includes the
    native debt-log batch manifest hash on every encoded row, and the C handoff
    validator reports `manifest_bound_rows`, `manifest_missing_rows`, and
    `manifest_mismatch_rows`. Rows with a stale or missing manifest no longer
    pass the handoff gate even if their row ordinal, doc key, and operation
    still look valid. This tightens the data-plane contract needed before the
    final C/index-AM writer can trust worker-owned encoder output.
89. A210 makes native tail-fold manifests fingerprint-addressable.
    `ii42_model_semantic_native_tail_fold_plan(...)` and
    `ii42_model_semantic_native_tail_fold(...)` now embed a
    `manifest_sha256` computed over the manifest before that self-reference is
    added, with an explicit `manifest_hash_scope`. The execution profile
    reports the same fingerprint, and smoke coverage checks plan/apply/profile
    consistency. This gives future C fold-builder migration a stable
    no-regression key without changing payload bytes or claiming the final
    C/index-AM fold path is attached.
90. A210 adds post-fold manifest validation for folded base generations.
    `ii42_model_semantic_native_tail_fold_manifest_status(...)` validates the
    active generation payload against the persisted native-tail fold manifest
    after native semantic/tombstone/debt-log side pages have been cleared. It
    checks manifest hash scope, manifest fingerprint, generation identity,
    payload hash, bytes, row count, and payload parser validation. This closes
    the operator-facing verification gap between "fold apply succeeded" and
    "the active base still proves which native tail inputs it folded".
91. `ii42_model_mutable_maintenance_status(...)` now surfaces that same
    post-fold validation in the overall mutable-index lifecycle view. Operators
    no longer need to call the manifest helper separately to see whether the
    folded base generation still has a present, valid, fingerprint-matched
    native-tail fold manifest after side pages have been cleared.
92. A210 routes C-worker native-only semantic maintenance through the same
    posting-writer seam as the manual path. The worker already owns the
    per-index maintenance lock, so it now calls
    `ii42_model_semantic_native_posting_writer_apply_locked(...)` instead of
    bypassing the writer contract or recursively taking the public writer lock.
    This preserves the current SQL/C-primitive orchestration while keeping
    worker-driven native semantic page convergence and operator-driven apply on
    the same observable lifecycle contract.
93. A210 aligns the public/manual native posting-writer wrapper with that same
    lock-owned seam. `ii42_model_semantic_native_posting_writer_apply(...)` now
    takes the per-index maintenance lock in C, delegates the mutating work to
    `ii42_model_semantic_native_posting_writer_apply_locked(...)`, reports the
    outer `c_wrapper_maintenance_lock`, and keeps the inner debt-maintain result
    limited to semantic debt/native publish facts. This removes the remaining
    public-vs-worker lock ownership split while still keeping
    `single_call_c_index_am_posting_writer_attached=false` until the C/SPI body
    is replaced by the final index-AM posting writer.
94. A210 makes the lock-owned posting writer try the encoded native data-plane
    before falling back to the legacy internal debt-maintain loop.
    `ii42_model_semantic_native_posting_writer_apply_locked(...)` now builds the
    bounded batch plan, encodes that batch into
    `A210.native_ingestion_encoded_records.v1`, then tries the empty-tail and
    append/merge `_from_encoded` native page apply helpers under the caller-owned
    maintenance lock. If that path is blocked or errors, the function records the
    blocker and falls back to `ii42_model_semantic_debt_maintain_internal(...)`.
    This lets workers and public maintenance converge through the same encoded
    worker handoff contract while still keeping
    `single_call_c_index_am_posting_writer_attached=false` until the final
    C/index-AM writer replaces the C/SPI orchestration.
95. A210 exposes encoded native data-plane readiness in the non-mutating writer
    plan and aggregate mutable maintenance status. The plan now reports
    `encoded_native_data_plane_apply_ready`, its blocker,
    `lock_owned_encoded_data_plane_first_attached`, and the internal-maintain
    fallback availability separately from `writer_ready`. This preserves the
    strict final-writer truth flag while giving scheduler/operator code a direct
    gate for the current worker-safe encoded-native-page path.
96. A210 isolates the lock-owned pre-encoded writer seam.
    `ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(...)`
    now owns the empty-tail-vs-append/merge encoded native-page apply decision
    while the caller already holds the per-index maintenance lock.
    `ii42_model_semantic_native_posting_writer_apply_locked(...)` delegates to
    that helper before falling back to internal debt maintenance, so worker and
    manual maintenance share one replaceable encoded data-plane boundary. This
    is still SQL/C-primitive orchestration; the final C/index-AM writer remains
    intentionally reported as unattached.
97. A210 routes the public pre-encoded C/SPI writer through that same seam.
    `ii42_model_semantic_native_posting_writer_apply_from_encoded(...)` still
    owns the public maintenance-lock wrapper and still raises strict bad-input
    errors, but its mutating data plane now delegates to the
    `raise_on_error=true` lock-owned helper instead of carrying a second
    empty-tail/append-merge SQL orchestration. This keeps worker, manual, and
    explicit pre-encoded writer paths aligned around one encoded native-page
    boundary before the final C/index-AM writer lands.
98. A210 exposes query-time encoder invocation and failure accounting through
    C/SPI seams. Product text-query helpers now call
    `ii42_model_encode_text_c(...)`, which validates the relation is an ii42
    index and delegates to the existing SQL/runtime encoder without adding a
    backend-local model holder. `ii42_model_try_encode_text_c(...)` still
    validates the stricter index/owner probe boundary and delegates to the
    non-mutating `ii42_model_try_encode_text(...)` status helper, so product
    probes can exercise the C entrypoint without mutating semantic debt or
    native pages. `ii42_model_query_encoder_status(...)` reports
    `c_spi_query_time_encoder_invocation_attached=true` and separately reports
    `c_spi_query_time_encoder_failure_accounting_attached=true`, while the final
    embedded `index_am_query_time_encoder_*` flags remain false.
99. A210 tightens lightweight fold preservation for native semantic side pages.
    The fold now treats native semantic payload, native debt-log, and native
    tombstone start block, page count, generation, record count, and byte length
    as one physical identity contract. A same-size rewrite or generation drift
    therefore fails the fold instead of being reported as preserved.
100. A210 propagates C/SPI query encoder invocation and failure accounting
    through the native semantic ingestion readiness surfaces. The plan, bounded
    batch, authority-handoff plan, and posting-writer plan now expose
    `c_spi_query_time_encoder_invocation_attached=true` and
    `c_spi_query_time_encoder_failure_accounting_attached=true` separately from
    SQL helper accounting and the still-unattached embedded index-AM encoder
    path. This keeps the lifecycle status accurate while the final C/index-AM
    posting writer remains the remaining mutable-index boundary.
101. A210 promotes the same C/SPI seam state to aggregate mutable maintenance
    status. `ii42_model_mutable_maintenance_status(...)` now exposes
    C/SPI query failure accounting, the current C/SPI posting writer, the
    lock-owned worker writer, and the lock-owned encoded writer directly under
    the delta-segment and maintenance summaries. Operators and schedulers can
    therefore distinguish "current C/SPI writer is usable" from "final
    C/index-AM writer is still pending" without expanding nested plan JSON.
102. A210 routes the public native semantic maintenance path through the
    lock-owned posting-writer seam. When
    `native_semantic_delta_maintenance=true`,
    `ii42_model_semantic_debt_maintain(...)`,
    `ii42_model_semantic_debt_maintain_native(...)`, and therefore
    `ii42_index_maintain_due(...)` now converge on
    `ii42_model_semantic_native_posting_writer_apply_locked(...)` while the
    caller already owns the per-index maintenance lock. The top-level
    `semantic_debt_maintain` result shape is preserved, but it now reports the
    posting-writer contract, current/target orchestration, and whether the
    encoded native data plane was attempted and used. The writer seam also
    repairs stale native semantic debt-log snapshots before selecting a batch
    and preserves repair-only convergence as a maintained result. This keeps
    manual, due-helper, and worker-facing native semantic convergence on the
    same replaceable seam before the final C/index-AM writer lands.
103. A210 makes public posting-writer wrappers prove native page state after
     apply. Both `ii42_model_semantic_native_posting_writer_apply(...)` and
     `ii42_model_semantic_native_posting_writer_apply_from_encoded(...)` now
     attach a `c_wrapper_native_page_validation` snapshot sourced from
     `ii42_generation_cache_state_json(...)` after mutation. The snapshot reports
     post-apply native semantic delta, native debt-log, and native tombstone
     present/valid state at the public wrapper boundary. This strengthens the
     lifecycle proof for the current C/SPI seam without changing the strict final
     writer truth: `single_call_c_index_am_posting_writer_attached=false` until
     SQL orchestration is replaced by the index-AM writer body.
104. A210 keeps native semantic lifecycle work ahead of lexical rebuild pressure
     in direct C try-maintain. If an index has both lexical rebuild pressure and
     priority semantic work such as native repair/clear, direct native apply, or
     native-tail fold, `ii42_index_try_maintain(...)` now attempts the semantic
     posting-writer path first and returns its detailed lock-owned writer result
     when it makes progress. If that priority semantic transition is attempted
     but blocked, the result stays in `mode=semantic_delta_priority` instead of
     falling through to an online rebuild. Ordinary low-priority semantic debt
     still yields to lexical rebuild pressure, matching the SQL due helper and C
     worker comparator without broadening rebuild scope.
105. A210 aligns global maintenance ordering for native tail fold as a lifecycle
     transition. `ii42_index_maintain_due(...)`, the semantic maintenance-plan
     priority list, and the C worker comparator now rank native semantic
     tail-fold after direct native apply but before lexical shared-delta publish,
     tombstone publish, and covered lexical fold. This prevents a global worker
     pass from folding or publishing unrelated lexical debt ahead of a native
     semantic tail that is already fold-ready, while still leaving ordinary
     non-priority semantic debt below lexical rebuild pressure.
106. A210 makes the lock-owned native posting-writer seam prove native side-page
     state as well. Both
     `ii42_model_semantic_native_posting_writer_apply_locked(...)` and
     `ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(...)`
     now attach `lock_owned_native_page_validation` sourced from
     `ii42_generation_cache_state_json(...)` after mutation. This gives
     worker-driven maintenance, SQL due-helper maintenance, and manual
     lock-owned calls the same post-apply native semantic delta/debt/tombstone
     validity signal that the public C/SPI wrappers already expose, without
     claiming the final C/index-AM posting writer is attached.
107. A210 makes the unfinished final writer boundary explicit in every native
     posting-writer contract. The non-mutating plan, public C/SPI wrappers, and
     lock-owned worker/manual apply path now all expose
     `final_c_index_am_posting_writer_attached=false`,
     `final_c_index_am_posting_writer_blocker=single_call_c_index_am_posting_writer_not_attached`,
     `writer_contract_gap=final_c_index_am_posting_writer_not_attached`, and
     `final_writer_migration_target=single_c_index_am_posting_writer`. This is a
     status-contract hardening only: native side-page storage, lifecycle repair,
     direct apply, and fold can be maintained today, but the final C/index-AM
     single-call writer is still intentionally not claimed as complete.
     A172 now asserts the same boundary during a real native semantic debt
     maintenance pass: encoded native data-plane apply must be ready and used,
     while the plan and lock-owned apply result must still report the final
     writer as unattached. This keeps regression coverage aligned with the
     operator-facing status contract.
     The same fixture now calls the public
     `ii42_model_semantic_native_posting_writer_apply(...)` wrapper after a
     native tail exists, proving the manual/operator entrypoint takes the
     maintenance lock, uses shared-runtime encoding, append/merges native pages,
     and still keeps SQL overlay/generation-table semantic deltas empty.
     It also covers the strict public pre-encoded handoff: stale encoded rows
     tied to an older native debt-log manifest must be rejected without
     consuming debt or creating backend-local ONNX state, the error path must
     release the maintenance lock, and a subsequent ordinary writer pass must
     still converge.
     `ii42_model_mutable_maintenance_status(...)` now mirrors the same final
     writer gap into both the delta-segment and maintenance aggregate status,
     including fallback states where the model generation is not yet available.
     Query-time encoder status follows the same pattern: it now reports
     `c_spi_query_time_encoder_invocation_attached=true`,
     `product_query_model_holder=shared_runtime_service`,
     `backend_local_model_session_allowed_for_product_query=false`, and
     `query_time_encoder_contract_gap=index_am_query_time_encoder_not_attached`
     so the product shared-holder boundary is visible without claiming an
     embedded index-AM query encoder.
108. A210 aligns SQL lightweight-fold readiness with the C native side-page
     validators. `ii42_model_mutable_maintenance_status(...)` now gates
     `lightweight_multi_delta_fold_execution_ready` on native semantic delta,
     native debt-log, and native tombstone structural validity from
     `ii42_generation_cache_state_json(...)`. The maintenance and
     shared-holder readiness summaries now expose
     `native_side_pages_valid_for_lightweight_fold`,
     `native_side_page_validation_blocker`, and per-segment validation reasons
     inside `lightweight_multi_delta_fold_payload_state`. This prevents status
     surfaces from advertising a fold that the C helper would reject because a
     native side-page segment is structurally invalid.
109. A210 also makes the direct C lightweight-fold attempt surface those native
     side-page blockers before fallback. If the native semantic delta, native
     debt-log, or native tombstone segment is structurally invalid,
     `ii42_index_try_maintain(...)` returns a non-progress
     `lightweight_delta_fold` result with
     `native_side_page_validation_blocker=...` instead of silently falling
     through to lexical online rebuild. Counter-only and incomplete lexical
     delta payloads still keep the old heap-backed rebuild fallback; only
     native side-page structural invalidity is promoted to a lifecycle blocker.
110. A210 adds a C/SPI locked entrypoint for native semantic tail fold apply.
     `ii42_model_semantic_native_tail_fold_apply_locked(...)` wraps the
     existing fold plan/apply/manifest path under the caller-owned maintenance
     lock, returns the same `semantic_native_tail_fold` result shape, and adds
     wrapper plus post-fold manifest diagnostics. Native-only semantic
     maintenance now calls this locked entrypoint when a converged native tail
     is fold-ready. This reduces the remaining migration surface to the final
     single C/index-AM tail-fold implementation; it does not claim that final
     implementation is attached. The C wrapper now runs post-fold manifest
     validation in a second SPI command so diagnostics do not read the pre-fold
     statement snapshot. The A150 smoke locks that seam by checking helper
     presence, maintenance-plan route/contract fields, wrapper diagnostics, and
     post-fold manifest validation after try-maintain.
111. A210 extends native side-page lifecycle coverage across repeated
     lightweight folds. `scripts/test_native_semantic_delta_storage.py` now runs
     a repeated native-tail lifecycle matrix: semantic delta, debt-log, and
     tombstone side pages are rewritten, survive immediate restart and VACUUM,
     remain valid through a lightweight lexical fold, preserve appended lexical
     queryability, and are restored to the expected follow-up payload state.
     This caught and fixes a truncation-boundary bug where lightweight fold tail
     reclamation preserved native semantic delta/debt-log pages but could
     truncate a live native tombstone segment that sat after them.
112. A210 now validates native semantic side pages after relation-tail
     reclamation, not only before it. The C paths for lightweight folds and
     heap-backed online rebuilds re-run native semantic delta, debt-log, and
     tombstone validation after opportunistic tail truncation and fail the
     maintenance action if any still-referenced side page becomes unreadable.
     The smoke test asserts the
     `native_side_pages_valid_after_truncate` and validation-reason fields in
     both fold and online rebuild results.
     This is still lifecycle hardening, not the final single C/index-AM posting
     ingestion or tail-fold implementation.
113. A210 now exposes the final native tail-fold contract gap consistently.
     `ii42_model_semantic_native_tail_fold_plan(...)`,
     `ii42_model_semantic_native_tail_fold(...)`,
     `ii42_model_semantic_native_tail_fold_apply_locked(...)`, and
     `ii42_model_mutable_maintenance_status(...)` all surface
     `single_call_c_index_am_tail_fold_attached=false`,
     `single_call_c_index_am_tail_fold_blocker=
     single_call_c_index_am_tail_fold_not_attached`,
     `tail_fold_contract_gap=single_call_c_index_am_tail_fold_not_attached`,
     and
     `final_tail_fold_migration_target=
     single_c_index_am_base_native_tombstone_fold`.
     This keeps native semantic page storage and lightweight multi-delta fold
     lifecycle marked complete while making the remaining final embedded
     index-AM fold merge explicit.
114. A210 now makes realtime model-backed mutable query semantics fail-fast
     instead of silently degrading to eventual behavior. `ii42_index_model_options`
     exposes the `consistency` reloption to the model layer, semantic-delta
     status reports `realtime_semantic_delta_ready` and
     `realtime_semantic_delta_blocker`, and
     `ii42_model_mutable_query_atoms(...)` refuses realtime queries when pending
     semantic debt or unpublished overlay rows would require a base-only
     freshness downgrade. Eventual indexes keep the existing base+tombstone read
     plus maintenance wakeup behavior.
115. A210 extends that realtime semantic freshness proof to the configured text
     product entrypoint. The smoke suite now proves
     `ii42_model_mutable_query_text(...)` reaches the same guard after runtime
     encoding, so SQL callers using the string API cannot bypass the atom-query
     realtime blocker.
116. A210 also aligns aggregate maintenance status with the realtime query
     guard. `ii42_model_mutable_maintenance_status(...)` now treats pending
     semantic debt as a realtime blocker before considering semantic-delta
     materialization, reports `realtime_pending_semantic_rows`, and uses
     `pending_semantic_debt_for_realtime` when operator status would otherwise
     disagree with the query path.
117. A210 moves the configured mutable text-query realtime guard ahead of runtime
     encoding. `ii42_model_mutable_query_text(...)` now checks aggregate
     realtime semantic readiness before calling the shared runtime service, and
     smoke coverage uses a deliberately missing mock fixture to prove the query
     fails on freshness rather than invoking the encoder first. The A172
     runtime-service fixture now repeats the same pending-debt guard with a live
     ONNX-backed model and verifies the shared-runtime success counter is
     unchanged.
118. A210 also moves the atom-query pending-debt guard ahead of overlay access.
     When realtime semantic debt is already known, `ii42_model_mutable_query_atoms(...)`
     now fails before counting or loading the overlay relation; the smoke uses a
     deliberately wrong overlay relation to prove freshness preflight wins over
     overlay schema access.
119. A210 narrows the configured mutable text-query preflight to
     `ii42_model_mutable_realtime_readiness(...)`. The helper reads only index
     model reloptions, semantic debt counters, and semantic-delta currentness; it
     short-circuits before semantic-delta status when eventual policy or pending
     semantic debt already determines the result. It does not read
     deployment/runtime/query-encoder status and does not require a model session.
     `ii42_model_mutable_query_text(...)` now uses that helper before encoding,
     while aggregate maintenance status embeds the same helper result under
     `consistency.realtime_readiness`.
120. A210 makes the product query model-holder boundary explicit. ONNX-backed
     text encoding continues to call `ii42_runtime_service_query_atoms(...)`
     rather than the direct backend-local `ii42_onnxruntime_query_atoms(...)`
     path, and `ii42_model_query_encoder_status(...)` now reports
     `runtime_service_required_for_product_query=true`,
     `backend_local_onnx_fallback_attached=false`, and
     `backend_local_onnx_fallback_blocker=
     product_query_requires_shared_runtime_service`. This is a contract proof,
     not a claim that the future embedded index-AM query encoder is attached.
     The A170/A210 smoke now also verifies the runtime-service failure path does
     not populate `ii42_onnxruntime_cache_state()` in the calling backend.
121. A210 now enforces caller-owned maintenance locks at the locked native
     helper boundary. `ii42_index_maintenance_lock_held(...)` exposes the
     current backend's per-index lock state through the PostgreSQL lock manager,
     and the locked native posting-writer, pre-encoded posting-writer, and
     tail-fold entrypoints fail fast when called without that lock. The public
     C/SPI writer wrapper still acquires/releases the lock for callers; the
     locked helpers are no longer protected only by JSON metadata.
122. A210 closes the direct native tail-fold mutator lock boundary. The base
     `ii42_model_semantic_native_tail_fold(...)` function now also requires the
     caller-owned maintenance lock before reading or mutating the active
     generation, native semantic side pages, tombstone pages, or semantic debt
     rows. The locked C wrapper therefore remains the normal worker bridge, but
     direct SQL calls cannot bypass maintenance ownership.
123. A210 makes native ingestion apply and internal debt-maintain helpers
     lock-owned mutators. Empty-tail apply, encoded empty-tail apply,
     append/merge apply, encoded append/merge apply, and
     `ii42_model_semantic_debt_maintain_internal(...)` now all fail fast unless
     the current backend already holds the per-index maintenance lock. Readiness
     and blocker inspection stays on the non-mutating plan/status functions;
     mutation stays behind the public maintain/writer wrappers or C worker
     lock handoff.
124. A210 brings raw native semantic payload/tail/tombstone page primitives
     under the same maintenance coordination. The C `delta_store/clear`,
     `tail_store/clear`, and `tombstone_store/clear` functions now acquire the
     per-index maintenance lock if the caller does not already hold it, then
     release only the lock they acquired. Existing worker and SQL maintenance
     paths therefore keep one lock scope, while direct owner-only diagnostic
     calls no longer mutate native semantic pages without the same coordination
     lock. Native debt counter/debt-log mirror primitives are intentionally not
     changed in this slice because they also support DML debt bookkeeping.
125. A210 now regression-checks that raw native semantic page primitives really
     respect the maintenance-lock boundary. The native storage smoke opens a
     second backend that holds the per-index maintenance lock, then verifies
     `delta_store`, combined `tail_store`, and `tombstone_clear` all fail with
     the lock-busy error and leave the existing native semantic payload and
     tombstone bytes unchanged. This turns the direct diagnostic page-write
     coordination rule into a repeatable lifecycle invariant instead of only a
     code-level convention.
126. A210 now attaches the configured foreground semantic-debt bridge to the
     index-AM insert path for text-like model-backed indexes. Ordinary inserts
     and changed updates record encode debt with the heap TID-derived document
     key, source text, and `recorded_by=ii42_aminsert`. They do not publish
     native debt-log page bytes in the foreground transaction; the maintenance
     path repairs the native mirror after commit under the per-index
     maintenance lock. This closes the automatic DML-to-debt recording gap
     without leaving non-MVCC native side-page residue after rollback, and
     without claiming final native semantic debt ownership: native-authoritative
     debt/tombstone rows and single-call native posting storage remain in the
     explicit A210 follow-up scope.
127. A210 also connects heap deletes to semantic debt through PostgreSQL's
     index-AM VACUUM path. Because index AMs do not receive a per-row DELETE
     statement callback, `ambulkdelete` now batches exact dead heap TIDs through
     `ii42_model_semantic_debt_record_index_batch(...)` after the VACUUM
     callback confirms them. The rows use `recorded_by=ii42_ambulkdelete` and
     `recording_scope=index_am_vacuum_delete`, then follow the same deferred
     SQL-ledger-to-native-debt-log repair as insert/update encode debt. This
     makes delete convergence automatic while preserving SQL semantics:
     statement-time DELETE marks heap visibility, VACUUM records index delete
     debt, and background semantic maintenance publishes tombstone state. The
     smoke suite now exercises the automatic
     path by letting `ii42_index_maintain_due(...)` consume the VACUUM-origin
     delete debt and verify the resulting tombstones instead of manually
     resolving the debt rows.
128. A210 now makes realtime model-backed DML fail fast before semantic debt is
     queued. If a mutable model-backed index has semantic overlay/debt reloptions
     and a foreground INSERT or changed UPDATE would need semantic encode debt,
     the index AM rejects the write while the synchronous semantic posting writer
     remains unattached. Eventual mode still records the same encode debt and
     converges through maintenance. The A172 runtime-enabled fixture now proves
     these rejected writes do not touch either the shared runtime service or a
     backend-local ONNX session. This keeps `realtime` from becoming
     BM25-fresh/SAE-stale state that only fails later at query time.
129. A210 now locks down the model-backed `manual` lifecycle. Manual DML marks
     the ii42 index stale and records lightweight pending-write/delete counters,
     but it does not queue semantic encode debt or wake semantic maintenance.
     Explicit `ii42_index_maintain(...)` remains the operator-owned convergence
     path and the smoke verifies that stale/pending-write state clears there.
130. A172/A210 now covers public native posting-writer lock contention with a
     real competing backend. The runtime-enabled smoke holds
     `docs_native_body_idx`'s maintenance lock from a second connection, records
     pending native semantic debt, then calls
     `ii42_model_semantic_native_posting_writer_apply(...)` through the public
     C/SPI wrapper. The wrapper must return `maintenance_lock_busy` without
     encoding, mutating native pages, writing generation-table or SQL-overlay
     deltas, touching backend-local ONNX state, or claiming lock ownership. After
     the lock is released, the same pending debt must converge through the
     append/merge native-page route and remain query-visible. This hardens the
     current C/SPI seam while preserving the final-writer truth that
     `single_call_c_index_am_posting_writer_attached` stays false.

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
4. Expand the A173 runtime service after the real model size and query
   concurrency are known:
   - request queue depth and worker-pool sizing beyond the current bounded
     single-slot request handoff;
   - memory accounting;
   - provider fallback from CUDA/CoreML packages to CPU;
   - load failure counters.
5. Extend the A190d text-table generation worker for production-scale corpora:
   - native runtime batch ABI and runtime call amortization;
   - external-scale worker scheduling policy beyond SQL job-level locking;
   - publish transaction with previous generation preserved on failure;
   - retention policy for staging atom tables and build artifacts after
     large-corpus operational testing.
6. Complete the remaining native semantic posting-ingestion path after A210:
   - keep the A200/A210 status contract explicit: native semantic payload
     pages, native tombstone pages, native debt-log pages, native semantic debt
     counter mirrors, and native semantic tail fold are lifecycle-complete and now
     have shared-runtime holder coverage through both operator maintenance and
     automatic `ii42_index_try_maintain(...)`. SQL debt ledgers remain attached
     as the authoritative bridge until final posting ingestion moves fully into
     the index AM;
   - keep the public semantic debt maintenance wrapper aligned with
     `native_semantic_delta_maintenance`; the explicit native-only wrapper is
     now only an operator/testing override, not a separate default route;
   - replace configured foreground semantic debt SQL bridge rows with native
     index-AM semantic debt records. Foreground DML now reaches the configured
     SQL ledger automatically and deliberately defers native debt-log page
     synchronization until post-commit maintenance, so non-MVCC native side
     pages cannot outlive a rolled-back heap transaction. VACUUM exact deletes
     follow the same SQL-ledger-first path for semantic delete debt. Encoded
     native-page apply can resolve consumed SQL debt rows through C/SPI, but
     SQL rows still carry the authoritative lifecycle state until final native
     ownership is promoted;
   - move query-time encoder execution/failure accounting and final semantic
     posting storage behind the new
     `ii42_model_semantic_native_posting_writer_apply(...)` entrypoint, then
     replace that C/SPI body with C/index-AM writer code without changing the
     public writer contract;
   - continue hardening native C lifecycle guards around fold/publish paths;
   - compact SQL overlay/debt into native index-AM storage after rebuild/publish
     finalization is proven;
   - extend the immediate-recovery and VACUUM smoke coverage into a broader
     crash/WAL matrix and large-corpus latency tests.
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
10. Use the A174/A176 benchmark harness for real corpus latency/cost runs by
    passing `--corpus-jsonl`; these runs are engineering/cost evidence only
    unless the corpus has qrels or proxy-qrels.

Near-term recommended order:

1. Finish promoted-model tokenizer/output semantics on top of the A172b decode
   contract.
2. Add a native batch runtime ABI or external-scale controlled scheduler on top
   of the A190d job lock/batch-control path.
3. Replace the A200f SQL bridge/finalizer with the A200g native semantic page
   primitive once query/fold integration is complete.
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
