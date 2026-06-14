# A170 Runtime Contract

A170 is the first productization milestone where II-42 owns query-time
`text -> sparse atoms` execution inside the PostgreSQL extension.

This document is a historical milestone contract. The current product path has
advanced beyond A170 and includes mutable semantic debt maintenance,
shared-holder generation residency, and product-facing
`ii42_model_search(...)`; see
[Model-Backed Index Quickstart](model-backed-index-quickstart.md) and
[Model-Backed Operations Guide](model-backed-operations-guide.md).

The goal is not to add another dense retrieval dependency. Dense models remain
training and evaluation teachers; the product query path should accept a string,
run the configured sparse-atom encoder, and query the model-backed BM25+SAE
generation.

## Runtime Scope

At the A170 milestone, the scope was query-time model execution only. Mutable
SAE generation maintenance and public product APIs were added in later
productization milestones.

Included:

- server-local model checkout loading;
- tokenizer and text normalization from the checkout;
- query text encoding into atom ids and atom weights;
- bounded model/runtime cache;
- deterministic routing into `ii42_model_query_atoms(...)`;
- runtime diagnostics for latency and selected atom count.

Excluded:

- document generation build;
- model training;
- dense vector search;
- mutable delta overlay;
- GPU provider requirements.

## Checkout Layout

The deployable checkout should separate training artifacts from runtime
artifacts:

```text
model-id/
  manifest.json
  encoder/
    model.onnx
    tokenizer.json
    normalizer.json
  sae/
    atom_space.json
  calibration/
    scoring_profile.json
```

The exact filenames can evolve, but the manifest must make the runtime ABI and
artifact checks explicit enough for PostgreSQL to reject incompatible checkouts
before query execution.

## Manifest Fields

A170 should extend the A150 manifest with runtime and compatibility metadata:

```json
{
  "schema_version": 1,
  "api_version": "A170",
  "model_id": "pplx_sae_m160_candidate",
  "encoder_type": "text_to_sae_atoms",
  "runtime": "onnxruntime",
  "runtime_abi": "ii42_onnx_text_atoms_v1",
  "model_format": "onnx",
  "runtime_io": {
    "input_ids": "input_ids",
    "atom_ids": "atom_ids",
    "atom_weights": "atom_weights"
  },
  "runtime_output": {
    "atom_id_dtype": "int64",
    "atom_weight_dtype": "float32",
    "max_atoms": 4096
  },
  "latent_dims": 16384,
  "query_active_default": 96,
  "doc_active_default": 128,
  "index_compatibility": {
    "atom_space": "pplx_sae_m160_atom_space_v1",
    "scoring": "bm25sae_v1"
  },
  "artifacts": {
    "encoder": {
      "path": "encoder/model.onnx",
      "sha256": "<sha256>"
    },
    "tokenizer": {
      "path": "encoder/tokenizer.json",
      "sha256": "<sha256>"
    },
    "scoring_profile": {
      "path": "calibration/scoring_profile.json",
      "sha256": "<sha256>"
    }
  }
}
```

Required A170 validation:

- `runtime` is supported by the installed extension build;
- `runtime_abi` matches the extension runtime ABI;
- referenced artifact paths are relative and stay inside the checkout;
- checksums match the files on disk;
- `index_compatibility.atom_space` matches the generation metadata;
- `index_compatibility.scoring` matches the product scoring profile.

Current implementation status:

- A170 manifests must include `runtime_abi`, `model_format`, `runtime_io`, and
  `artifacts`.
- `ii42_runtime_contract()` exposes the supported runtime ABI list, required
  artifacts, and query atom output shape.
- `ii42_scoring_profile_contract('bm25sae_v1')` exposes the first scoring
  contract shape for product diagnostics.
- `ii42_model_artifact_json(model_path, 'scoring_profile')` reads and validates
  the declared server-local scoring artifact before publish-readiness checks.
- A170 preflight currently accepts only:
  - `runtime = "onnxruntime"`;
  - `runtime_abi = "ii42_onnx_text_atoms_v1"`;
  - `model_format = "onnx"`.
- `runtime_io.input_ids`, `runtime_io.atom_ids`, and
  `runtime_io.atom_weights` must be non-empty tensor names.
- `runtime_output.atom_id_dtype` must be `int64`,
  `runtime_output.atom_weight_dtype` must be `float32`, and
  `runtime_output.max_atoms` must be declared.
- Artifact paths are validated as relative checkout-local paths.
- Artifact SHA-256 checksums are verified during manifest read/register.
- Model-backed query helpers validate generation compatibility before scoring.
  The index and generation metadata must agree on `model_id`, `atom_space`, and
  `scoring_profile`.
- `ii42_model_import_plan(...)` validates a checkout before registration and
  reports runtime provider, address, address type, parameters, IO names, and
  output decoder contract.
- `ii42_model_runtime_options(...)` validates the runtime manifest attached to
  an index and exposes the same provider/address/parameter surface for query
  and generation execution.
- `ii42_model_runtime_decode_contract(...)` exposes the A172b tokenizer,
  normalization, runtime-output decoder, and batch-control shape that the
  runtime will use for `text -> atoms`.
- `ii42_model_runtime_status(...)` exposes the same runtime information without
  throwing on failures, including the nested A172b decode contract.
- `ii42_runtime_loader_status()` probes ONNX Runtime C API availability and
  reports runtime-service state. Product ONNX text encoding requires the shared
  runtime worker; ordinary backends do not hold model sessions.
- `ii42_runtime_service_status()` reports the shared service worker, current
  provider, counters, and whether text encoding is ready.
- `ii42_model_search(...)` is present as the product string-first entrypoint,
  while `ii42_model_query_text(...)` remains the lower-level runtime boundary.
  Current builds support deterministic `runtime = "mock"` fixtures for parity
  tests. ONNX execution requires `shared_preload_libraries = 'ii42'`; without
  the shared service, product text query returns a clear unavailable error.
- Runtime-enabled A172 builds read ONNX input/output tensor names from
  `manifest.runtime_io`, with fixture-compatible defaults as fallback names.
- Runtime-enabled A172 builds support the first limited engineering tokenizer,
  `ii42_token_hash_v1`, from the tokenizer artifact. The runtime creates an
  `int64[1, max_length]` input tensor and decodes `int64` atom ids plus
  `float32` atom weights from ONNX outputs.

## SQL Shape

The product-facing query should be string-first:

```sql
SELECT *
FROM ii42_model_query_text(
    'docs_body_a150_idx'::regclass,
    'neural retrieval for RAG memory',
    20
);
```

The implementation can internally route through:

```text
index metadata -> model checkout -> shared runtime service -> query atoms
    -> ii42_model_query_atoms(...) -> ranked rows
```

`ii42_model_query_atoms(...)` remains a debug and parity helper. It should not
be the primary product API once A170 exists.

## Runtime Service

Product runtime owns model sessions in a shared worker:

- `shared_preload_libraries = 'ii42'` is required for ONNX-backed SAE text
  encoding;
- ordinary SQL backends submit product query-time encode requests through the
  internal shared runtime service path used by `ii42_model_search(...)` and
  `ii42_model_query_text(...)`;
- `ii42_runtime_service_query_atoms(...)` is a superuser-only diagnostic helper
  for directly exercising that shared service with an explicit checkout path;
- the runtime service currently uses the CPU ONNX provider, with future
  accelerator packages named `cuda` and `coreml`;
- if the shared service is unavailable, model-backed SAE text query is
  unavailable rather than falling back to per-backend model loading.
  `scripts/test_a173_runtime_service_required_smoke.py` locks this negative
  path by starting PostgreSQL without `shared_preload_libraries = 'ii42'` and
  verifying that ONNX-backed product search fails before any caller-owned model
  session can be used.

## Error Rules

Runtime failures must produce SQL errors, not backend crashes:

- missing artifact: `ERROR`;
- checksum mismatch: `ERROR`;
- unsupported runtime ABI: `ERROR`;
- tokenizer/model output mismatch: `ERROR`;
- empty atom output: `ERROR` with diagnostics;
- excessive fanout estimate: product policy decision, not a silent failure.

## Acceptance

A170 is accepted when:

- `ii42_model_query_text(...)` returns deterministic top-k results for a small
  fixture generation;
- `ii42_model_query_text(...)` and `ii42_model_query_atoms(...)` agree when the
  same atoms are supplied manually;
- runtime cache state is inspectable;
- query execution uses no pgvector, VectorChord, or external dense retrieval;
- failure cases are covered by smoke tests.

Current builds satisfy the deterministic mock-fixture, metadata failure, ONNX
Runtime C API discovery, A172 tiny ONNX direct-debug execution, and A172c
shared-runtime-service execution parts of this contract. The remaining
engineering work is replacing the tiny constant-output fixture with promoted
model tokenizer semantics and expanding the service from a single request slot
to production queueing.

For a concrete checkout fixture that follows this layout, see
[`a171-runtime-fixture.md`](a171-runtime-fixture.md).

The scoring profile artifact contract is documented in
[`a180-scoring-profile-reference.md`](a180-scoring-profile-reference.md).

## ONNX Runtime Build And Service

Default source builds use `II42_ENABLE_ONNXRUNTIME=auto`: if
`pkg-config libonnxruntime` is available, CPU ONNX Runtime support is compiled
in; otherwise the extension builds without text-runtime execution. To force
runtime support:

```bash
brew install onnxruntime
make II42_ENABLE_ONNXRUNTIME=1
```

This enables C API headers and link flags through `pkg-config libonnxruntime`.
With a `--tiny-onnx` fixture and a PostgreSQL server started with
`shared_preload_libraries = 'ii42'`, `ii42_model_query_text(...)` can execute
ONNX through the shared runtime worker and route returned atoms into the scorer.
The current tokenizer/output decoder is a limited engineering contract, not the
final promoted model tokenizer.

Runtime-enabled builds still expose direct-debug session-cache diagnostics:

```sql
SELECT ii42_onnxruntime_cache_state();
SELECT ii42_onnxruntime_cache_clear();
```

The cache belongs to the shared runtime worker for product text query, or to a
superuser backend that calls `ii42_onnxruntime_query_atoms(...)` directly for
debugging. Ordinary product query backends do not hold ONNX sessions; model
sessions are owned by the runtime worker.

The retention policy is controlled by:

```sql
SET ii42.onnxruntime_session_cache_size = 0; -- cold-load/debug mode
SET ii42.onnxruntime_session_cache_size = 1; -- default runtime-worker cache
SET ii42.onnxruntime_session_cache_size = 4; -- larger direct-debug cache
```

The current upper bound is `16` retained sessions per process. The default
remains `1` until the promoted model artifact gives concrete memory and
concurrency requirements.
