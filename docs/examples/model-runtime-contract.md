# Model Runtime Contract

The product runtime owns `text -> sparse atoms` execution for model-backed
BM25+SAE indexes. Dense retrieval is not part of the SQL query path: query text
is encoded into sparse atoms, then scored against the same II-42 sparse posting
lifecycle used by BM25 and model generations.

## Runtime Ownership

Product text execution requires the shared runtime service:

- `shared_preload_libraries = 'ii42'` is required for ONNX-backed SAE text
  encoding.
- Ordinary SQL backends submit encode requests through the shared runtime
  service used by `ii42_model_search(...)`.
- Model sessions are owned by the shared runtime worker, not by caller
  backends.
- Encode requests enter a bounded shared-memory FIFO queue. When the queue is
  full, caller backends wait for the next free FIFO slot instead of failing on a
  queue timeout.
- If a caller is canceled after enqueue, the request is marked canceled or its
  eventual response is discarded by the runtime worker. A restarted worker turns
  any in-flight request left by the previous worker into an error response, so
  one abandoned request does not stop the FIFO.
- If the shared service is unavailable, SAE text query is unavailable instead
  of loading model sessions in caller backends.
- `ii42_runtime_service_query_atoms(...)` remains a superuser-only diagnostic
  helper because it accepts an explicit server-local checkout path.

## Checkout Runtime Fields

ONNX-backed checkouts must declare the runtime ABI and output decoder:

```json
{
  "api_version": "ii42_model_v1",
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
  "runtime_parameters": {
    "provider": "cpu",
    "cuda_device_id": 0,
    "coreml_flags": 0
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

The manifest validator checks that artifact paths are relative, stay inside the
checkout, and match the declared SHA-256 checksums. Runtime-enabled builds
currently support the engineering tokenizer `ii42_token_hash_v1`; the final
promoted model can replace tokenizer artifacts without changing SQL API shape.
`runtime_parameters.provider` selects the ONNX Runtime execution provider. Use
`cpu` for deterministic default deployment, `cuda` or `coreml` to require an
accelerator provider, and `auto` only when deployment policy explicitly allows
`cuda -> coreml -> cpu` fallback. Runtime diagnostics report both requested and
active provider values.

## Product SQL Shape

Applications should call the string-first product entrypoint:

```sql
SELECT *
FROM ii42_model_search(
    'docs_body_ii42_model_idx'::regclass,
    'neural retrieval for RAG memory',
    20
);
```

The implementation route is:

```text
index metadata -> model checkout -> shared runtime service -> query atoms
    -> shared BM25+SAE sparse posting scorer -> ranked rows
```

`ii42_model_query_text(...)` is the lower-level immutable-generation boundary
used by tests and diagnostics. `ii42_model_query_atoms(...)` is a direct atom
helper for parity and offline atom checks. Neither is the primary product API.

## Diagnostics

Use these checks before running ONNX-backed text query:

```sql
SELECT ii42_runtime_contract();
SELECT ii42_runtime_loader_status();
SELECT ii42_runtime_service_status();
SELECT ii42_model_runtime_status('docs_body_ii42_model_idx'::regclass);
SELECT ii42_model_query_encoder_status('docs_body_ii42_model_idx'::regclass);
```

The readiness contract must report:

- runtime ABI support;
- artifact and tokenizer decode contract;
- shared runtime worker availability;
- no caller-backend model-session ownership;
- no dense vector runtime dependency.

## Failure Rules

Runtime failures produce SQL errors or structured readiness JSON, not backend
crashes:

- missing artifact: `ERROR`;
- checksum mismatch: `ERROR`;
- unsupported runtime ABI: `ERROR`;
- tokenizer/model output mismatch: `ERROR`;
- empty atom output: `ERROR`;
- shared runtime worker unavailable: `ERROR` for product text query;
- direct atom diagnostics remain available when precomputed atoms are supplied.

For a concrete checkout fixture, see
[`model-runtime-fixture.md`](model-runtime-fixture.md). The scoring artifact
contract is documented in
[`scoring-profile-reference.md`](scoring-profile-reference.md).
