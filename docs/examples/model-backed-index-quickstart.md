# Model-Backed Index Quickstart

This quickstart covers the current read-only II-42 BM25+SAE product skeleton.
It does not require pgvector, VectorChord, or query-time dense retrieval.

Current scope:

- A150 model registry and checkout validation;
- A160 model-backed resident generation query;
- query atoms are supplied directly for production parity checks;
- A170 string-query skeleton validates runtime metadata and routes deterministic
  mock fixtures through the same generation path;
- ONNX Runtime manifests are accepted by the contract, but ONNX execution
  requires a runtime-enabled build.

## 1. Create Registry Tables

```sql
CREATE EXTENSION ii42;

SELECT ii42_model_create_table('public', 'ii42_models');
SELECT ii42_sae_generation_create_table('public', 'ii42_generations');
```

## 2. Register A Model Checkout

The path is resolved on the database server and requires superuser at this
stage.

```sql
SELECT ii42_model_register(
    'public.ii42_models'::regclass,
    'pplx_sae_candidate',
    '/opt/ii42/models/pplx_sae_candidate',
    '{"stage": "candidate"}'::jsonb
);
```

## 3. Create A Model-Backed Index

```sql
CREATE INDEX docs_body_ii42_idx
ON docs
USING ii42 (body)
WITH (
    model = 'pplx_sae_candidate',
    model_path = '/opt/ii42/models/pplx_sae_candidate',
    generation_table = 'public.ii42_generations',
    generation_id = 'docs_body_v1',
    atom_space = 'pplx_sae_atom_space_v1',
    scoring_profile = 'bm25sae_v1',
    consistency = 'eventual'
);
```

`atom_space` and `scoring_profile` are part of the safety contract. They must
match the generation metadata before model-backed query helpers will score.

## 4. Publish A Prebuilt Generation

Current A160 accepts a prebuilt evidence-atom payload. The product helper writes
the required compatibility metadata from the index.

```sql
SELECT ii42_model_generation_upsert(
    'docs_body_ii42_idx'::regclass,
    '\x...'::bytea,
    '{"source": "offline-generation-build"}'::jsonb
);
```

For deployment, publish a server-local generation artifact directly:

```sql
SELECT ii42_model_generation_upsert_file(
    'docs_body_ii42_idx'::regclass,
    '/opt/ii42/generations/docs_body_v1.eatmh',
    '{"source": "offline-generation-build"}'::jsonb
);
```

Low-level `ii42_sae_generation_upsert(...)` remains available for debugging,
but it requires callers to provide correct metadata manually.

## 5. Inspect Status

```sql
SELECT ii42_index_model_options('docs_body_ii42_idx'::regclass);

SELECT ii42_model_generation_options('docs_body_ii42_idx'::regclass);

SELECT ii42_model_index_status('docs_body_ii42_idx'::regclass);

SELECT ii42_model_runtime_status('docs_body_ii42_idx'::regclass);

SELECT ii42_runtime_loader_status();
```

Use `ii42_model_index_status(...)` in deployment checks. It returns
compatibility state instead of throwing on every mismatch.
Use `ii42_runtime_loader_status()` to confirm whether the PostgreSQL backend can
see an ONNX Runtime library. Current builds still report
`runtime_execution_linked = false` until the inference path is linked.

## 6. Query With Atoms

```sql
SELECT *
FROM ii42_model_query_atoms(
    'docs_body_ii42_idx'::regclass,
    ARRAY[10, 42, 99]::int4[],
    ARRAY[1.0, 0.7, 0.4]::real[],
    20
);
```

The wrapper validates:

- positive `k`;
- non-empty atom arrays;
- matching atom/weight lengths;
- no null atoms or weights;
- generation row exists;
- generation `model_id`, `atom_space`, and `scoring_profile` match the index.

## 7. Query With Text

The product entrypoint is already reserved:

```sql
SELECT *
FROM ii42_model_query_text(
    'docs_body_ii42_idx'::regclass,
    'neural retrieval for RAG memory',
    20
);
```

Current builds support deterministic `runtime = "mock"` fixtures for parity
tests and validate `runtime = "onnxruntime"` A170 manifests. ONNX execution is
connected through this same function once the runtime-enabled build and model
artifact are installed.

## 8. Delete The Attached Generation

```sql
SELECT ii42_model_generation_delete('docs_body_ii42_idx'::regclass);
```

## Next Milestone

A170 runtime-enabled builds load the configured runtime checkout and turn query
strings into atoms before calling the same model-backed generation query path.
