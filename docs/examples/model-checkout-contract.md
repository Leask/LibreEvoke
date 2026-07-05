# Model Checkout Contract

An II-42 model checkout is a server-local directory that describes the
`text -> sparse atoms` runtime and the scoring artifacts required by a
model-backed BM25+SAE index. PostgreSQL imports the checkout metadata, validates
the artifacts, and keeps the SQL API stable while the promoted model changes.

## Checkout Layout

```text
pplx_sae_m150_v1/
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

## Manifest

```json
{
  "schema_version": 1,
  "api_version": "ii42_model_v1",
  "model_id": "pplx_sae_m150_v1",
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
  "runtime_parameters": {
    "provider": "cpu",
    "cuda_device_id": 0,
    "coreml_flags": 0,
    "max_batch_size": 1
  },
  "latent_dims": 16384,
  "query_active": 96,
  "doc_active": 128,
  "index_compatibility": {
    "atom_space": "pplx_sae_m150_atom_space_v1",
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

Required fields:

- `schema_version`
- `api_version`
- `model_id`
- `encoder_type`
- `runtime`
- `latent_dims`
- `index_compatibility.atom_space`
- `index_compatibility.scoring`

ONNX-backed product search additionally requires `runtime_abi`,
`model_format`, `runtime_io`, `runtime_output`, and the declared artifact files.
`runtime_parameters.provider` defaults to `cpu` in generated fixtures. Valid
values are `cpu`, `cuda`, `coreml`, and explicit `auto`. `auto` chooses the
best available provider in `cuda -> coreml -> cpu` order, while explicit
`cuda` or `coreml` fails if that execution provider is unavailable.

Precomputed atom-table deployments may use a runtime-light checkout when the
document and query atoms are produced outside PostgreSQL. P1/M549U uses this
mode first: the checkout still declares `atom_space` and `scoring_profile`
artifacts for compatibility checks, but table-backed publish uses
`ii42_model_generation_build_plan(...)` with
`requires_query_runtime = false`. Text-first `ii42_model_search(...)` remains a
separate runtime packaging task.

## Registry

Create a model registry table:

```sql
SELECT ii42_model_create_table('public', 'ii42_models');
```

Import a checkout using the `model_id` and runtime configuration declared by
the manifest:

```sql
SELECT ii42_model_import(
    'public.ii42_models'::regclass,
    '/opt/ii42/models/pplx_sae_m150_v1',
    '{"stage": "production"}'::jsonb
);
```

Register explicitly when the caller wants to provide the model id:

```sql
SELECT ii42_model_register(
    'public.ii42_models'::regclass,
    'pplx_sae_m150_v1',
    '/opt/ii42/models/pplx_sae_m150_v1',
    '{"stage": "production"}'::jsonb
);
```

These functions read server-local checkout files and therefore require
superuser. Ordinary SQL roles query granted model-backed indexes through
`ii42_model_search(...)`; they do not supply arbitrary `model_path` values.

## Index Attachment

Attach a checkout and generation to a normal `USING ii42` index:

```sql
CREATE INDEX docs_body_ii42_model_idx
ON docs
USING ii42 (body)
WITH (
    model = 'pplx_sae_m150_v1',
    model_path = '/opt/ii42/models/pplx_sae_m150_v1',
    generation_table = 'public.ii42_generations',
    generation_id = 'pplx_sae_m150_v1_docs',
    atom_space = 'pplx_sae_m150_atom_space_v1',
    scoring_profile = 'bm25sae_v1'
);
```

The index metadata and generation metadata must agree on `model_id`,
`atom_space`, and `scoring_profile` before II-42 will query the generation.
Use the model-backed publish helper so compatibility metadata is copied from
the index:

```sql
SELECT ii42_model_generation_upsert(
    'docs_body_ii42_model_idx'::regclass,
    '\x...'::bytea,
    '{"source": "offline-generation-build"}'::jsonb
);
```

Inspect the registered model and index attachment:

```sql
SELECT *
FROM ii42_model_list('public.ii42_models'::regclass);

SELECT ii42_index_model_options('docs_body_ii42_model_idx'::regclass);

SELECT ii42_model_generation_options('docs_body_ii42_model_idx'::regclass);

SELECT ii42_model_runtime_options('docs_body_ii42_model_idx'::regclass);

SELECT ii42_model_index_status('docs_body_ii42_model_idx'::regclass);
```

To remove the attached generation:

```sql
SELECT ii42_model_generation_delete('docs_body_ii42_model_idx'::regclass);
```

For an end-to-end product example, use
[`model-backed-index-quickstart.md`](model-backed-index-quickstart.md). Runtime
fixture details are in
[`model-runtime-fixture.md`](model-runtime-fixture.md).
