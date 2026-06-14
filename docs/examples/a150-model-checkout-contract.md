# A150 Model Checkout Contract

A150 is the first API-facing BM25+SAE integration layer. Its product goal is a
string-query interface where PostgreSQL owns the configured model generation,
while the model can still be replaced by registering a new checkout and
building a new generation.

## Checkout Layout

An A150 model checkout is a server-local directory. The first supported file is
`manifest.json`; future runtime files should live under stable subdirectories.

```text
pplx_sae_m150_v1/
  manifest.json
  encoder/
  sae/
  calibration/
```

Minimal manifest:

```json
{
  "schema_version": 1,
  "api_version": "A150",
  "model_id": "pplx_sae_m150_v1",
  "encoder_type": "text_to_sae_atoms",
  "runtime": "onnxruntime",
  "runtime_abi": "ii42_onnx_text_atoms_v1",
  "model_format": "onnx",
  "runtime_parameters": {
    "max_batch_size": 1
  },
  "latent_dims": 16384,
  "query_active": 96,
  "doc_active": 128,
  "index_compatibility": {
    "atom_space": "pplx_sae_m150_atom_space_v1",
    "scoring": "bm25sae_v1"
  }
}
```

The first product-facing validation requires:

- `schema_version`
- `model_id`
- `api_version`
- `encoder_type`
- `runtime`
- `latent_dims`
- `index_compatibility.atom_space`
- `index_compatibility.scoring`

Runtime configuration is model-owned. The manifest may declare
`runtime_parameters` and an optional `runtime_address` or
`runtime_endpoint.url`. If no explicit address is declared, ONNX models use the
server-local `artifacts.encoder.path` inside the checkout. This keeps the SQL
API model-swappable: the product imports a checkout and reads provider,
address, and parameters from the manifest instead of hard-coding one model.

## SQL Contract

Create a model registry table:

```sql
SELECT ii42_model_create_table('public', 'ii42_models');
```

Import or register a checkout. The path is resolved on the database server, not
on the client machine. The first A150 implementation requires superuser for this
step because it reads a server-local manifest file.
For ONNX-backed product search, the model-backed index must also be created by
a superuser. Ordinary SQL roles may query a granted product index, but they
cannot use their own `model_path` reloption to read arbitrary server-local
checkout files through the shared runtime worker.

Use `ii42_model_import(...)` when the manifest should provide `model_id` and
runtime configuration:

```sql
SELECT ii42_model_import(
    'public.ii42_models'::regclass,
    '/opt/ii42/models/pplx_sae_m150_v1',
    '{"stage": "A150"}'::jsonb
);
```

Use `ii42_model_register(...)` when the caller wants to provide the model id
explicitly:

```sql
SELECT ii42_model_register(
    'public.ii42_models'::regclass,
    'pplx_sae_m150_v1',
    '/opt/ii42/models/pplx_sae_m150_v1',
    '{"stage": "A150"}'::jsonb
);
```

Inspect an import before registration:

```sql
SELECT ii42_model_import_plan(
    '/opt/ii42/models/pplx_sae_m150_v1',
    '{"operator_batch_size": 4}'::jsonb
);
```

Attach A150 metadata to a `ii42` index:

```sql
CREATE INDEX docs_body_a150_idx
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

The index metadata and generation metadata must agree before
`ii42_model_query_atoms(...)` will query the generation. Prefer the
model-backed publish helper because it copies the compatibility fields from the
index:

```sql
SELECT ii42_model_generation_upsert(
    'docs_body_a150_idx'::regclass,
    '\x...'::bytea,
    '{"source": "offline-generation-build"}'::jsonb
);
```

The helper stores metadata equivalent to:

```json
{
  "model_id": "pplx_sae_m150_v1",
  "atom_space": "pplx_sae_m150_atom_space_v1",
  "scoring_profile": "bm25sae_v1"
}
```

Inspect the registered model and index attachment:

```sql
SELECT *
FROM ii42_model_list('public.ii42_models'::regclass);

SELECT ii42_index_model_options('docs_body_a150_idx'::regclass);

SELECT ii42_model_generation_options('docs_body_a150_idx'::regclass);

SELECT ii42_model_runtime_options('docs_body_a150_idx'::regclass);

SELECT ii42_model_index_status('docs_body_a150_idx'::regclass);
```

To remove the attached generation:

```sql
SELECT ii42_model_generation_delete('docs_body_a150_idx'::regclass);
```

## Current Runtime And Mutable Path

A150 is now only the model checkout and registry compatibility layer. The
current product path adds shared-runtime text-to-atoms, runtime-backed document
generation build helpers, product-facing `ii42_model_search(...)`, and A211
mutable semantic debt maintenance. For current end-to-end examples, use
[`model-backed-index-quickstart.md`](model-backed-index-quickstart.md) and
[`model-backed-operations-guide.md`](model-backed-operations-guide.md).

The earlier A170 runtime milestone remains available as historical background in
[`a170-runtime-contract.md`](a170-runtime-contract.md), but it is not the active
product lifecycle contract.
