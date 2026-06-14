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

## A160 Historical Read-Only Query Contract

This section records the A160 read-only query contract that preceded the
current product path. The current product path also supports shared-runtime
`query text -> atoms`, mutable semantic debt maintenance, and product-facing
`ii42_model_search(...)`; see
[Model-Backed Index Quickstart](model-backed-index-quickstart.md) and
[Model-Backed Operations Guide](model-backed-operations-guide.md).

The A160 contract connected index metadata to a precomputed evidence-atom
generation and accepted query atoms directly.

The helper validates generation compatibility before running the scorer. It
rejects missing generation rows, model-id mismatches, atom-space mismatches, and
scoring-profile mismatches.
It also rejects empty atom queries, atom/weight length mismatches, null atom or
weight elements, and non-positive `k`.

Use `ii42_model_index_status(...)` for non-throwing diagnostics during
deployment. It reports index metadata, generation metadata, compatibility
status, compatibility errors, and backend-local generation cache state.

```sql
SELECT *
FROM ii42_model_query_atoms(
    'docs_body_a150_idx'::regclass,
    ARRAY[10, 42, 99]::int4[],
    ARRAY[1.0, 0.7, 0.4]::real[],
    20
);
```

## Historical A150/A160 Scope

The original A150/A160 productization slice was a registry, index-metadata, and
read-only generation-query layer. It deliberately did not execute the encoder
inside PostgreSQL yet. The current product path has since added shared-runtime
text-to-atoms, runtime-backed document generation build helpers, model preload
diagnostics, and mutable semantic debt maintenance on top of this
generation-aware contract.

The runtime boundary is documented in
[`a170-runtime-contract.md`](a170-runtime-contract.md).

For an end-to-end SQL flow using the current model-backed surface, see
[`model-backed-index-quickstart.md`](model-backed-index-quickstart.md).
