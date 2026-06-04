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
  "latent_dims": 16384,
  "query_active": 96,
  "doc_active": 128,
  "index_compatibility": {
    "atom_space": "pplx_sae_m150_atom_space_v1",
    "scoring": "bm25sae_v1"
  }
}
```

## SQL Contract

Create a model registry table:

```sql
SELECT ii42_a150_model_create_table('public', 'a150_models');
```

Register a checkout. The path is resolved on the database server, not on the
client machine. The first A150 implementation requires superuser for this step
because it reads a server-local manifest file.

```sql
SELECT ii42_a150_model_register(
    'public.a150_models'::regclass,
    'pplx_sae_m150_v1',
    '/opt/ii42/models/pplx_sae_m150_v1',
    '{"stage": "A150"}'::jsonb
);
```

Attach A150 metadata to a `ii42` index:

```sql
CREATE INDEX docs_body_a150_idx
ON docs
USING ii42 (body)
WITH (
    a150_model = 'pplx_sae_m150_v1',
    a150_model_path = '/opt/ii42/models/pplx_sae_m150_v1',
    a150_generation_table = 'public.a150_generations',
    a150_generation_id = 'pplx_sae_m150_v1_docs'
);
```

Inspect the registered model and index attachment:

```sql
SELECT *
FROM ii42_a150_model_list('public.a150_models'::regclass);

SELECT ii42_a150_index_options('docs_body_a150_idx'::regclass);
```

## Current Scope

This first A150 version is a registry and index-metadata layer. It deliberately
does not execute the encoder inside PostgreSQL yet. Runtime text-to-atoms,
read-only BM25+SAE search, and model preload will be added on top of this
generation-aware contract.
