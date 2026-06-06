# A171 Runtime Fixture

A171 is a deployment-contract fixture for the first ONNX Runtime backed
`text -> atoms` path. It is not a promoted model and does not prove ONNX
inference is linked. Its purpose is to make the checkout layout, manifest
checksum rules, runtime ABI, tokenizer placeholders, atom-space metadata, and
scoring-profile artifact concrete.

## Create A Fixture

```bash
python3 scripts/create_a171_runtime_fixture.py \
    --output /tmp/ii42_a171_runtime_fixture \
    --model-id ii42_a171_runtime_fixture \
    --atom-space ii42_a171_fixture_atoms \
    --scoring-profile bm25sae_v1 \
    --overwrite
```

For an A172 executable smoke fixture, add `--tiny-onnx`:

```bash
python3 scripts/create_a171_runtime_fixture.py \
    --output /tmp/ii42_a172_tiny_onnx \
    --model-id ii42_a172_tiny_onnx \
    --atom-space a172_tiny_atoms \
    --scoring-profile bm25sae_v1 \
    --tiny-onnx \
    --overwrite
```

The tiny ONNX fixture ignores the input tensor and returns fixed
`atom_ids = [0, 1, 2]` and `atom_weights = [2.0, 1.0, 0.5]`. It exists only to
verify PostgreSQL ONNX Runtime session/run wiring.

The generated tokenizer artifact uses the limited engineering tokenizer
`ii42_token_hash_v1`: ASCII whitespace tokenization, optional lowercasing, fixed
`max_length`, pad id, and a hash vocabulary. This is deliberately model-agnostic
runtime plumbing, not the final promoted model tokenizer.

Use the runtime-name overrides when validating a non-default model IO contract:

```bash
python3 scripts/create_a171_runtime_fixture.py \
    --output /tmp/ii42_a172_named_io \
    --model-id ii42_a172_named_io \
    --atom-space a172_tiny_atoms \
    --tiny-onnx \
    --runtime-input-name tokens \
    --runtime-atom-ids-name sparse_ids \
    --runtime-atom-weights-name sparse_values \
    --runtime-max-length 4 \
    --runtime-output-max-atoms 8 \
    --overwrite
```

The manifest records these names under `runtime_io`; runtime-enabled A172 builds
use those names when calling ONNX Runtime.

The generated checkout has this shape:

```text
ii42_a171_runtime_fixture/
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

If `--onnx-file` is not supplied, `encoder/model.onnx` is only a placeholder.
The manifest still validates artifact paths and checksums, but
`ii42_model_query_text(...)` must keep returning the runtime-disabled ONNX
preflight error until a real runtime-enabled build and model are installed.

## Runtime Contract

Inspect the runtime ABI contract exposed by the extension:

```sql
SELECT ii42_runtime_contract();
```

The current runtime contract includes:

- `mock` runtime for deterministic parity fixtures;
- `onnxruntime` runtime with `runtime_abi = ii42_onnx_text_atoms_v1`;
- required artifacts: `encoder`, `tokenizer`, `scoring_profile`;
- query output shape: `atoms int4[]`, `weights real[]`;
- `runtime_execution_linked = false` for default builds and `true` for
  runtime-enabled builds.

## Scoring Contract

Inspect the first product scoring contract:

```sql
SELECT ii42_scoring_profile_contract('bm25sae_v1');
```

`bm25sae_v1` defines the supported product shape for BM25+SAE scoring metadata.
The exact learned weights and normalization constants still come from the
promoted model/scoring artifact, but the SQL contract fixes the source classes,
diagnostic names, and the fact that query-time dense retrieval is not a runtime
input.

## Register The Fixture

```sql
SELECT ii42_model_manifest('/tmp/ii42_a171_runtime_fixture');

SELECT ii42_model_register(
    'public.ii42_models'::regclass,
    'ii42_a171_runtime_fixture',
    '/tmp/ii42_a171_runtime_fixture',
    '{"stage": "A171-fixture"}'::jsonb
);
```

After attaching the model to an index, use:

```sql
SELECT ii42_model_runtime_status('docs_body_ii42_idx'::regclass);
SELECT ii42_model_scoring_status('docs_body_ii42_idx'::regclass);
SELECT ii42_model_artifact_json(
    '/tmp/ii42_a171_runtime_fixture',
    'scoring_profile'
);
```

These calls are intended for deployment checks before attempting to publish a
generation or run string queries.

The scoring artifact shape is documented in
[`a180-scoring-profile-reference.md`](a180-scoring-profile-reference.md).
