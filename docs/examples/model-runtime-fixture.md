# Model Runtime Fixture

The runtime fixture creates a small checkout for validating II-42 runtime
plumbing. It is not a promoted model. Its purpose is to make the checkout
layout, artifact checksums, runtime ABI, tokenizer placeholders, atom-space
metadata, and scoring-profile artifact concrete.

## Create A Fixture

```bash
python3 scripts/create_runtime_fixture.py \
    --output /tmp/ii42_runtime_fixture \
    --model-id ii42_runtime_fixture \
    --atom-space ii42_fixture_atoms \
    --scoring-profile bm25sae_v1 \
    --overwrite
```

For an executable ONNX smoke fixture, add `--tiny-onnx`:

```bash
python3 scripts/create_runtime_fixture.py \
    --output /tmp/ii42_tiny_onnx \
    --model-id ii42_tiny_onnx \
    --atom-space ii42_tiny_atoms \
    --scoring-profile bm25sae_v1 \
    --tiny-onnx \
    --overwrite
```

The tiny ONNX fixture ignores the input tensor and returns fixed
`atom_ids = [0, 1, 2]` and `atom_weights = [2.0, 1.0, 0.5]`. It exists only to
verify PostgreSQL ONNX Runtime session/run wiring.

Use runtime-name overrides when validating a non-default model IO contract:

```bash
python3 scripts/create_runtime_fixture.py \
    --output /tmp/ii42_named_io \
    --model-id ii42_named_io \
    --atom-space ii42_tiny_atoms \
    --tiny-onnx \
    --runtime-input-name tokens \
    --runtime-atom-ids-name sparse_ids \
    --runtime-atom-weights-name sparse_values \
    --runtime-max-length 4 \
    --runtime-output-max-atoms 8 \
    --overwrite
```

The generated tokenizer artifact uses the engineering tokenizer
`ii42_token_hash_v1`: ASCII whitespace tokenization, optional lowercasing, fixed
`max_length`, pad id, and a hash vocabulary. This is runtime plumbing, not the
final promoted model tokenizer.

## Generated Layout

```text
ii42_runtime_fixture/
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
The manifest still validates artifact paths and checksums, but ONNX-backed text
query remains unavailable until a runtime-enabled build and real model are
installed.

## Register The Fixture

```sql
SELECT ii42_model_manifest('/tmp/ii42_runtime_fixture');

SELECT ii42_model_register(
    'public.ii42_models'::regclass,
    'ii42_runtime_fixture',
    '/tmp/ii42_runtime_fixture',
    '{"stage": "runtime-fixture"}'::jsonb
);
```

After attaching the model to an index, use:

```sql
SELECT ii42_model_runtime_status('docs_body_ii42_model_idx'::regclass);
SELECT ii42_model_scoring_status('docs_body_ii42_model_idx'::regclass);
SELECT ii42_model_artifact_json(
    '/tmp/ii42_runtime_fixture',
    'scoring_profile'
);
```

For the full runtime rules, see
[`model-runtime-contract.md`](model-runtime-contract.md). The scoring artifact
shape is documented in
[`scoring-profile-reference.md`](scoring-profile-reference.md).
