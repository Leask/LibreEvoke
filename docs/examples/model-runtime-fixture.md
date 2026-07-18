# Model Runtime Fixture

The fixture generator creates a small checkout for runtime and lifecycle tests.
It is not a promoted model.

```bash
python3 scripts/create_runtime_fixture.py \
    --output /tmp/ii42_tiny_onnx \
    --model-id ii42_tiny_onnx \
    --atom-space ii42_tiny_atoms \
    --scoring-profile bm25sae_v1 \
    --tiny-onnx \
    --overwrite
```

Use the checkout exactly like a production model:

```sql
CREATE INDEX docs_fixture_idx
ON docs USING ii42 (body)
WITH (sae = true, model_path = '/tmp/ii42_tiny_onnx');

SELECT ii42_index_status('docs_fixture_idx'::regclass);
SELECT * FROM ii42_search('docs_fixture_idx'::regclass, 'fixture query', 5);
SELECT ii42_index_drop('docs_fixture_idx'::regclass);
```

The tiny fixture returns deterministic atoms and verifies runtime plumbing,
automatic corpus encoding, relation-owned payload publication, and teardown.
No registry or corpus-generation object is required.
