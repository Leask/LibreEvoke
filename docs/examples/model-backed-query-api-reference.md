# Model-Backed Query API Reference

This page documents the current II-42 model-backed query API surface for the
BM25+SAE route.

The product target is string-first:

```sql
SELECT *
FROM ii42_model_search(
    'docs_body_ii42_idx'::regclass,
    'neural retrieval for RAG memory',
    20
);
```

Current execution status:

- deterministic `runtime = "mock"` fixtures execute through the text path;
- `runtime = "onnxruntime"` manifests execute in runtime-enabled builds and
  fail with a clear runtime-disabled error in default builds;
- debug/parity callers can supply atoms directly;
- indexes with `semantic_overlay_table` use the mutable base+delta+tombstone
  search route from the product entrypoint;
- no query-time pgvector, VectorChord, or dense retrieval is used by the
  model-backed API.

## Product Text Query

Use `ii42_model_search(...)` for the product-facing string-first path:

```sql
SELECT *
FROM ii42_model_search(
    index_name => 'docs_body_ii42_idx'::regclass,
    query_text => 'CUDA graph neural network optimization',
    k => 20
);
```

Optional candidate restriction:

```sql
SELECT *
FROM ii42_model_search(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization',
    20,
    ARRAY['(0,1)'::tid, '(0,2)'::tid]
);
```

`ii42_model_search(...)` intentionally does not replace the existing
BM25-only `ii42_search(...)` wrapper yet. That keeps current lexical users
stable while model-backed indexes converge.

For mutable model-backed indexes, `ii42_model_search(...)` automatically uses
the configured `semantic_overlay_table` so tombstones and published semantic
delta rows are honored. It still returns the stable product result shape. The
lower-level `ii42_model_query_text(...)` remains an immutable-generation
diagnostic boundary.

## Low-Level Text Query

`ii42_model_query_text(...)` is the lower-level text-to-atoms immutable
generation query boundary used by tests and runtime diagnostics:

```sql
SELECT *
FROM ii42_model_query_text(
    index_name => 'docs_body_ii42_idx'::regclass,
    query_text => 'CUDA graph neural network optimization',
    k => 20
);
```

It accepts the same optional candidate restriction:

```sql
SELECT *
FROM ii42_model_query_text(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization',
    20,
    ARRAY['(0,1)'::tid, '(0,2)'::tid]
);
```

Both text entrypoints currently return the same shape as
`ii42_model_query_atoms(...)`:

- `rank`;
- `ctid`;
- `doc_ord`;
- `score`;
- scoring and traversal diagnostics.

To inspect only the runtime text-to-atoms output without querying a generation,
use:

```sql
SELECT ii42_model_encode_text(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization'
);
```

`ii42_model_search(...)`, `ii42_model_query_text(...)`, and runtime-backed
generation workers share this boundary. That keeps the SQL API model-agnostic:
changing the promoted model should update the checkout manifest/artifacts, not
the query API shape.

## Atom Query

`ii42_model_query_atoms(...)` is the direct atom-entrypoint for debug, parity,
and offline atom-query checks. It is useful for testing generation/scoring
compatibility without executing the text encoder.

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
- active generation exists;
- index/model/generation `model_id`, `atom_space`, and `scoring_profile`
  match.

## Readiness Checks

Use the deployment summary before running production traffic:

```sql
SELECT ii42_model_deployment_status('docs_body_ii42_idx'::regclass);
```

Important fields:

- `atom_query_ready`: generation and scoring are ready for atom queries;
- `text_query_ready`: atom path plus runtime execution are ready for string
  queries;
- `generation_ready`: active compatible generation exists;
- `scoring_ready`: scoring contract, manifest, and artifact are compatible;
- `runtime_ready`: runtime metadata is compatible and executable in this build.

For ONNX manifests, `atom_query_ready` can be true while `text_query_ready`
remains false when runtime execution is not linked, configured, or worker-ready
in the current build.

## Failure Policy

The product query path should fail explicitly when prerequisites are missing:

- missing generation: error from generation lookup;
- incompatible generation metadata: mismatch error;
- invalid query atoms: validation error;
- unsupported runtime: runtime status error;
- ONNX runtime not linked: explicit runtime-enabled-build error.

These are deployment or model-checkout issues, not silent fallbacks to dense
retrieval.
