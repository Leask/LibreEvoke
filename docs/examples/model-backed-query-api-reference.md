# Model-Backed Query API Reference

This page documents the current II-42 model-backed query API for the P2
unified sparse-posting route. Model inference compiles query text into the same
atom space used by the native inverted index; it does not run a separate ANN
or vector-index query.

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
- any mutable-only index reloption activates the complete mutable
  base+delta+tombstone contract at the product entrypoint;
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

Optional generation-ordinal TID map:

```sql
SELECT *
FROM ii42_model_search(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization',
    20,
    ARRAY['(0,1)'::tid, '(0,2)'::tid]
);
```

`doc_tids` is not an arbitrary candidate list. Element `n` maps generation
`doc_ord = n` to a heap TID; a `NULL` element hides that ordinal. Mutable
product callers should normally omit it and let the identity ledger and
tombstones provide current visibility.

`ii42_model_search(...)` intentionally does not replace the existing
BM25-only `ii42_search(...)` wrapper yet. That keeps current lexical users
stable while model-backed indexes converge.

For mutable model-backed indexes, `ii42_model_search(...)` first calls the same
central contract used by deployment readiness. Overlay, debt, identity, and
stable-ID settings are all mandatory once any mutable-only reloption appears.
A current ledger row validates each logical result, while the indexed source
table resolves the current physical `ctid`; this remains correct after HOT and
non-indexed-column updates. The lower-level `ii42_model_query_text(...)`
remains an immutable-generation diagnostic boundary and must not be used as the
mutable product API.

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

It accepts the same optional generation-ordinal TID map:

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

The diagnostic `memory_bytes` field reports the referenced generation or
relation-payload footprint. It is not the backend's incremental RSS for that
query. Use process telemetry or the lifecycle soak for leak and workspace
measurements.

Only `ii42_model_search(...)` promises current mutable source identity. The
diagnostic generation APIs may expose generation-local or absent heap TIDs.
On a mutable product index, a result without a current identity row or current
source row is suppressed rather than falling back to a stale generation TID.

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

SELECT ii42_model_mutable_contract_status(
    'docs_body_ii42_idx'::regclass
);
```

Important fields:

- `atom_query_ready`: generation and scoring are ready for atom queries;
- `text_query_ready`: atom path plus runtime execution are ready for string
  queries;
- `generation_ready`: active compatible generation exists;
- `scoring_ready`: scoring contract, manifest, and artifact are compatible;
- `runtime_ready`: runtime metadata is compatible and executable in this build.
- `mutable_lifecycle_requested`: at least one mutable lifecycle relation is
  configured;
- `mutable_product_ready`: overlay, debt, identity, and stable-ID configuration
  form a complete mutable product contract;
- `mutable_product_blocker`: the precise missing or unavailable lifecycle
  component when mutable readiness is false.

The mutable contract additionally verifies supported sidecar columns and
immediate unique keys. Its source `document_id_column` must be `NOT NULL` and
covered by a valid, immediate, one-key unique index. Typical blockers include
an unconfigured relation, `mutable_lifecycle_relation_unavailable`, an invalid
sidecar table, `document_id_column_nullable`, and
`document_id_column_not_unique`.

For ONNX manifests, `atom_query_ready` can be true while `text_query_ready`
remains false when runtime execution is not linked, configured, or worker-ready
in the current build.

## Failure Policy

The product query path should fail explicitly when prerequisites are missing:

- missing generation: error from generation lookup;
- incompatible generation metadata: mismatch error;
- invalid query atoms: validation error;
- unsupported runtime: runtime status error;
- ONNX runtime not linked: explicit runtime-enabled-build error;
- partial mutable configuration or malformed sidecar: explicit mutable
  contract blocker;
- nullable, non-unique, or deferrable stable ID: explicit stable-ID blocker.

These are deployment or model-checkout issues, not silent fallbacks to dense
retrieval.

For an eventual-consistency mutable index, a missing or stale relation-owned
delta can temporarily use a validated current generation fallback while
maintenance is requested. Realtime consistency fails closed instead. This is
an internal storage recovery path, not a second public query API or a separate
retrieval engine.
