# Model-Backed Index Quickstart

This quickstart covers the current II-42 BM25+SAE product path: model
checkout validation, model-backed generation publish/query, shared-runtime
text encoding, and eventual mutable lifecycle. It does not require pgvector,
VectorChord, or query-time dense retrieval.

Current scope:

- model registry and checkout validation;
- model-backed resident generation query;
- direct atom queries are available for deployment and parity validation;
- string-query path validates runtime metadata and routes deterministic mock
  fixtures or ONNX-backed runtime output through the same generation path;
- eventual mutable overlay/debt maintenance shares the normal ii42 sparse
  posting lifecycle;
- ONNX Runtime manifests are accepted by the contract, but ONNX product text
  execution requires CPU runtime support and the shared runtime worker from
  `shared_preload_libraries = 'ii42'`.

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
SELECT ii42_model_import(
    'public.ii42_models'::regclass,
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

The product path accepts a prebuilt evidence-atom payload. The helper writes the
required compatibility metadata from the index.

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

For small deterministic payloads and builder parity checks, PostgreSQL can build
an EATMH001 generation from flat document-vector and impact-head arrays:

```sql
WITH payload AS (
    SELECT ii42_evidence_atom_build_generation(
        32,
        ARRAY['doc-1', 'doc-2']::text[],
        ARRAY['token:rag', 'latent:memory']::text[],
        ARRAY[0, 1]::int2[],
        ARRAY[0, 2, 3]::int4[],
        ARRAY[0, 1, 1]::int4[],
        ARRAY[1.0, 0.4, 0.9]::real[],
        ARRAY[0, 1, 3]::int4[],
        ARRAY[0, 1, 0]::int4[],
        ARRAY[1.0, 0.9, 0.4]::real[]
    ) AS generation
)
SELECT ii42_model_generation_upsert(
    'docs_body_ii42_idx'::regclass,
    generation,
    '{"source": "sql-builder"}'::jsonb
)
FROM payload;
```

This low-level builder intentionally expects already-computed atom ids and
impacts.

For a table of already-encoded documents, use the table-backed builder:

```sql
CREATE TABLE docs_body_atoms (
    doc_id text PRIMARY KEY,
    atom_ids int4[] NOT NULL,
    atom_impacts real[] NOT NULL,
    atom_sources int2[] NOT NULL
);

SELECT ii42_evidence_atom_table_status(
    'docs_body_atoms'::regclass,
    'doc_id'::name,
    'atom_ids'::name,
    'atom_impacts'::name,
    'atom_sources'::name
);

SELECT ii42_model_generation_upsert(
    'docs_body_ii42_idx'::regclass,
    ii42_evidence_atom_build_generation_from_table(
        'docs_body_atoms'::regclass,
        'doc_id'::name,
        'atom_ids'::name,
        'atom_impacts'::name,
        128,
        'atom_sources'::name
    ),
    '{"source": "table-builder"}'::jsonb
);
```

The product helper can build and publish in one call while adding the required
model/index compatibility metadata:

```sql
SELECT ii42_model_generation_upsert_from_table(
    'docs_body_ii42_idx'::regclass,
    'docs_body_atoms'::regclass,
    'doc_id'::name,
    'atom_ids'::name,
    'atom_impacts'::name,
    128,
    'atom_sources'::name,
    '{"source": "table-builder"}'::jsonb
);
```

### P1/M549U Precomputed Atom Mode

P1/M549U should use the same table-backed path. The model-side adaptation is
only the atom compiler and scoring artifact:

```bash
python3 scripts/create_p1_m549u_checkout.py \
    --output /opt/ii42/models/ii42_p1_m549u_v1 \
    --model-id ii42_p1_m549u_v1 \
    --atom-space p1_m549u_signed_coordinate_v1 \
    --bm25-weight 0.10 \
    --sae-weight 0.90 \
    --overwrite

python3 scripts/research_sae_m549u_encode_jsonl.py \
    --input docs.jsonl \
    --output docs.p1_atoms.jsonl \
    --emit-product-atoms \
    --product-atom-active-dims 128
```

The emitted `atom_ids`, `atom_impacts`, and `atom_sources` columns are already
compatible with `ii42_evidence_atom_table_status(...)` and
`ii42_model_generation_upsert_from_table(...)`. The signed-coordinate semantic
atoms use source `1` by default. Positive coordinate `d` maps to atom `2*d`,
negative coordinate `d` maps to atom `2*d+1`, and impact is
`abs(coordinate) * semantic_atom_scale`.

Load the atom JSONL into the existing evidence-atom table contract before
publishing. The loader only validates and stores atoms; it does not create an
index or publish a generation:

```bash
python3 scripts/load_p1_atom_jsonl_to_pg.py \
    --dsn dbname=postgres \
    --schema ii42_p1 \
    --table nfcorpus_p1_a010_atoms \
    --input docs.p1_atoms.jsonl \
    --create-schema \
    --truncate
```

For BEIR-style local schemas built by `build_ii42_beir15_pg.py`, the P1
operator wraps the existing registry, index, build-plan, and publish surfaces:

```bash
python3 scripts/publish_p1_atoms_to_ii42_pg.py \
    --dsn dbname=postgres \
    --dataset nfcorpus \
    --atom-jsonl docs.p1_atoms.jsonl \
    --alpha 0.10 \
    --publish \
    --output /tmp/nfcorpus-p1-a010-publish.json
```

The operator labels fixed alpha values with the same convention as the M601
audit scripts: `0.10` becomes `a010`, and `0.125` becomes `a0125`.

The generated P1 checkout is intentionally runtime-light:
`ii42_model_generation_build_plan(...)` reports `requires_query_runtime=false`
for this table-backed publish path. Text-first `ii42_model_search(...)` needs a
later real runtime artifact; direct validation should use
`ii42_model_query_atoms(...)` with query atoms produced by the same compiler.
That direct atom path validates the semantic generation and query contract; it
does not consume BM25 text evidence, so fixed-alpha P1/BM25 comparisons must
use the native hybrid path described below.
The precomputed generation builder assigns `doc_ord` as
`row_number() OVER (ORDER BY doc_id) - 1`. Matrix evaluators must therefore
derive result doc ids by rebuilding the same `ORDER BY doc_id` mapping for the
published atom table instead of assuming `ctid` is present in
`ii42_model_query_atoms(...)` output.

After query atoms are generated with the same P1 compiler, evaluate the native
index path against the database qrels table:

```bash
python3 scripts/evaluate_p1_native_atoms_pg.py \
    --dsn dbname=postgres \
    --dataset nfcorpus \
    --index-regclass ii42_beir15.docs_nfcorpus_p1_a010_idx \
    --doc-atom-table ii42_p1.nfcorpus_p1_a010_atoms \
    --query-atoms-jsonl queries.p1_atoms.jsonl \
    --output-json /tmp/nfcorpus-p1-a010-native-eval.json \
    --output-md /tmp/nfcorpus-p1-a010-native-eval.md
```

This evaluator is still native-query based: it calls
`ii42_model_query_atoms(...)` and uses PostgreSQL qrels for metrics. It does
not scan the atom JSONL directly as a ranking substitute.

For fixed-alpha P1 (`M549U + BM25`) evaluation, use hybrid mode so the BM25
candidate surface also comes from PostgreSQL:

```bash
python3 scripts/evaluate_p1_native_atoms_pg.py \
    --dsn dbname=postgres \
    --dataset nfcorpus \
    --query-mode hybrid \
    --index-regclass ii42_beir15.docs_nfcorpus_p1_a010_idx \
    --doc-atom-table ii42_p1.nfcorpus_p1_a010_atoms \
    --docs-table ii42_beir15.docs_nfcorpus \
    --bm25-index-regclass ii42_beir15.docs_nfcorpus_bm25_idx \
    --bm25-weight 0.10 \
    --semantic-weight 0.90 \
    --query-atoms-jsonl queries.p1_atoms.jsonl \
    --output-json /tmp/nfcorpus-p1-a010-hybrid-eval.json
```

The surface matrix orchestrator wraps this per-dataset flow and writes macro
tables:

```bash
python3 scripts/run_m603_p1_native_surface_matrix.py \
    --surface shared15 \
    --doc-atom-root /path/to/p1_atom_root \
    --alphas 0.10,0.125 \
    --output-root /tmp/m603-p1-native-shared15
```

Before publishing, inspect the planned build:

```sql
SELECT ii42_model_generation_build_plan(
    'docs_body_ii42_idx'::regclass,
    'docs_body_atoms'::regclass,
    'doc_id'::name,
    'atom_ids'::name,
    'atom_impacts'::name,
    128,
    'atom_sources'::name
);
```

`ii42_model_generation_upsert_from_table(...)` calls
`ii42_evidence_atom_table_status(...)` before building. Invalid atom tables fail
with the same JSON diagnostics that the status function returns. Successful
publishes store the status snapshot in generation metadata under
`atom_table_status`, which makes later `ii42_model_index_status(...)` output
useful for deployment audits.

For controlled runtime-backed builds, encode a text table through the model
runtime and publish the generation in one call:

```sql
SELECT ii42_model_generation_build_from_text_table(
    'docs_body_ii42_idx'::regclass,
    'public.docs'::regclass,
    'id'::name,
    'body'::name,
    128,
    '{"source": "runtime-text-build"}'::jsonb
);
```

This path calls `ii42_model_encode_text(...)` for each source row, so it works
with the same manifest-selected runtime as query-time text search. It is a
row-by-row engineering path; large corpora should use the generation build
chunk/batch job helpers documented in the operations guide for resumable
control and operator-visible progress.

## 5. Inspect Status

```sql
SELECT ii42_index_model_options('docs_body_ii42_idx'::regclass);

SELECT ii42_model_generation_options('docs_body_ii42_idx'::regclass);

SELECT ii42_model_index_status('docs_body_ii42_idx'::regclass);

SELECT ii42_model_runtime_status('docs_body_ii42_idx'::regclass);

SELECT ii42_model_scoring_status('docs_body_ii42_idx'::regclass);

SELECT ii42_model_deployment_status('docs_body_ii42_idx'::regclass);

SELECT ii42_model_artifact_json(
    '/opt/ii42/models/pplx_sae_candidate',
    'scoring_profile'
);

SELECT ii42_runtime_contract();

SELECT ii42_model_import_plan('/opt/ii42/models/pplx_sae_candidate');

SELECT ii42_scoring_profile_contract('bm25sae_v1');

SELECT ii42_runtime_loader_status();
```

Use `ii42_model_deployment_status(...)` as the top-level deployment check. It
summarizes atom-query readiness, text-query readiness, generation readiness,
runtime readiness, and scoring readiness. `ii42_model_index_status(...)` and
`ii42_model_scoring_status(...)` provide the lower-level detail. They return
compatibility state instead of throwing on every mismatch.
`ii42_model_generation_build_plan(...)` is the preferred publish readiness
check for table-backed generations because it combines index, runtime, scoring,
and atom-table diagnostics.
Use `ii42_runtime_loader_status()` and `ii42_runtime_service_status()` to
confirm whether PostgreSQL can see ONNX Runtime and whether the shared runtime
worker is ready. Source builds use `II42_ENABLE_ONNXRUNTIME=auto`: CPU ONNX
Runtime is compiled in when `pkg-config libonnxruntime` is available. Product
text execution still requires the shared runtime service; otherwise SAE text
query is reported unavailable instead of loading the model in the caller
backend.
Provider-aware builds also expose the requested and active ONNX Runtime
provider in `ii42_runtime_service_status()` and direct-debug
`ii42_onnxruntime_query_atoms(...)` diagnostics. Keep production manifests on
`provider = "cpu"` unless the target host has validated `cuda` or `coreml`
with `scripts/test_onnxruntime_provider_matrix.py`.

## 6. Validate With Atoms

```sql
SELECT *
FROM ii42_model_query_atoms(
    'docs_body_ii42_idx'::regclass,
    ARRAY[10, 42, 99]::int4[],
    ARRAY[1.0, 0.7, 0.4]::real[],
    20
);
```

This is a support path for generation/scoring validation when query atoms are
already available. It bypasses the text encoder and is not the recommended
product query route.

The wrapper validates:

- positive `k`;
- non-empty atom arrays;
- matching atom/weight lengths;
- no null atoms or weights;
- generation row exists;
- generation `model_id`, `atom_space`, and `scoring_profile` match the index.

## 7. Query With Text

The product-facing string-first entrypoint is:

```sql
SELECT *
FROM ii42_model_search(
    'docs_body_ii42_idx'::regclass,
    'neural retrieval for RAG memory',
    20
);
```

`ii42_model_query_text(...)` remains available as the lower-level runtime
diagnostic wrapper used by tests and tooling, but new product examples should
prefer `ii42_model_search(...)`.

Current builds support deterministic `runtime = "mock"` fixtures for parity
tests and validate `runtime = "onnxruntime"` manifests. ONNX execution uses the
same function once the runtime-enabled build, shared runtime worker, and model
artifact are installed.

## 8. Delete The Attached Generation

```sql
SELECT ii42_model_generation_delete('docs_body_ii42_idx'::regclass);
```

## Runtime Text Query

Runtime-enabled builds load the configured checkout through the shared runtime
worker and turn query strings into atoms before calling the same model-backed
generation query path.
