# Model-Backed Operations Guide

This guide covers the current operations path for II-42 BM25+SAE model-backed
indexes, including generation publish/query and the mutable lifecycle eventual mutable
lifecycle.

Current scope:

- server-local model checkout registration;
- precomputed document atom table validation;
- generation publish/delete;
- deployment readiness checks;
- mutable overlay/debt relation setup;
- cache inspection;
- model upgrade and rollback by generation publish.

The validated ONNX smoke path currently uses engineering fixtures. Production
ONNX query execution and runtime-backed document generation use the same shared
runtime service once the extension is built with runtime support and a promoted
model checkout is installed.
Eventual model-backed DML records authoritative SQL semantic debt. Maintenance
then consumes that debt through the normal ii42 sparse-posting lifecycle and
routes model execution through the shared runtime service.

mutable lifecycle mutable maintenance helpers are available. They expose the shared
BM25+SAE lifecycle contract, include relation-owned delta/tombstone overlay
tables, provide semantic debt processing through the existing maintenance
due-helper and background worker path, and keep the shared-holder encoder queue
as the only SAE-specific lifecycle boundary.

## Register A Model

```sql
SELECT ii42_model_create_table('public', 'ii42_models');

SELECT ii42_model_import(
    'public.ii42_models'::regclass,
    '/opt/ii42/models/pplx_sae_candidate',
    '{"stage": "candidate"}'::jsonb
);
```

`ii42_model_import_plan(...)` is the preflight-only form. It reports the
manifest-selected runtime provider, address, parameters, atom space, scoring
profile, and whether the current PostgreSQL build can execute the runtime.

Model registration reads `manifest.json`, validates checkout-local artifacts,
checks SHA-256 digests, and rejects incompatible runtime metadata.

## Create A Model-Backed Index

```sql
SELECT ii42_model_mutable_overlay_create_table(
    'public',
    'docs_body_ii42_overlay'
);

SELECT ii42_model_semantic_debt_create_table(
    'public',
    'docs_body_ii42_debt'
);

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
    semantic_overlay_table = 'public.docs_body_ii42_overlay',
    semantic_debt_table = 'public.docs_body_ii42_debt',
    consistency = 'eventual',
    auto_preload = 1
);
```

## Validate Before Publish

For a precomputed document atom table:

```sql
SELECT ii42_evidence_atom_table_status(
    'docs_body_atoms'::regclass,
    'doc_id'::name,
    'atom_ids'::name,
    'atom_impacts'::name,
    'atom_sources'::name
);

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

Only publish when `can_publish = true`.

## Publish

```sql
SELECT ii42_model_generation_upsert_from_table(
    'docs_body_ii42_idx'::regclass,
    'docs_body_atoms'::regclass,
    'doc_id'::name,
    'atom_ids'::name,
    'atom_impacts'::name,
    128,
    'atom_sources'::name,
    '{"source": "offline-document-encoder"}'::jsonb
);
```

For offline binary generation artifacts:

```sql
SELECT ii42_model_generation_upsert_file(
    'docs_body_ii42_idx'::regclass,
    '/opt/ii42/generations/docs_body_v1.eatmh',
    '{"source": "offline-generation-build"}'::jsonb
);
```

## Check Deployment Readiness

```sql
SELECT ii42_model_deployment_status('docs_body_ii42_idx'::regclass);
```

Use:

- `atom_query_ready` for direct atom-query or external validation traffic;
- `text_query_ready` for product string-query traffic;
- nested `index_status`, `runtime_status`, and `scoring_status` to identify the
  failed layer.

## Check Mutable Maintenance Status

Inspect the mutable lifecycle mutable hybrid maintenance contract:

```sql
SELECT ii42_model_mutable_maintenance_contract();
```

Inspect one model-backed index:

```sql
SELECT ii42_model_mutable_maintenance_status(
    'docs_body_ii42_idx'::regclass
);
```

Current mutable lifecycle status is intentionally conservative:

- it confirms that BM25+SAE uses one whole-index consistency policy;
- it confirms that lexical and semantic debt use the same ii42 maintenance
  scheduler;
- it reports lexical debt from `ii42_index_details(...)`;
- it reports semantic debt from `semantic_debt_table` when the index reloption
  is configured;
- it reports overlay counters from `semantic_overlay_table` when the index
  reloption is configured;
- it marks semantic debt as worker-ready;
- it reports semantic threshold, batch, WAL-backed relation, and
  compaction pressure through `ii42_model_semantic_maintenance_plan(...)`;
- configured foreground semantic-debt recording and retired-generation cleanup
  are available;
- semantic convergence stays on the shared sparse-posting generation path.

Record one document that needs semantic encoding:

```sql
SELECT ii42_model_semantic_debt_record(
    'public.docs_body_ii42_debt'::regclass,
    'docs_body_ii42_idx'::regclass,
    'doc:123',
    'encode',
    NULL::tid,
    'fresh document text to encode',
    NULL,
    '{"source": "foreground-dml"}'::jsonb
);
```

Foreground DML-facing code should prefer the configured mutable lifecycle bridge so it does
not hard-code the debt table:

```sql
SELECT ii42_model_semantic_debt_record_index(
    'docs_body_ii42_idx'::regclass,
    'doc:123',
    'replace',
    NULL::tid,
    'new document text',
    NULL,
    '{"source": "foreground-dml"}'::jsonb
);
```

The record helpers are foreground-safe: they write the authoritative SQL debt
ledger. Normal maintenance then consumes pending rows through
`ii42_index_maintain_due(...)` or `ii42_model_semantic_debt_maintain(...)`.
Rolled-back foreground transactions do not leave semantic overlay or debt rows.

Insert or replace one semantic delta row:

```sql
SELECT ii42_model_mutable_delta_upsert(
    'public.docs_body_ii42_overlay'::regclass,
    'docs_body_ii42_idx'::regclass,
    'doc:123',
    ARRAY[11, 42, 9001]::int4[],
    ARRAY[1.5, 0.8, 0.3]::real[],
    NULL::tid,
    ARRAY[1, 1, 1]::int2[],
    '{"source": "runtime-delta"}'::jsonb
);
```

Tombstone an old base document ordinal:

```sql
SELECT ii42_model_mutable_tombstone(
    'public.docs_body_ii42_overlay'::regclass,
    'docs_body_ii42_idx'::regclass,
    NULL,
    17
);
```

Inspect overlay counters:

```sql
SELECT ii42_model_mutable_overlay_status(
    'public.docs_body_ii42_overlay'::regclass,
    'docs_body_ii42_idx'::regclass
);

SELECT ii42_model_semantic_debt_status(
    'public.docs_body_ii42_debt'::regclass,
    'docs_body_ii42_idx'::regclass
);

SELECT ii42_model_semantic_maintenance_plan(
    'docs_body_ii42_idx'::regclass
);
```

Process pending semantic debt directly:

```sql
SELECT ii42_model_semantic_debt_maintain(
    'docs_body_ii42_idx'::regclass
);
```

Pass an explicit `max_rows` only when an operator wants to override the index
reloption for one maintenance call.

Or let the normal due-helper attempt lexical and semantic maintenance:

```sql
SELECT *
FROM ii42_index_maintain_due(1);
```

Resolve one semantic debt row manually after an external worker encodes or
clears it:

```sql
SELECT ii42_model_semantic_debt_resolve(
    'public.docs_body_ii42_debt'::regclass,
    'docs_body_ii42_idx'::regclass,
    'doc:123',
    'encoded',
    NULL,
    '{"worker": "manual-test"}'::jsonb
);
```

Run the product string-first search path:

```sql
SELECT *
FROM ii42_model_search(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization',
    10
);
```

When the index declares `semantic_overlay_table`, `ii42_model_search(...)`
automatically uses the configured base+delta+tombstone path and returns the
stable product result shape. Use the lower-level mutable helper only when
debugging overlay details such as `doc_key`, `source_kind`, or delta scores:

```sql
SELECT *
FROM ii42_model_mutable_query_text(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization',
    10
);
```

Eventual foreground DML records authoritative SQL debt first, then maintenance
encodes text through the shared holder and publishes ordinary semantic delta
postings. Realtime mode intentionally fails fast until synchronous semantic
posting ownership can satisfy SQL freshness semantics.

Inspect compaction readiness:

```sql
SELECT ii42_model_mutable_compaction_plan(
    'docs_body_ii42_idx'::regclass
);
```

After an offline rebuild publishes a new active generation, clear old overlay
and debt rows for a retired generation:

```sql
SELECT ii42_model_mutable_compaction_finalize(
    'docs_body_ii42_idx'::regclass,
    'docs_body_v1',
    '{"operator": "post-rebuild-cleanup"}'::jsonb
);
```

## Cache And Preload

Inspect model-backed generation cache state through deployment status or:

```sql
SELECT ii42_model_index_status('docs_body_ii42_idx'::regclass);
SELECT * FROM ii42_sae_generation_cache_state();
```

Model-backed generations use the same generation-cache tiers as ordinary II-42
payloads. In a shared-preload deployment, compact EATMH payload bytes can be
published to or attached from the shared resident holder; otherwise the backend
uses the ordinary DSM/backend-local generation-cache fallback for payload bytes.
Runtime model/session ownership is separate and belongs only to the shared
runtime worker.

## Upgrade And Rollback

Upgrade pattern:

1. Register the new model checkout.
2. Build a new document atom table or binary generation.
3. Create or alter an index to point at the new `model`, `model_path`,
   `atom_space`, `scoring_profile`, and `generation_id`.
4. Run `ii42_model_generation_build_plan(...)`.
5. Publish the new generation.
6. Run `ii42_model_deployment_status(...)`.
7. Switch application traffic only after readiness checks pass.

For long generation builds, create an operator-visible job table before the
build starts:

```sql
SELECT ii42_model_generation_build_job_create_table(
    'public',
    'ii42_generation_jobs'
);
```

Record a validated build job from the same preflight inputs:

```sql
SELECT ii42_model_generation_build_job_start(
    'public.ii42_generation_jobs'::regclass,
    'docs_body_ii42_idx'::regclass,
    'docs_body_atoms'::regclass,
    'doc_id'::name,
    'atom_ids'::name,
    'atom_impacts'::name,
    128,
    'atom_sources'::name,
    '{"operator": "online-rebuild"}'::jsonb
);
```

The low-level job helpers do not publish payloads by themselves. They provide a
stable control surface for streaming/resumable builders to report state while
keeping the previous generation active:

```sql
SELECT ii42_model_generation_build_job_update(
    'public.ii42_generation_jobs'::regclass,
    'ii42_12345_67890_1770000000000',
    'running',
    '{"phase": "encoding", "rows_done": 10000}'::jsonb
);

SELECT ii42_model_generation_build_job_status(
    'public.ii42_generation_jobs'::regclass
);
```

For a runtime-backed smoke build, `ii42_model_generation_build_from_text_table`
can encode a source table with the index's configured model runtime and publish
the resulting generation:

ONNX-backed SAE text encoding requires the shared runtime service. Configure
the server with `shared_preload_libraries = 'ii42'` and verify the worker
before running model-backed text query or runtime-backed generation:

```sql
SELECT ii42_runtime_service_status();
SELECT ii42_runtime_loader_status();
```

If `worker_ready` is false, BM25 and precomputed atom queries can still work,
but ONNX-backed `ii42_model_query_text(...)` and text-table generation jobs
must be treated as unavailable. Ordinary SQL backends do not load model
sessions; they call the shared runtime worker.
The direct `ii42_runtime_service_query_atoms(model_path, text)` helper remains
superuser-only because it accepts an arbitrary server-local checkout path.
Granted ordinary roles should use `ii42_model_search(...)` against a
superuser-owned model-backed index. Use lower-level
`ii42_model_query_text(...)` only for diagnostics or integration tests that
need the immutable-generation boundary directly.

```sql
SELECT ii42_model_generation_build_from_text_table(
    'docs_body_ii42_idx'::regclass,
    'public.docs'::regclass,
    'id'::name,
    'body'::name,
    128,
    '{"operator": "runtime-text-build"}'::jsonb
);
```

For an operator-visible runtime-backed build, use the generation text-table job
runner. It creates a job row, records `planned` and `running`, runs the same
runtime-backed text-table builder, publishes the generation, and records the
final `published` state:

```sql
SELECT ii42_model_generation_build_job_run_text_table(
    'public.ii42_generation_jobs'::regclass,
    'docs_body_ii42_idx'::regclass,
    'public.docs'::regclass,
    'id'::name,
    'body'::name,
    128,
    '{"operator": "runtime-text-job-build"}'::jsonb
);
```

This worker is deliberately model-agnostic: it calls the manifest-selected
runtime through `ii42_model_encode_text(...)`. The current implementation is a
row-by-row engineering path suitable for fixtures and controlled builds. The
one-call generation build job runner exposes lifecycle state but is not chunk-resumable.
Use the generation build helpers below for resumable chunk and batch control. Production
hardening still needs real model batching/runtime amortization, large-corpus
stress coverage, safe rollback/retention validation, and final tokenizer/model
artifact semantics.

For a resumable text-table build, start a chunked job first:

```sql
SELECT ii42_model_generation_build_job_start_text_table(
    'public.ii42_generation_jobs'::regclass,
    'docs_body_ii42_idx'::regclass,
    'public.docs'::regclass,
    'id'::name,
    'body'::name,
    128,
    '{"operator": "runtime-text-chunked-build"}'::jsonb
);
```

Then call the chunk runner until the returned state becomes `published`:

```sql
SELECT ii42_model_generation_build_job_run_text_chunk(
    'public.ii42_generation_jobs'::regclass,
    'ii42_text_chunk_12345_67890_1770000000000',
    1000,
    true
);
```

The generation build chunked runner creates a persistent staging atom table in the same
schema as the job table, resumes by the last encoded document id, uses a
job-level advisory lock to skip duplicate workers, and publishes on the final
chunk when `publish_when_complete` is true.

For the hardened generation build control path, use the batch runner. It records runtime
batch sizing, failure policy, cleanup policy, and concurrency behavior in job
metadata:

```sql
SELECT ii42_model_generation_build_job_run_text_batch(
    'public.ii42_generation_jobs'::regclass,
    'ii42_text_chunk_12345_67890_1770000000000',
    5000,
    64,
    true,
    '{"worker": "generation-worker-1"}'::jsonb
);
```

After inspection, drop staging resources for a finished job explicitly:

```sql
SELECT ii42_model_generation_build_job_cleanup(
    'public.ii42_generation_jobs'::regclass,
    'ii42_text_chunk_12345_67890_1770000000000',
    true,
    false
);
```

Rollback pattern:

1. Keep the previous generation row and model checkout on disk.
2. Restore index reloptions or recreate the previous model-backed index.
3. Re-run `ii42_model_deployment_status(...)`.
4. Delete the failed generation only after traffic is stable:

```sql
SELECT ii42_model_generation_delete('docs_body_ii42_idx'::regclass);
```

The read-only generation publish path should keep old working generations
available until a new generation is explicitly validated.
