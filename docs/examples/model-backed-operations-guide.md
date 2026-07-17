# Model-Backed Operations Guide

This guide covers the current operations path for II-42 model-backed indexes,
including generation publication, native query, and the mutable lifecycle.

Current scope:

- server-local model checkout registration;
- precomputed document atom table validation;
- generation publish/delete;
- deployment readiness checks;
- mutable overlay/debt/identity relation setup;
- contract validation and atomic model-index teardown;
- cache inspection;
- model upgrade and rollback by generation publish.

The validated ONNX smoke path currently uses engineering fixtures. Production
ONNX query execution and runtime-backed document generation use the same shared
runtime service once the extension is built with runtime support and a promoted
model checkout is installed.
Eventual model-backed DML records authoritative SQL semantic debt. Maintenance
then consumes that debt through the normal ii42 sparse-posting lifecycle and
routes model execution through the shared runtime service.

Mutable maintenance uses the ordinary ii42/BM25 index lifecycle. The shared
runtime encoder queue is the only model-specific asynchronous boundary. Once
encoded, mutable semantic postings are published as WAL-backed model-delta
pages owned by the ii42 index relation and maintained under its existing
maintenance lock. The SQL overlay remains the authoritative logical-identity
and tombstone map. A generation-table copy is retained temporarily as a safe
rebuild and migration fallback.

The product has one public query entrypoint, `ii42_model_search(...)`, and one
sparse scoring algorithm. Relation pages are the normal mutable-delta source;
the generation copy is an exceptional rebuild fallback, not a second product
route. Do not add a parallel model query API, scorer implementation, or
mutation ledger for an application integration.

This is a lifecycle convergence step, not a claim that every model byte has
already moved into the index relation. The immutable base semantic generation
still uses the generation-table/cache path; the mutable scoring delta is now
relation-owned.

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

SELECT ii42_model_mutable_identity_create_table(
    'public',
    'docs_body_ii42_identity'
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
    document_id_column = 'id',
    document_identity_table = 'public.docs_body_ii42_identity',
    consistency = 'eventual',
    auto_preload = 1
);
```

Create the three sidecar relations through the extension helpers rather than
hand-writing lookalike tables. The source `id` must be `NOT NULL` and covered
by a non-deferrable, one-key unique index. These requirements keep stable-ID
resolution deterministic inside every transaction.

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

SELECT ii42_model_mutable_contract_status(
    'docs_body_ii42_idx'::regclass
);
```

Use:

- `atom_query_ready` for direct atom-query or external validation traffic;
- `text_query_ready` for product string-query traffic;
- `mutable_product_ready` and `mutable_product_blocker` to reject partially
  configured overlay/debt/identity lifecycles;
- nested `index_status`, `runtime_status`, and `scoring_status` to identify the
  failed layer.

The nested `mutable_contract` is the same authority called by
`ii42_model_search(...)`; readiness and runtime cannot disagree. Any
mutable-only reloption requests the full overlay/debt/identity/stable-ID
contract. An orphan maintenance knob or one configured sidecar therefore fails
closed rather than silently selecting immutable search.

## Check Mutable Maintenance Status

Inspect the mutable hybrid maintenance contract:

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

- it confirms that lexical and model-generated postings use one whole-index
  consistency policy;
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
- encoded semantic deltas publish into relation-owned EATMH pages under the
  normal ii42 maintenance lock and WAL lifecycle;
- the generation-table copy is a rebuild/migration fallback, not the normal
  foreground scoring authority.

Inspect the relation-owned payload and the full mutable route:

```sql
SELECT ii42_index_model_delta_status(
    'docs_body_ii42_idx'::regclass
);

SELECT ii42_model_mutable_semantic_delta_status(
    'docs_body_ii42_idx'::regclass
);
```

For a healthy current delta, `relation_model_delta_current` is true and
`foreground_semantic_delta_query_source` is `relation_model_delta`. The status
also carries the overlay-derived signature used to prevent a payload from being
combined with the wrong logical document map.

Immediately after blocking `REINDEX`, a current generation fallback is still
queryable and the source is `generation_table_semantic_delta` until maintenance
republishes the relation payload. `shared_resident_current` is a performance
observation, not a correctness gate: a current signed generation may perform a
bounded cold attach during this exceptional window.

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

Encode failures are retried at most five times. Retryable rows use 5, 10, 20,
and 40 second backoff intervals; the due helper will not spin on a delayed row.
Inspect `pending_ready_tuples`, `pending_retry_tuples`, and `next_retry_at` in
`ii42_model_semantic_debt_status(...)` when diagnosing a quiet worker.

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

When the index declares any mutable-only reloption,
`ii42_model_search(...)` requires the complete contract and uses the configured
base plus relation-owned model-delta and tombstone path. Current identity rows
validate logical IDs, and `document_id_column` resolves their current
source-table heap TIDs. Callers can therefore join the returned `ctid` after
UPDATE, HOT update, or reinsert churn. A missing or malformed sidecar, unstable
ID constraint, current identity, or source row fails closed. Use the lower-level
mutable helper only when debugging details such as `doc_key`, `source_kind`, or
delta scores:

```sql
SELECT *
FROM ii42_model_mutable_query_text(
    'docs_body_ii42_idx'::regclass,
    'CUDA graph neural network optimization',
    10
);
```

Eventual foreground DML records authoritative SQL debt first. Maintenance then
encodes text through the shared holder and publishes the resulting EATMH002
delta both to the index relation and to the compatibility generation row. A
query uses the relation only when its signature exactly matches the current SQL
overlay. Realtime mode intentionally fails fast until synchronous semantic
posting ownership can satisfy SQL freshness semantics.

`document_id_column` is the durable posting identity. It must be unique,
non-null, and stable across an in-place content update. Change a document ID as
a `DELETE` plus `INSERT`, rather than mutating the identity column in place.
Base generation publication atomically synchronizes the configured identity
ledger with live heap TIDs. Content `UPDATE` operations supersede earlier TIDs;
VACUUM-generated delete callbacks only tombstone the current logical version.
The runtime text-table builder holds `SHARE ROW EXCLUSIVE` on the source table
from before its scan through transaction commit, so readers continue but source
INSERT, UPDATE, and DELETE wait until the generation and identity snapshot are
published together.

Model-only indexes store a tiny empty-value TID marker in the physical ii42
delta segment. The marker contributes no P2 score; it exists so VACUUM can
observe and delete documents that otherwise live only in the semantic overlay.
For deterministic operator-driven convergence after deletes, run:

```sql
VACUUM docs;
SELECT ii42_model_semantic_debt_maintain(
    'docs_body_ii42_idx'::regclass
);
```

Normal deployments may delegate the same steps to autovacuum and the ii42
maintenance worker.

Online ii42 maintenance preserves a current relation-owned model delta. A
blocking PostgreSQL `REINDEX` constructs a fresh relation, so the query path
temporarily uses the validated generation-table fallback. The normal ii42
maintenance or preload path observes `needs_publish = true` and republishes the
same signed payload into the new relation. Query results remain stable across
that boundary. The first query after `REINDEX` may perform one bounded cold
generation attach; correctness does not depend on an operator prewarming the
fallback.

Raw relation model-delta status and payload loads require `SELECT` on the
indexed table. Payload publication and clearing require index ownership.
Ordinary product callers should use `ii42_model_search(...)`; the raw payload
functions are support and diagnostic APIs.

A read-only mutable product role needs schema usage and read access to every
configured read authority. For the example above:

```sql
GRANT USAGE ON SCHEMA public TO ii42_app;
GRANT SELECT ON
    public.docs,
    public.ii42_models,
    public.ii42_generations,
    public.docs_body_ii42_overlay,
    public.docs_body_ii42_debt,
    public.docs_body_ii42_identity
TO ii42_app;
```

Keep these relations in a schema that untrusted roles cannot modify. Query
roles need no publication, clear, maintenance, or arbitrary model-path
privilege. Index ownership and operational mutation should remain with the
service owner.

Model and generation publication hot-load without restarting PostgreSQL. An
extension dylib upgrade is different: when ii42 is configured in
`shared_preload_libraries`, restart PostgreSQL before installing or using the
new SQL extension version so every process runs the matching native ABI.

Inspect compaction readiness:

```sql
SELECT ii42_model_mutable_compaction_plan(
    'docs_body_ii42_idx'::regclass
);
```

After an offline rebuild publishes a new active generation, clear old overlay
and debt rows for a retired generation. Finalization also refreshes the stable
identity ledger and removes semantic-delta generations derived from retired
base generations:

```sql
SELECT ii42_model_mutable_compaction_finalize(
    'docs_body_ii42_idx'::regclass,
    'docs_body_v1',
    '{"operator": "post-rebuild-cleanup"}'::jsonb
);
```

For a precomputed atom-table or binary generation, the operator must provide
the equivalent source-snapshot boundary: hold `SHARE ROW EXCLUSIVE` on the
indexed source relation while switching `generation_id` and calling the
finalizer. The runtime text-table builder applies this lock automatically.

## Drop A Model-Backed Index

Use the lifecycle-aware teardown entrypoint:

```sql
SELECT ii42_model_drop_index('docs_body_ii42_idx'::regclass);
```

The function atomically drops the index, removes rows owned by its old OID from
the configured overlay, debt, and identity relations, and deletes its derived
semantic-delta generation. It deliberately preserves the immutable base
generation because a generation table can be shared and retained for rollback.
The helper tolerates an already-missing sidecar during recovery; any cleanup
permission or execution failure rolls the index drop back.

This is blocking schema DDL. Serialize it with `ALTER INDEX`, rename, `REINDEX`,
or another drop targeting the same index; do not run competing schema changes
against the lifecycle helper.

Do not use plain `DROP INDEX` as the normal model-index teardown. PostgreSQL
will remove the relation and its model-delta pages, but sidecar rows are keyed
by the old OID and cannot be inferred from reloption text after the relation is
gone. Sidecar tables themselves are shared lifecycle containers and remain in
place until the deployment explicitly retires them.

## Cache And Preload

Inspect model-backed generation cache state through deployment status or:

```sql
SELECT ii42_model_index_status('docs_body_ii42_idx'::regclass);
SELECT * FROM ii42_sae_generation_cache_state();
```

Immutable model-backed generations and compatibility fallback copies use the
same generation-cache tiers as ordinary II-42 payloads. Mutable model-delta
scoring validates relation metadata and reads only needed pages; it neither
materializes the whole relation payload nor requires shared-resident admission.
In a shared-preload deployment, the compatibility copy may still be published
to or attached from the shared holder. A valid cold copy can also be attached
once after relation loss, such as `REINDEX`. Runtime model/session ownership is
separate and belongs only to the shared runtime worker.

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
