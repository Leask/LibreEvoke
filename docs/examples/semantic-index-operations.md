# Semantic Index Operations

An `sae = true` index is one page-native II-42 relation. Lexical and semantic
atoms share one checked root, linked L0, scorer, mutation lifecycle, and
maintenance authority.

## Product Surface

| Operation | Interface |
| --- | --- |
| Build | `CREATE INDEX ... USING ii42 ... WITH (sae = true)` |
| Query | `ii42_search(...)` |
| Inspect | `ii42_index_options(...)`, `ii42_index_status(...)` |
| Maintain | `ii42_index_maintain(...)` |
| Schedule | `ii42_index_maintain_due(...)` |
| Rebuild | PostgreSQL `REINDEX` |
| Remove | `ii42_index_drop(...)` or PostgreSQL `DROP INDEX` |

Applications do not create, publish, or query semantic state separately.
Per-index control functions enforce PostgreSQL ownership. The global scheduler
is revoked from `PUBLIC` and belongs only to a trusted maintenance role.

## Build

Configure the shared runtime before creating the index. Release packages use
their digest-locked milestone checkout unless the index or server selects a
different qualified checkout:

```sql
CREATE INDEX docs_search_idx
ON docs USING ii42 (body)
WITH (
    sae = true,
    consistency = eventual,
    auto_preload = 1
);
```

SAE is eventual-only. Omitting `consistency` selects `eventual`; explicit
`realtime` and `manual` are rejected. BM25-only indexes retain their supported
consistency policies.

Use ordinary `CREATE INDEX` for an offline build. Use PostgreSQL's standard
concurrent form outside an explicit transaction when the table must remain
writable:

```sql
CREATE INDEX CONCURRENTLY docs_search_idx
ON docs USING ii42 (body)
WITH (sae = true);
```

Monitor long builds with `pg_stat_progress_create_index`. The initial build
encodes the complete MVCC snapshot and publishes one checked root. It does not
create an application-visible model object or second index.

## Progressive Consistency

Foreground insert and update perform no document-model inference. They append
exact lexical postings plus semantic-pending document identity to the linked
L0. The committed row is lexical-searchable immediately. Shared workers later
encode a bounded pending batch and append semantic atoms for the same validated
document version.

Query reads the checked root, immutable extents or folds, and the
snapshot-visible linked-L0 projection through one scorer. An update, delete,
`REINDEX`, or model-contract change prevents stale completion from becoming
active.

The worker completes pending semantic work before optional sealing, folding,
and reclamation. Ordinary maintenance processes changed documents only. Full
corpus inference occurs during initial build and explicit `REINDEX`.

## CRUD

No application hook is required:

```sql
INSERT INTO docs VALUES (42, 'new semantic document');
UPDATE docs SET body = 'updated semantic document' WHERE id = 42;
DELETE FROM docs WHERE id = 42;
VACUUM docs;
```

Mutation, semantic completion, dead-tuple retirement, and page reuse all
publish through the relation's document-COW authority. Transaction rollback
cannot expose partial lexical or semantic state.

## Maintenance

```sql
SELECT ii42_index_maintain('docs_search_idx'::regclass);
SELECT ii42_index_try_maintain('docs_search_idx'::regclass);
```

Automatic maintenance uses bounded transactions. It does not rescan the heap
or re-encode unchanged rows. `VACUUM` records reclaimable state; maintenance
advances reader-safe frontiers, reuses retired pages, and truncates obsolete
tail pages when safe.

Model-contract changes fail closed until explicit rebuild:

```sql
REINDEX INDEX docs_search_idx;
```

## Readiness

```sql
SELECT ii42_index_options('docs_search_idx'::regclass);
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Serve queries only when `query_ready` is true. Diagnose:

- index type and `sae_enabled`;
- root and physical-layout validity;
- pending semantic count, age, bytes, and convergence;
- runtime-contract and model-artifact validity;
- active posting and document counts;
- maintenance failures and the reported blocker.

Applications still query only through `ii42_search(...)`. Runtime queue and
worker telemetry are privileged operational diagnostics, not a second API.

If workers are unavailable, committed changes remain lexical-visible and
semantic debt grows within the bounded linked L0. Restore the shared runtime
or run maintenance until completion converges. Search never falls back to an
independent BM25 index.

## Backup And Replication

All durable index state lives in relation pages and follows PostgreSQL WAL,
backup, crash recovery, physical replication, `REINDEX`, and `DROP INDEX`.
Install the same extension package, server configuration, and immutable model
checkout on every node.

The primary is the only writer and root publication authority. A standby replays relation
pages and warms derived shared residency locally; it does not run competing
semantic maintenance while in recovery. After replay, require matching status,
`query_ready = true`, and representative ordered search results before serving
traffic. Logical subscribers build their own index from replicated source
rows.

## Memory And Security

SAE requires `shared_preload_libraries = 'ii42'` and a positive
`ii42.shared_generation_cache_size`. Despite the retained GUC name, this is the
bounded shared runtime and residency arena. Runtime workers own tokenizer and
ONNX sessions; query backends keep only bounded request and scoring scratch.

Server-local model paths require trusted deployment ownership. Grant
applications table access and `ii42_search(...)`; do not grant internal runtime
or payload helpers.

## Teardown

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

The relation owns the complete durable lifecycle, so no separate cleanup job
or external-object removal follows the drop.

See [Semantic Runtime](semantic-runtime.md),
[Shared Runtime And Residency](../shared-runtime-and-residency.md), and
[Maintenance Lifecycle](../maintenance-lifecycle.md).
