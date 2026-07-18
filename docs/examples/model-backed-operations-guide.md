# Unified Semantic Index Operations

The semantic-enabled route is one `ii42` index, not a model service plus a
corpus generation. PostgreSQL owns its complete lifecycle.

## Product Surface

| Operation | Interface |
| --- | --- |
| Build | `CREATE INDEX ... USING ii42 ... WITH (sae = true)` |
| Query | `ii42_search(...)` |
| Inspect | `ii42_index_options(...)`, `ii42_index_status(...)` |
| Maintain | `ii42_index_maintain(...)`, `ii42_index_maintain_due(...)` |
| Rebuild | PostgreSQL `REINDEX` |
| Remove | `ii42_index_drop(...)` or PostgreSQL `DROP INDEX` |

The extension keeps lower-level encoder and payload helpers private. An
application must not create or maintain semantic state outside the index.

## Build Policy

```sql
CREATE INDEX docs_search_idx
ON docs
USING ii42 (body)
WITH (
    sae = true,
    consistency = eventual,
    auto_rebuild_threshold = 1000,
    auto_rebuild_delta_bytes = 50000000,
    auto_preload = 1
);
```

The index uses `ii42.sae_model_path` unless `model_path` is supplied. Optional
`model`, `atom_space`, and `scoring_profile` values are validation overrides;
they must match the model manifest. They do not select another lifecycle.

## Consistency

`realtime` rebuilds and publishes both payloads at transaction completion.
This is simple and exact, but corpus encoding can make write commits expensive.

`eventual` records writes in the normal ii42 delta and pending counters. The
same maintenance worker that converges BM25 also rebuilds the semantic payload.
Until convergence, deleted rows are filtered through the heap; new or changed
semantic content may not be searchable.

`manual` never schedules background convergence. Use it only when an operator
always calls `ii42_index_maintain(...)`.

## CRUD And Rebuild

No application hook is required:

```sql
INSERT INTO docs VALUES (42, 'new semantic document');
UPDATE docs SET body = 'updated semantic document' WHERE id = 42;
DELETE FROM docs WHERE id = 42;
VACUUM docs;
REINDEX INDEX docs_search_idx;
```

The active metapage points to one generation containing the lexical payload,
semantic payload, and ordinal-to-TID map. Publication switches them together;
a query cannot combine payloads from different generations.

## Health

```sql
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Send traffic only when `query_ready` is true. Useful fields include:

- `index_type`: `bm25s` or `bm25s_sae`;
- `sae_enabled`: authoritative route selection;
- `options.payload_owner`: `index_relation` for a model index;
- `options.lifecycle`: `postgresql_index`;
- `semantic.active`, `semantic.generation`, and `semantic.record_count`;
- `blocker` and `status_error`.

## Backup, Restart, And Replication

Semantic bytes live in index pages and follow PostgreSQL WAL, backup, restore,
physical replication, crash recovery, `REINDEX`, and `DROP INDEX`. The model
checkout must also be installed at the configured server path before queries or
rebuilds can encode text.

## Security

Server-local model paths require a superuser-owned index. Grant applications
access to the source relation and `ii42_search(...)`; do not grant lower-level
runtime or payload primitives. The retired split API families are not
executable by `PUBLIC` on a fresh installation.

## Teardown

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

No cleanup job follows the drop because no sidecar object exists.
