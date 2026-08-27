# Getting Started

This guide takes a new user from a table to a searchable II-42 index. The
same SQL API serves exact BM25 and model-assisted sparse retrieval.

## Choose An Index Shape

| Need | Index definition | Notes |
| --- | --- | --- |
| One searchable column, BM25 | `USING ii42 (body)` | Simplest exact lexical route. |
| Several columns as one document, BM25 | `USING ii42 (title, body)` | Columns are fused in definition order. |
| Several BM25 fields with preserved identity | `USING ii42 (title, body) WITH (field_aware = true)` | One index; application search supports equal or explicit field weights. |
| One searchable column, semantic | `USING ii42 (body) WITH (sae = true)` | Unified lexical and semantic postings; eventual-only. |
| Several columns as one semantic document | `USING ii42 (title, body) WITH (sae = true)` | One fused model input and one unified posting document. |
| Several weighted semantic fields | `USING ii42 (title, body) WITH (sae = true, field_aware = true)` | Field-scoped lexical and semantic atoms in one unified index. |

All columns in a multicolumn index must have the same type. Multicolumn
indexes support `text`, `varchar`, `text[]`, or `varchar[]`. `int4[]` is
single-column and BM25-only. `field_aware = true` supports both BM25 and SAE
for homogeneous multicolumn text-like indexes.

Choose one index shape for a production search path. The examples use
different index names so they can also be tried side by side during
evaluation; applications do not need to create every variant.

## 1. Install The Extension

Install a package that matches the PostgreSQL major, operating system, and
architecture, then create the extension in the application database:

```sql
CREATE EXTENSION IF NOT EXISTS ii42;
```

If the extension belongs in a dedicated schema, choose that schema when it is
created. II-42 is intentionally not relocatable later:

```sql
CREATE SCHEMA search_ext;
CREATE EXTENSION ii42 WITH SCHEMA search_ext;
```

The examples below assume the extension is in `public`.

## 2. Create Example Data

```sql
CREATE TABLE docs (
    id bigint PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL
);

INSERT INTO docs (id, title, body) VALUES
    (1, 'PostgreSQL indexes', 'transaction-safe index maintenance'),
    (2, 'Sparse retrieval', 'semantic search with unified postings'),
    (3, 'Cooking', 'pasta with tomato sauce');
```

## 3. Create A BM25 Index

### Single column

```sql
CREATE INDEX docs_body_idx
ON docs USING ii42 (body);
```

The default is exact Lucene-style BM25 with `realtime` consistency.

### Multiple columns fused as one document

```sql
CREATE INDEX docs_text_idx
ON docs USING ii42 (title, body);
```

The columns are tokenized and appended in index-definition order. BM25 sees
one combined document. Use this shape when title and body are parts of the
same logical search text and do not need different weights.

### Multiple fields with preserved identity

```sql
CREATE INDEX docs_fields_idx
ON docs USING ii42 (title, body)
WITH (field_aware = true);
```

This is still one BM25 index. `ii42_search(...)` searches every field with
equal weight by default. Its public field-aware overload selects fields and
weights them explicitly. This mode is not BM25F: document-length normalization
is still calculated over the combined document.

The same option can be added to a semantic index. In that shape lexical atoms
and semantic atoms are both field-scoped and use one native scorer.

## 4. Search An Index

The explicit hit API works for every index shape and SAE mode:

```sql
SELECT source.id, source.title, hit.score
FROM ii42_search(
    'docs_text_idx'::regclass,
    'reliable database search',
    10
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

Join by `ctid` in the same statement. Do not persist `ctid` or the returned
`doc_id` as an application identifier. Use the table primary key after the
join.

BM25 also retains its ordinary single-column PostgreSQL operator scan.
For a field-aware BM25 index, the explicit API accepts fields and weights:

```sql
SELECT source.id, source.title, hit.score
FROM ii42_search(
    'docs_fields_idx'::regclass,
    'reliable database search',
    ARRAY['title', 'body'],
    ARRAY[3.0, 1.0]::real[],
    10
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

For SAE indexes, a field weight multiplies the complete field contribution:
`weight * (BM25 + SAE)`. This remains one posting traversal and one score
accumulator.

## 5. Create A Semantic Index

SAE requires the shared runtime. Release packages include the default model
checkout. Before PostgreSQL starts, configure:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_runtime_size = '64MB'
ii42.runtime_worker_count = 2
```

`64MB` is the minimum runtime example. To keep selected converged indexes in
one shared exact-root fold, reserve a measured GB-scale
`ii42.shared_runtime_size` and create them with `auto_preload > 0`. Indexes
that do not fit continue to use the exact page-native route.

Restart PostgreSQL before creating an SAE index. Runtime workers use the
standard `postgres` database as their connection anchor by default. Set
`ii42.control_database` only if `postgres` is unavailable or a different
stable, connectable database is preferred. Source installs do not download a
model; provision a qualified checkout and set
`ii42.sae_model_path`, or use the per-index `model_path` shown below.

### Single column

```sql
CREATE INDEX docs_semantic_idx
ON docs USING ii42 (body)
WITH (sae = true);
```

### Multiple columns fused as one semantic document

```sql
CREATE INDEX docs_semantic_text_idx
ON docs USING ii42 (title, body)
WITH (sae = true);
```

For scalar text, non-NULL columns are joined in index-definition order to form
one model input. Pretokenized `text[]` or `varchar[]` columns are joined into
one token stream. This fused shape does not preserve field identity. Add
`field_aware = true` to encode each field into its own lexical and semantic
atom namespace while retaining the same index lifecycle.

### Filter-accelerated scope columns

Frequently used exact filter dimensions can be declared as non-scoring
`INCLUDE` columns:

```sql
CREATE INDEX docs_semantic_scope_idx
ON docs USING ii42 (title, body)
INCLUDE (publish_date, categories)
WITH (sae = true, field_aware = true);
```

`title` and `body` remain the only scoring fields. `publish_date` and
`categories` are compiled into scope postings in the same checked root and are
used for exact scalar `eq`/`in`/`range` and array `overlap` filters after the
index has converged. They do not create another index or worker. Other
predicates, and queries while linked L0 is nonempty, use the exact PostgreSQL
predicate path. Updating an included value follows the ordinary index mutation
lifecycle.

Search it with ordinary PostgreSQL predicates and semantic ranking:

```sql
SELECT source.id,
       source.title,
       ii42_search(
           'docs_semantic_scope_idx'::regclass,
           'semantic retrieval'
       ) AS score
FROM docs AS source
WHERE source.publish_date >= DATE '2026-01-01'
  AND source.categories && ARRAY['cs.LG']
ORDER BY score DESC
LIMIT 10;
```

To select a custom checkout for one index:

```sql
CREATE INDEX docs_custom_semantic_idx
ON docs USING ii42 (body)
WITH (
    sae = true,
    model_path = '/opt/ii42/models/search-v1'
);
```

SAE is eventual-only. Omitting `consistency` selects `eventual`; explicit
`realtime` and `manual` are rejected. Foreground `INSERT` and `UPDATE` publish
lexical evidence and semantic-pending identity without running document
inference. Shared workers complete semantic atoms later.

## 6. Check Readiness And Convergence

```sql
SELECT ii42_index_options('docs_semantic_text_idx'::regclass);
SELECT ii42_index_status('docs_semantic_text_idx'::regclass);
```

Require `query_ready = true` before serving traffic. A non-zero semantic
pending count is a valid progressive state as long as status reports no
blocker. The row is lexical-searchable while workers converge semantic state.

An index owner can request one bounded maintenance action:

```sql
SELECT ii42_index_try_maintain('docs_semantic_text_idx'::regclass);
```

The built-in worker normally performs this work automatically. Manual calls
are useful for deployment checks and diagnostics, not as an application write
hook.

## 7. CRUD, Rebuild, And Drop

Ordinary table writes need no II-42-specific call:

```sql
INSERT INTO docs VALUES
    (4, 'Incremental search', 'lexical first semantic completion');

UPDATE docs
SET body = 'bounded convergent semantic maintenance'
WHERE id = 2;

DELETE FROM docs WHERE id = 3;
VACUUM docs;
```

Routine maintenance processes changed document versions only. Use `REINDEX`
after changing a physical index option or model contract, or when an operator
explicitly requests a whole-corpus rebuild:

```sql
REINDEX INDEX docs_semantic_text_idx;
```

Remove either index mode through the same lifecycle:

```sql
SELECT ii42_index_drop('docs_semantic_text_idx'::regclass);
```

## Common Errors

| Error or symptom | What to check |
| --- | --- |
| SAE reports that the shared runtime is unavailable | Configure `shared_preload_libraries`, a positive shared runtime size, and restart PostgreSQL. Also verify that `postgres`, or the optional `ii42.control_database` override, is connectable. |
| Model or artifact mismatch | Poll `ii42_index_status(...)` for bounded readiness, then run `ii42_index_audit(...)` explicitly to verify checkout files and digests on every primary and standby. `REINDEX` if the contract changed. |
| Multicolumn creation is rejected | Use homogeneous `text`, `varchar`, `text[]`, or `varchar[]` columns. |
| `field_aware` creation is rejected | Use more than one homogeneous `text`, `varchar`, `text[]`, or `varchar[]` column. |
| A joined query returns fewer than `k` rows | A SQL filter applied after explicit hit generation did not participate in ranking. On SAE indexes, put the predicate on the base table and use `ORDER BY ii42_search(...) DESC LIMIT k`. |
| Search is rejected on an RLS table or partitioned parent | These shapes cannot provide a safe, globally exact `ii42_search(...)` result in the current release. |

## Next Reading

- [API Reference](api-reference.md)
- [Index Parameters](index-parameters.md)
- [Supported Input Types](input-types.md)
- [Multicolumn Indexes](multicolumn-fusion-indexes.md)
- [Field-Aware Indexes](field-aware-indexes.md)
- [Semantic Operations](examples/semantic-index-operations.md)
- [Query Semantics](query-semantics.md)
