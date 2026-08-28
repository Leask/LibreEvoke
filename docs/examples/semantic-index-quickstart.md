# Semantic Index Quickstart

A semantic-enabled II-42 index stores lexical and model atoms in one
page-native posting relation. It uses the same search, status, maintenance, and
drop APIs as BM25.

## 1. Configure The Shared Runtime

Official release packages already install the digest-locked milestone checkout
on every node. Configure the server before restart:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_runtime_size = '64MB'
ii42.runtime_worker_count = 2
```

The `64MB` value is a minimal runtime configuration. A deployment may reserve
a GB-scale arena and add `auto_preload > 0` to selected indexes so one
converged exact-root fold is shared by every backend. Oversized or mutable
indexes remain page-native without changing results.

Restart PostgreSQL and create the extension in the application database:

```sql
CREATE EXTENSION ii42;
```

Workers use the standard `postgres` database as their connection anchor. Set
`ii42.control_database` only when it is unavailable or a different stable,
connectable database is preferred.

The effective checkout resolves in this order: per-index `model_path`,
`ii42.sae_model_path` (including its `II42_SAE_MODEL_PATH` process-startup
fallback), then the package milestone. Source installs must provision a
checkout separately.

## 2. Build The Index

```sql
CREATE TABLE docs (
    id bigint PRIMARY KEY,
    body text NOT NULL
);

INSERT INTO docs VALUES
    (1, 'postgres index maintenance and transaction safety'),
    (2, 'semantic retrieval with sparse postings'),
    (3, 'cooking pasta with tomato sauce');

CREATE INDEX docs_search_idx
ON docs USING ii42 (body)
WITH (sae = true);
```

SAE is eventual-only; omitting `consistency` selects `eventual`. Explicit
`realtime` and `manual` are rejected. The initial build encodes the complete
MVCC snapshot, validates the relation closure, and publishes one checked root.

The exact default retains all semantic mass admitted by the model checkout.
The online deployment profile uses `u8` block64 storage while retaining all
admitted semantic mass:

```sql
CREATE INDEX docs_search_online_idx
ON docs USING ii42 (body)
WITH (
    sae = true,
    semantic_impact_precision = 'u8',
    semantic_alpha_mass = 1.0
);
```

For latency- or storage-sensitive, corpus-qualified deployments,
`semantic_alpha_mass = 0.50` selects a separate approximate fast profile:

```sql
CREATE INDEX docs_search_fast_idx
ON docs USING ii42 (body)
WITH (
    sae = true,
    semantic_impact_precision = 'u8',
    semantic_alpha_mass = 0.50
);
```

This profile preserves lexical postings but retains only the shortest
descending semantic-impact prefix reaching half of each field's positive
semantic mass. It can change ranking and recall, so validate it against the
target corpus. The option belongs to the physical generation; changing it
requires `REINDEX`.

The precision and alpha controls are independent approximations. Use `f32`,
`fp16`, or `u8` for semantic posting impacts; all use the same fixed
64-document block geometry and `f32` remains the exact product default. The
online deployment profile is `u8` with alpha `1.0`. Combining `u8` with `0.50`
is an aggressive opt-in profile and must be independently qualified against
the target corpus before promotion.

To encode several homogeneous text-like columns as one document, list them in
index order:

```sql
CREATE TABLE articles (
    id bigint PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL
);

CREATE INDEX articles_search_idx
ON articles USING ii42 (title, body)
WITH (sae = true);
```

The columns form one lexical document and one semantic model input. To preserve
lexical and semantic field identity inside the same unified index, add
`field_aware = true`. The shared runtime batch-encodes each nonempty field and
one `ii42_search(...)` traversal accumulates all selected field-local atoms.
The complete shape matrix is in
[Getting Started](../getting-started.md).

```sql
CREATE INDEX articles_field_search_idx
ON articles USING ii42 (title, body)
WITH (sae = true, field_aware = true);

SELECT *
FROM ii42_search(
    'articles_field_search_idx'::regclass,
    'reliable database search',
    ARRAY['title', 'body'],
    ARRAY[3.0, 1.0]::real[],
    10
);
```

The weight applies to each field's combined lexical and semantic score. Field
encoding is still one bounded worker workflow and publishes one atomic
completion per changed document version.

## 3. Verify Readiness

```sql
SELECT ii42_index_options('docs_search_idx'::regclass);
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Require `query_ready = true`. Fix any reported runtime, model, artifact,
contract, or physical blocker before serving traffic.

## 4. Search

```sql
SELECT source.id, source.body, hit.score
FROM ii42_search(
    'docs_search_idx'::regclass,
    'reliable database search',
    10
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

Applications never call a model-specific query function. `ii42_search(...)`
reads the index contract and dispatches internally.

## 5. Mutate And Converge

```sql
INSERT INTO docs VALUES
    (4, 'incremental inverted index maintenance');

UPDATE docs
SET body = 'bounded semantic index maintenance'
WHERE id = 2;

DELETE FROM docs WHERE id = 3;

SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT ii42_index_try_maintain('docs_search_idx'::regclass);
```

Foreground writes run no document inference. They append exact lexical state
and semantic-pending identity. The row is lexical-searchable after commit;
shared workers later append semantic completion for the same document version.

## 6. Rebuild Or Drop

Use `REINDEX` after changing the model contract or physical reloptions:

```sql
REINDEX INDEX docs_search_idx;
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Drop through the common lifecycle:

```sql
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

See [Semantic Index Operations](semantic-index-operations.md),
[Semantic Model Checkout](semantic-model-checkout.md), and
[Semantic Runtime](semantic-runtime.md).
