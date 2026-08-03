# API Reference

II-42 has one application retrieval API and one index lifecycle. The index
options select exact BM25 or semantic-enabled unified posting internally.

## Application API

### Create

```sql
CREATE INDEX index_name
ON table_name USING ii42 (column_name)
WITH (...);
```

`sae = false` is the default. `sae = true` selects the semantic-enabled
contract and is eventual-only. See [Index Parameters](index-parameters.md).

### Search

```sql
ii42_search(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
```

`ii42_result_hit` contains:

| Field | Meaning |
| --- | --- |
| `ctid` | Physical row identity for joining to the indexed table. |
| `doc_id` | Index-local document slot. Do not persist it as row identity. |
| `score` | Query-time score produced by the selected index contract. |

Example:

```sql
SELECT source.id, source.body, hit.score
FROM ii42_search(
    'docs_body_idx'::regclass,
    'postgres index maintenance',
    20
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

For BM25, omitted normalization arguments inherit the named index options.
For `sae = true`, all BM25-only overrides and `weight_mask` are rejected;
normalization and weighting belong to the model checkout.

The caller needs `SELECT` on the indexed table. `ii42_search(...)` rejects
row-level-security tables and partitioned parent indexes because post-filtered
or independently ranked child top-k results would not be exact.

### Inspect

```sql
ii42_index_options(index_name regclass) RETURNS jsonb
ii42_index_status(index_name regclass) RETURNS jsonb
ii42_index_details(index_name regclass) RETURNS SETOF record
```

- `ii42_index_options(...)` reports effective type, source shape, reloptions,
  and semantic configuration.
- `ii42_index_status(...)` is the application readiness surface. Check
  `query_ready` and `blocker` rather than interpreting internal counters.
- `ii42_index_details(...)` exposes operator-oriented root, mutation,
  maintenance, and builder details.

These functions enforce access to the indexed table. Deep semantic status also
validates server-local model artifacts under the guarded extension-owner
boundary; callers cannot supply arbitrary paths.

### Maintain

```sql
ii42_index_refresh(index_name regclass)
ii42_index_maintain(index_name regclass)
ii42_index_try_maintain(index_name regclass)
ii42_index_maintain_due(max_indexes integer DEFAULT 1)
```

- `ii42_index_maintain(...)` may wait and performs one needed bounded action or
  returns a no-op.
- `ii42_index_try_maintain(...)` avoids waiting on a busy publication boundary
  and returns retryable no-op results when necessary.
- `ii42_index_maintain_due(...)` uses the same native selector for a bounded
  number of automatic-policy indexes. It is revoked from `PUBLIC` and is meant
  for a trusted maintenance role.
- `ii42_index_refresh(...)` is an explicit operator refresh surface. Use
  `REINDEX` when options or model contract changed.

Per-index mutation and maintenance require index ownership. Semantic
completion, sealing, compaction, fold, and reclamation all act on the same
page-native v3 root and linked L0.

### Drop

```sql
ii42_index_drop(index_name regclass) RETURNS jsonb
```

This is the common teardown operation for both modes. It removes the PostgreSQL
index relation through one lifecycle; there is no semantic side object to drop.

## Text Utilities

The public value-local helpers are:

- `ii42_tokenize_text(text, ...)`;
- `ii42_normalize_tokens(text[], ...)`;
- `ii42_highlight(text[] | text | varchar, query_text, ...)`;
- `ii42_snippet(text[] | text | varchar, query_text, ...)`.

They operate on supplied values. They do not perform index retrieval.

## BM25 Planner Surface

BM25 indexes support PostgreSQL operator integration:

- `tokens @@ 'query text'` for `text[]` and `varchar[]` predicates;
- `value @@@ ii42_prepared_query(...)` for owner diagnostics and scalar text;
- `ORDER BY value <=> query_tokens ASC LIMIT k` for index-ordered retrieval.

`@@` is a boolean predicate, not a ranking API. `<=>` has index ranking
semantics only when PostgreSQL chooses an actual `ii42` index scan. Application
code that needs explicit hits and scores should use `ii42_search(...)`.

These operators are BM25 surfaces. They do not dispatch to semantic scoring.

## Owner-Only BM25 Diagnostics

The extension owner can use exact BM25 functions for regression, benchmark,
and implementation diagnostics:

- `ii42_query_ids(...)`;
- `ii42_query_tokens(...)`;
- `ii42_query(...)`;
- `ii42_prepared_query(...)` and `ii42_query_prepared(...)`;
- `ii42_ranked_query(...)`, `ii42_order_tokens(...)`, and local match/score
  helpers;
- field-aware and multi-index composition helpers.

These functions are revoked from `PUBLIC` and reject `sae = true` indexes. They
must not become an alternate application API.

## Owner-Only Fusion Diagnostics

The `ii42_fusion_*` and `ii42_hybrid_*` families are retained for controlled
regression and migration comparisons. They combine already produced candidate
rows and are revoked from `PUBLIC`.

They are not part of semantic-enabled retrieval. A semantic II-42 index stores
lexical and model atoms in one posting relation and scores them in one pass;
it does not execute BM25 plus ANN late fusion.

## Runtime And Residency Diagnostics

Privileged diagnostics include:

```sql
ii42_generation_cache_state(index_name regclass)
ii42_generation_cache_state_json(index_name regclass)
ii42_generation_cache_preload(index_name regclass)
ii42_generation_cache_clear()
ii42_runtime_service_status()
```

The retained `generation_cache` SQL names are compatibility names. On the
current page-native path they report or control checked-root markers, relation
page warming, optional HOT_FOLD residency, bounded workspace, and shared
runtime state. They do not expose a decoded durable index or a second mutation
authority.

`ii42_generation_cache_clear()` is revoked from `PUBLIC`. Clearing disposable
residency may change cold latency but cannot change results.

## Privilege Summary

| Surface | Intended caller |
| --- | --- |
| `ii42_search` | Application role with source-table `SELECT`. |
| Options/status/details | Role allowed to inspect the source relation. |
| Per-index maintenance/drop | Index owner. |
| `ii42_index_maintain_due` | Trusted maintenance role. |
| Text utilities | Application role. |
| Exact BM25, fusion, model, and runtime internals | Extension owner/diagnostics. |

Internal functions ending in `_internal` are implementation boundaries. Do not
grant them to application roles.

## See Also

- [Function Index](functions.md)
- [Query Semantics](query-semantics.md)
- [Index Parameters](index-parameters.md)
- [Index Policy](index-policy.md)
- [Semantic Query API](examples/model-backed-query-api-reference.md)
