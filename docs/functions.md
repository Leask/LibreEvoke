# Functions

This page documents the supported product and operator surface. PostgreSQL
catalog support functions and research primitives are intentionally omitted.

## Product API

The same functions apply to BM25-only and `sae = true` indexes.

| Function | Purpose |
| --- | --- |
| `ii42_search(index_name, query_text, k, ...)` | Application top-k search. The index selects exact BM25 or unified semantic postings. |
| `ii42_index_options(index_name)` | Effective index type, model source, consistency, and ownership. |
| `ii42_index_status(index_name)` | Common readiness gate and payload health. |
| `ii42_index_maintain(index_name)` | Converge pending index state. |
| `ii42_index_maintain_due(max_indexes)` | Maintain due eventual indexes for a scheduler. |
| `ii42_index_drop(index_name)` | Drop the index and every relation-owned payload. |

### Search

```text
ii42_search(
    index_name regclass,
    query_text text,
    k int4 = 10,
    weight_mask real[] = NULL,
    lowercase boolean = NULL,
    stopwords text[] = NULL,
    stem_english boolean = NULL,
    fold_diacritics boolean = NULL
) -> SETOF ii42_result_hit
```

`ii42_result_hit` contains `ctid`, `doc_id`, and `score`. Applications should
join `ctid` to the source relation in the same query.

BM25-only indexes accept the optional normalization arguments. Model indexes
reject them because normalization and weighting belong to the manifest.

### Options

```text
ii42_index_options(index_name regclass) -> jsonb
```

Important keys:

- `index_type`: `bm25s` or `bm25s_sae`;
- `sae_enabled`;
- `consistency`;
- `model_path` and `model_path_source`;
- `atom_space` and `scoring_profile`;
- `payload_owner`: `index_relation` for the advanced route;
- `lifecycle`: `postgresql_index`;
- `semantic_configuration_ready`.

### Status

```text
ii42_index_status(index_name regclass) -> jsonb
```

`query_ready` is the traffic gate. `blocker` and `status_error` describe a
failure. For a semantic-enabled index, `semantic` reports the semantic section
inside the active relation-owned generation and its record count.

### Maintenance

```text
ii42_index_refresh(index_name regclass) -> text
ii42_index_maintain(index_name regclass) -> text
ii42_index_try_maintain(index_name regclass) -> text
ii42_index_touch_maintenance() -> text
ii42_index_maintain_due(max_indexes integer = 1)
    -> TABLE(index_oid regclass, result text)
```

These functions use the same pending counters, maintenance lock, rebuild, and
publication path for both payloads. `ii42_index_refresh(...)` forces a rebuild;
`maintain` follows the configured policy; `try_maintain` is scheduler-safe.

### Drop

```text
ii42_index_drop(index_name regclass) -> jsonb
```

The physical index relation owns every corpus payload. PostgreSQL `DROP INDEX`
is also complete; the wrapper returns structured operation metadata.

## Exact BM25 Support

These helpers expose the lexical engine for diagnostics and SQL composition.
They do not select the product route.

| Function | Purpose |
| --- | --- |
| `ii42_query(...)` | Raw-text exact BM25 query. |
| `ii42_query_tokens(...)` | Exact BM25 over token text. |
| `ii42_query_ids(...)` | Exact BM25 over integer token ids. |
| `ii42_query_prepared(...)` | Execute a prepared exact-BM25 query. |
| `ii42_prepared_query(...)` | Build an index-bound prepared query. |
| `ii42_ranked_query(...)` | Bundle prepared query, order tokens, top-k, and mask. |
| `ii42_filter_query(...)` | Extract the predicate query from a ranked query. |
| `ii42_order_tokens(...)` | Produce tokens for `<=>` ordering. |

Use `ii42_search(...)` in application code unless exact lexical diagnostics are
the explicit goal.

## Index Diagnostics

| Function | Purpose |
| --- | --- |
| `ii42_index_details(index_name)` | Physical pages, documents, pending writes/deletes, delta bytes, and policy. |
| `ii42_index_policy_recommend(index_name, profile)` | Suggested maintenance reloptions. |
| `ii42_generation_cache_preload(index_name)` | Warm the active relation generation. |
| `ii42_generation_cache_state(index_name)` | Text cache status. |
| `ii42_generation_cache_state_json(index_name)` | Structured cache and holder status. |
| `ii42_generation_cache_clear()` | Clear process/shared cache state where allowed. |
| `ii42_index_shared_preload_resident(index_name)` | Check active shared residency. |

## SQL Operators

- `@@` is a document-local raw query predicate.
- `@@@` accepts an explicit prepared query.
- `<=>` is an ordered retrieval surface when PostgreSQL uses an ii42 index.

These operators do not replace `ii42_search(...)` as the application top-k
contract.

## Fusion Helpers

II-42 retains generic score-fusion helpers for applications that explicitly
compose independent result sets. They are not part of the unified model index
and are never called by `sae = true` search.

## Internal Functions

Encoder, payload, runtime, atom-level, and historical generation primitives are
implementation details. Fresh installations do not grant their retired split
families to `PUBLIC`. Their signatures are not a compatibility contract.
