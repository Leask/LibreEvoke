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
| `ii42_index_maintain(index_name)` | As index owner, converge pending index state. |
| `ii42_index_maintain_due(max_indexes)` | As a trusted maintenance role, maintain due automatic-policy indexes. |
| `ii42_index_drop(index_name)` | As index owner, drop the index and every relation-owned payload. |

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

The source relation must be a regular or unlogged table. PostgreSQL may create
an ii42 index on each child of a partitioned table, but the parent index has no
physical generation and is not a globally calibrated search surface.
`ii42_index_status(...)` reports this as
`partitioned_parent_not_supported`; query child indexes independently or use
one unpartitioned search table.

Search, index inspection, and read-only cache diagnostics require `SELECT` on
the indexed source relation. Internal encoder and scorer helpers enforce the
same boundary when invoked directly; they do not provide a privilege bypass.

Source relations with PostgreSQL row-level security enabled fail closed. II-42
does not claim RLS-aware top-k semantics: filtering after ranking can leak the
existence of hidden rows and cannot guarantee `k` visible results.

Batch text encoding is a build/rebuild implementation detail and rejects
callers that do not own the index. Query-time encoding remains single-text and
is reached through `ii42_search(...)`.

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
failure. `generation.primary` reports the exact-BM25 payload or SAE identity
map; `generation.posting` reports the SAE unified posting section. An SAE
primary has `payload_bytes = 0` because no duplicate exact-BM25 index exists.
`generation.contract_signature` identifies the physical build contract.
`runtime_signature_matches` proves that current BM25 scorer/tokenizer options,
or the configured digest-validated SAE checkout, match that active generation.
For convergent segmented storage, `generation.docs` and
`generation.sealed_docs` are explicitly scoped to the sealed generation.
`generation.retirement_statistics = "vacuum_convergent"` means returned rows
follow heap MVCC immediately, while corpus length and document-frequency
contributions from superseded or deleted tuple versions become exact when
`VACUUM (INDEX_CLEANUP ON)` reports those versions to the index access method.
`generation.delta.upserts`, `generation.delta.retirements`, and the matching
`details.pending_*`/`details.delta_*` fields report the exact bounded linked-L0
physical debt. Query visibility still follows PostgreSQL transaction and heap
visibility rules rather than treating every debt record as a visible row.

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
publication path for both index modes. `ii42_index_refresh(...)` forces a
rebuild; `maintain` follows the configured policy; `try_maintain` is
scheduler-safe. `maintain_due` and the built-in worker use the same native
candidate classification, action priority, fairness, and result accounting.

`ii42_index_touch_maintenance()` and `ii42_index_maintain_due(...)` are global
scheduler controls and are not granted to `PUBLIC`. Grant them explicitly only
to a database maintenance role that owns, or is a member of the roles that own,
the target indexes. Per-index refresh/maintain functions still enforce index
ownership.

### Drop

```text
ii42_index_drop(index_name regclass) -> jsonb
```

The physical index relation owns every corpus payload. PostgreSQL `DROP INDEX`
is also complete; the wrapper's compatibility labels report the logical BM25,
mutable, retirement, and unified-posting sections removed from that one
relation. They are not separate indexes, relations, or lifecycles.

## Exact BM25 Support

These owner-only helpers expose the lexical engine for diagnostics and SQL
composition. They are not granted to `PUBLIC` and do not select the product
route.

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

Use `ii42_search(...)` in application code. Exact lexical diagnostics require
the extension owner or an explicit per-function grant.

## Index Diagnostics

| Function | Purpose |
| --- | --- |
| `ii42_index_details(index_name)` | Physical pages, documents, active scoring-payload bytes, and durable linked-L0 write/delete/record/byte debt. |
| `ii42_index_policy_recommend(index_name, profile)` | Suggested legal consistency policy for the stored index type. SAE always recommends eventual; BM25 supports the global `balanced`, `query_first`, and `write_tolerant_query_first` profiles. |
| `ii42_generation_cache_preload(index_name)` | Warm the active relation generation; index owner only. |
| `ii42_generation_cache_state(index_name)` | Text cache status. |
| `ii42_generation_cache_state_json(index_name)` | Structured v3 root, linked-L0, worker, and derived-residency status. |
| `ii42_generation_cache_clear()` | Clear process/shared cache state; superuser only. |
| `ii42_index_shared_preload_resident(index_name)` | Check active shared residency. |

## SQL Operators

- `@@` is a document-local raw query predicate for `text[]` and
  `varchar[]`. Scalar `text` and `varchar` use `@@@` because PostgreSQL
  already defines `text @@ text` with unrelated full-text-search semantics.
- `@@@` is owner-only and accepts an explicit prepared query constructed by
  diagnostic helpers.
- `<=>` is an ordered retrieval surface when PostgreSQL uses an ii42 index.

These operators do not replace `ii42_search(...)` as the application top-k
contract.

## Fusion Helpers

II-42 retains owner-only generic score-fusion helpers for regression and
benchmark composition. They are not granted to `PUBLIC`, are not part of the
unified model index, and are never called by `sae = true` search.

## Internal Functions

Encoder, payload, runtime, and atom-level primitives are implementation
details. Their signatures are not an application contract.
