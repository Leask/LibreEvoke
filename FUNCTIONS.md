# Function Surface

This file inventories the supported SQL function surface declared by
`sql/psql_bm25s--0.3.2.sql`.

It includes user-facing APIs, ops helpers, operator support functions, and
PostgreSQL type/access-method internals that remain catalog-visible. It
intentionally excludes raw payload and standalone value-index diagnostics
that are no longer registered as supported SQL functions.

Exposure levels used below:

- `public`: supported user-facing SQL API.
- `ops`: supported administrative or diagnostic API.
- `support`: PostgreSQL operator, type, or access-method support surface. It
  may still be SQL-visible because PostgreSQL resolves it through catalogs, but
  users should not call it directly.

## Retained Catalog Internals

Some objects cannot be hidden completely without a larger storage/type or
operator redesign:

| Object | Current Status | Why It Remains | Future Plan |
|---|---|---|---|
| `psql_bm25s_handler` | `support` | PostgreSQL needs the access-method handler to create and use `USING psql_bm25s` indexes. | Keep catalog-visible; do not document as user API. |
| `psql_bm25s_in`, `psql_bm25s_out`, `psql_bm25s_recv`, `psql_bm25s_send` | `support` | PostgreSQL custom type I/O functions must be catalog-visible for `psql_bm25s_index`. | Keep until a larger storage/type cleanup removes or replaces the SQL type. |
| Operator support functions | `support` | `<=>`, `@@`, `@@@`, and opclasses resolve their backing functions through PostgreSQL catalogs. | Keep catalog-visible for now; consider internal naming/schema cleanup only if it does not complicate operator resolution. |
| `psql_bm25s_index` type | `support` | The serialized payload representation is still used by type I/O and historical upgrade paths. | Keep as an internal catalog type for now; revisit after raw payload SQL functions stay removed for a release cycle. |

## Cleanup Notes

Removed in this pass:

- `psql_bm25s_result`
- `psql_bm25s_search_ids_result`
- `psql_bm25s_search_tokens_result`
- `psql_bm25s_search_query_result`
- `psql_bm25s_search_query_result_cfg`
- `psql_bm25s_search_prepared_query_result`
- `psql_bm25s_search_result`
- `psql_bm25s_fuse_results`
- `psql_bm25s_match_query_tokens`
- `psql_bm25s_score_query_tokens`

Remaining cleanup candidates:

| Area | Candidate Count | Current Role | Cleanup Plan |
|---|---:|---|---|
| Search aliases | 7 overloads | `psql_bm25s_search`, `psql_bm25s_hits`, and `psql_bm25s_query_hits` overlap with the explicit `psql_bm25s_search_*` rowset APIs. | Keep for now because they are ergonomic user-facing aliases. If the API needs another reduction pass, prefer explicit `psql_bm25s_search_ids`, `psql_bm25s_search_tokens`, `psql_bm25s_search_query`, and `psql_bm25s_search_prepared_query`. |
| Query builder aliases | 5 overloads | `psql_bm25s_query`, `psql_bm25s_ranked_query`, `psql_bm25s_filter_query`, and `psql_bm25s_order_tokens` support compact SQL and operator composition. | Review after operator semantics settle. Some can move from public docs to support docs, but removing them may make `@@@` / `<=>` workflows less discoverable. |
| Ops diagnostics | 2 functions | `psql_bm25s_index_maintenance_policy_details` and `psql_bm25s_recommend_maintenance_policy` are convenience diagnostics. | Candidate for consolidation if operational docs stop using them. They do not affect query performance. |

## Result Types

| Type | Structure | Used By | Notes |
|---|---|---|---|
| `psql_bm25s_hit` | `(ctid tid, doc_id int4, score real)` | table search and fusion | Main rowset search result type. |
| `psql_bm25s_prepared_query` | `(index_name regclass, query_text text, lowercase bool, stopwords text[], stem_english bool, fold_diacritics bool)` | prepared query helpers | Carries query text plus index-bound tokenizer options. |
| `psql_bm25s_ranked_query` | `(prepared_query, order_tokens text[], k int4, weight_mask real[])` | filtered/ranked helpers | Bundles filter and order state. |
| `psql_bm25s_weighted_query` | `(prepared_query, weight real)` | weighted fusion | Query plus weight. |
| `psql_bm25s_field_query` | `(field_name text, weighted_query)` | field-aware fusion helpers | Field label plus weighted query. |
| `psql_bm25s_hybrid_candidate` | `(source_name text, ctid tid, raw_value real, source_rank int4, weight real, normalizer text, direction text)` | hybrid fusion | Generic BM25/vector/rank candidate. |
| `psql_bm25s_hybrid_hit` | `(ctid tid, score real, source_count int4, source_names text[], raw_values real[], normalized_scores real[], weighted_scores real[], ranks int4[])` | hybrid fusion | Fused result plus source details. |

## Exact BM25 Retrieval

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_search_ids` | `(index_name regclass, query_ids int4[], k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Exact BM25 top-k over token ids. | `int4[]` table indexes. |
| `psql_bm25s_search_tokens` | `(index_name regclass, query_tokens text[], k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Exact BM25 top-k over token text. | `text[]` / `varchar[]` table indexes and simple fusion indexes. |
| `psql_bm25s_search_query` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Raw text query using index text options. | Text-backed table indexes. |
| `psql_bm25s_search_query_cfg` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `SETOF psql_bm25s_hit` | Raw text query with explicit tokenization options. | Text-backed indexes when options are supplied directly. |
| `psql_bm25s_search_prepared_query` | `(prepared_query psql_bm25s_prepared_query, k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Execute a prepared query. | Prepared-query retrieval. |
| `psql_bm25s_search` | `(prepared_query psql_bm25s_prepared_query, k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Short alias for prepared-query search. | Convenience retrieval. |
| `psql_bm25s_search` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_hit` | Short raw-text search entry point. | Convenience retrieval. |
| `psql_bm25s_search` | `(ranked_query psql_bm25s_ranked_query)` | `SETOF psql_bm25s_hit` | Execute a ranked query object. | Filtered/ranked query workflows. |
| `psql_bm25s_hits` | `(prepared_query psql_bm25s_prepared_query, k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Search alias emphasizing scored hits. | SQL composition. |
| `psql_bm25s_hits` | `(ranked_query psql_bm25s_ranked_query)` | `SETOF psql_bm25s_hit` | Ranked-query hit rows. | SQL composition. |
| `psql_bm25s_hits` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_hit` | Raw-text hit rows. | SQL composition. |
| `psql_bm25s_query_hits` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_hit` | Explicit raw-query hit rows. | SQL composition. |

## Field-Aware Physical Multicolumn

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_search_field_tokens` | `(index_name regclass, query_tokens text[], field_names text[], weights real[] = NULL, k int4 = 10)` | `SETOF psql_bm25s_hit` | Search a field-aware physical index with field subset and weights. | `field_aware = true` multicolumn indexes. |
| `psql_bm25s_search_fields_physical` | `(index_name regclass, query_text text, field_names text[], weights real[] = NULL, k int4 = 10)` | `SETOF psql_bm25s_hit` | Raw-text wrapper over field-aware physical search. | `field_aware = true` multicolumn indexes. |

## Prepared / Ranked Query Builders

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_prepare_query` | `(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_prepared_query` | Build an index-bound prepared query. | Query construction. |
| `psql_bm25s_query` | `(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_prepared_query` | Short alias for prepared query construction. | Query construction. |
| `psql_bm25s_ranked_query` | `(prepared_query psql_bm25s_prepared_query, k int4 = 10, weight_mask real[] = NULL)` | `psql_bm25s_ranked_query` | Package prepared query, order tokens, top-k, and mask. | Filtered/ranked SQL. |
| `psql_bm25s_ranked_query` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_ranked_query` | Build ranked query from raw text. | Filtered/ranked SQL. |
| `psql_bm25s_filter_query` | `(ranked_query psql_bm25s_ranked_query)` | `psql_bm25s_prepared_query` | Extract the predicate side of a ranked query. | `@@@` predicate helpers. |
| `psql_bm25s_order_tokens` | `(prepared_query psql_bm25s_prepared_query)` | `text[]` | Produce order tokens from a prepared query. | `<=>` ordering. |
| `psql_bm25s_order_tokens` | `(ranked_query psql_bm25s_ranked_query)` | `text[]` | Extract stored order tokens. | `<=>` ordering. |
| `psql_bm25s_order_tokens` | `(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `text[]` | Produce order tokens from raw text and index options. | `<=>` ordering. |

## Weighted / Field Query Builders

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_weighted_query` | `(prepared_query psql_bm25s_prepared_query, weight real = 1.0)` | `psql_bm25s_weighted_query` | Attach a weight to a prepared query. | Multi-query fusion. |
| `psql_bm25s_weighted_query` | `(index_name regclass, query_text text, weight real = 1.0, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_weighted_query` | Build weighted query from raw text. | Multi-query fusion. |
| `psql_bm25s_weighted_queries` | `(index_names regclass[], query_text text, weights real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_weighted_query[]` | Build weighted queries for multiple indexes. | Multi-query fusion. |
| `psql_bm25s_field_query` | `(field_name text, weighted_query psql_bm25s_weighted_query)` | `psql_bm25s_field_query` | Attach a field name to a weighted query. | Field-labeled fusion. |
| `psql_bm25s_field_query` | `(field_name text, prepared_query psql_bm25s_prepared_query, weight real = 1.0)` | `psql_bm25s_field_query` | Build field query from prepared query. | Field-labeled fusion. |
| `psql_bm25s_field_query` | `(field_name text, index_name regclass, query_text text, weight real = 1.0, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_field_query` | Build field query from raw text. | Field-labeled fusion. |
| `psql_bm25s_field_queries` | `(field_names text[], index_names regclass[], query_text text, weights real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_field_query[]` | Build field queries for multiple indexes. | Field-labeled fusion. |

## Multi-Index / Multi-Field Fusion

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_fuse_hits` | `(left_hits psql_bm25s_hit[], left_weight real, right_hits psql_bm25s_hit[], right_weight real, k int4 = NULL)` | `SETOF psql_bm25s_hit` | Weighted score fusion of two materialized hit sets. | Late fusion. |
| `psql_bm25s_fuse_hits` | `(hits psql_bm25s_hit[], k int4 = NULL)` | `SETOF psql_bm25s_hit` | Sort and truncate one hit set. | Late fusion. |
| `psql_bm25s_search_weighted_queries` | `(weighted_queries psql_bm25s_weighted_query[], k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Execute weighted queries and fuse hits. | Multi-index search. |
| `psql_bm25s_search_weighted_queries` | `(weighted_queries psql_bm25s_weighted_query[], query_text text, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Execute weighted queries with replaced query text. | Multi-index search. |
| `psql_bm25s_search_field_queries` | `(field_queries psql_bm25s_field_query[], k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF psql_bm25s_hit` | Execute field-labeled queries and fuse hits. | Multi-field search. |
| `psql_bm25s_search_fields` | `(index_names regclass[], query_text text, weights real[] = NULL, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_hit` | Convenience multi-index search for shared query text. | Multi-field search. |
| `psql_bm25s_search_fields` | `(field_names text[], index_names regclass[], query_text text, weights real[] = NULL, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_hit` | Convenience multi-index search with field labels. | Multi-field search. |

## Hybrid Vector / BM25 Fusion

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_hybrid_candidate` | `(source_name text, ctid tid, raw_value real, source_rank int4, weight real = 1.0, normalizer text = 'identity', direction text = 'higher_is_better')` | `psql_bm25s_hybrid_candidate` | Build a generic hybrid candidate. | Hybrid fusion. |
| `psql_bm25s_hybrid_bm25_candidate` | `(source_name text, ctid tid, score real, source_rank int4, weight real = 1.0, normalizer text = 'identity')` | `psql_bm25s_hybrid_candidate` | Build a BM25 score candidate. | Hybrid fusion. |
| `psql_bm25s_hybrid_vector_candidate` | `(source_name text, ctid tid, distance real, source_rank int4, weight real = 1.0, normalizer text = 'negative_distance')` | `psql_bm25s_hybrid_candidate` | Build a vector distance candidate. | Hybrid fusion. |
| `psql_bm25s_hybrid_bm25_candidates` | `(source_name text, index_name regclass, query_text text, weight real = 1.0, candidate_k int4 = 100, normalizer text = 'identity', lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_hybrid_candidate` | Generate hybrid candidates from BM25 retrieval. | Hybrid fusion. |
| `psql_bm25s_hybrid_fuse_candidates` | `(candidates psql_bm25s_hybrid_candidate[], k int4 = 10, fusion text = 'rrf', rrf_k real = 60.0, epsilon real = 0.000001)` | `SETOF psql_bm25s_hybrid_hit` | Fuse BM25/vector/rank candidates. | Hybrid fusion. |

## Table Index Introspection / Maintenance

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_index_describe` | `(index_name regclass)` | `text` | Describe a table index. | Diagnostics. |
| `psql_bm25s_index_maintenance_state` | `(index_name regclass)` | `text` | Inspect pending writes/deletes/delta/rebuild state. | Ops. |
| `psql_bm25s_index_maintenance_policy` | `(index_name regclass)` | `text` | Short maintenance policy summary. | Ops. |
| `psql_bm25s_index_maintenance_policy_details` | `(index_name regclass)` | `text` | Detailed maintenance policy and reloptions. | Ops/debugging. |
| `psql_bm25s_recommend_maintenance_policy` | `(index_name regclass, profile text = 'balanced')` | `text` | Recommend a maintenance policy. | Ops helper. |
| `psql_bm25s_refresh_index` | `(index_name regclass)` | `text` | Force refresh/rebuild. | Manual maintenance. |
| `psql_bm25s_maintain_index` | `(index_name regclass)` | `text` | Run maintenance. | Manual/scheduled maintenance. |
| `psql_bm25s_try_maintain_index` | `(index_name regclass)` | `text` | Try-lock maintenance primitive. | Scheduler-safe maintenance. |
| `psql_bm25s_maintain_due_indexes` | `(max_indexes integer = 1)` | `TABLE(index_oid regclass, result text)` | Maintain due indexes. | Scheduler/pg_cron integration. |
| `psql_bm25s_generation_cache_clear` | `()` | `int4` | Clear generation cache. | Cache ops/debugging. |
| `psql_bm25s_generation_cache_state` | `(index_name regclass)` | `text` | Inspect generation cache state. | Cache diagnostics. |
| `psql_bm25s_generation_cache_preload` | `(index_name regclass)` | `text` | Preload index payload into generation cache. | Connection-pool warmup. |

## Planner / Fast-Path Diagnostics

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_fast_path_advice` | `(index_name regclass)` | `jsonb` | Summarize supported API/operator paths. | Planning diagnostics. |
| `psql_bm25s_plan_fast_path` | `(index_name regclass, explain_plan jsonb)` | `jsonb` | Analyze an EXPLAIN JSON plan. | Planning diagnostics. |
| `psql_bm25s_explain_fast_path` | `(index_name regclass, sql_text text)` | `jsonb` | Run EXPLAIN and analyze fast-path usage. | Planning diagnostics. |

## Local Match / Score Helpers

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_match_prepared_query` | `(doc_tokens text[], prepared_query)` | `boolean` | Match one token-array document against prepared query. | Local helper. |
| `psql_bm25s_match_prepared_query` | `(doc_tokens varchar[], prepared_query)` | `boolean` | Match one varchar-token document against prepared query. | Local helper. |
| `psql_bm25s_match_prepared_query` | `(doc_text text, prepared_query)` | `boolean` | Match one scalar text document against prepared query. | Local helper. |
| `psql_bm25s_match_prepared_query` | `(doc_text varchar, prepared_query)` | `boolean` | Match one scalar varchar document against prepared query. | Local helper. |
| `psql_bm25s_match_query` | `(doc_tokens text[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `boolean` | Match one token-array document with index-bound query options. | Local helper. |
| `psql_bm25s_match_query` | `(doc_tokens varchar[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `boolean` | Match one varchar-token document with index-bound query options. | Local helper. |
| `psql_bm25s_match_query` | `(doc_text text, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `boolean` | Match one scalar text document with index-bound query options. | Local helper. |
| `psql_bm25s_match_query` | `(doc_text varchar, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `boolean` | Match one scalar varchar document with index-bound query options. | Local helper. |
| `psql_bm25s_score_prepared_query` | `(doc_tokens text[], prepared_query)` | `float8` | Score one token-array document against prepared query. | Local helper. |
| `psql_bm25s_score_prepared_query` | `(doc_tokens varchar[], prepared_query)` | `float8` | Score one varchar-token document against prepared query. | Local helper. |
| `psql_bm25s_score_prepared_query` | `(doc_text text, prepared_query)` | `float8` | Score one scalar text document against prepared query. | Local helper. |
| `psql_bm25s_score_prepared_query` | `(doc_text varchar, prepared_query)` | `float8` | Score one scalar varchar document against prepared query. | Local helper. |
| `psql_bm25s_score_query` | `(doc_tokens text[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `float8` | Score one token-array document with index-bound query options. | Local helper. |
| `psql_bm25s_score_query` | `(doc_tokens varchar[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `float8` | Score one varchar-token document with index-bound query options. | Local helper. |
| `psql_bm25s_score_query` | `(doc_text text, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `float8` | Score one scalar text document with index-bound query options. | Local helper. |
| `psql_bm25s_score_query` | `(doc_text varchar, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `float8` | Score one scalar varchar document with index-bound query options. | Local helper. |

## Tokenization / Normalization

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_tokenize_text` | `(input_text text, lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Tokenize scalar text. | Tokenization helper. |
| `psql_bm25s_normalize_tokens` | `(tokens text[], lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Normalize token arrays. | Tokenization helper. |
| `psql_bm25s_normalize_tokens` | `(tokens varchar[], lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Normalize varchar token arrays. | Tokenization helper. |

## Highlight / Snippet

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_highlight_tokens` | `(doc_tokens text[], query_text text, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Highlight token-array matches. | UI helper. |
| `psql_bm25s_highlight_tokens` | `(doc_tokens varchar[], query_text text, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Highlight varchar-token matches. | UI helper. |
| `psql_bm25s_highlight_tokens` | `(doc_text text, query_text text, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Highlight scalar text matches. | UI helper. |
| `psql_bm25s_highlight_tokens` | `(doc_text varchar, query_text text, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Highlight scalar varchar matches. | UI helper. |
| `psql_bm25s_highlight_tokens_cfg` | `(doc_tokens text[], query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Highlight with explicit token options. | UI helper. |
| `psql_bm25s_highlight_tokens_cfg` | `(doc_tokens varchar[], query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Highlight varchar tokens with explicit options. | UI helper. |
| `psql_bm25s_highlight_tokens_cfg` | `(doc_text text, query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Highlight scalar text with explicit options. | UI helper. |
| `psql_bm25s_highlight_tokens_cfg` | `(doc_text varchar, query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Highlight scalar varchar with explicit options. | UI helper. |
| `psql_bm25s_snippet_tokens` | `(doc_tokens text[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Build highlighted snippet from token array. | UI helper. |
| `psql_bm25s_snippet_tokens` | `(doc_tokens varchar[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Build highlighted snippet from varchar tokens. | UI helper. |
| `psql_bm25s_snippet_tokens` | `(doc_text text, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Build highlighted snippet from scalar text. | UI helper. |
| `psql_bm25s_snippet_tokens` | `(doc_text varchar, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>')` | `text` | Build highlighted snippet from scalar varchar. | UI helper. |
| `psql_bm25s_snippet_tokens_cfg` | `(doc_tokens text[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Snippet with explicit token options. | UI helper. |
| `psql_bm25s_snippet_tokens_cfg` | `(doc_tokens varchar[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Snippet for varchar tokens with explicit options. | UI helper. |
| `psql_bm25s_snippet_tokens_cfg` | `(doc_text text, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Snippet for scalar text with explicit options. | UI helper. |
| `psql_bm25s_snippet_tokens_cfg` | `(doc_text varchar, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Snippet for scalar varchar with explicit options. | UI helper. |

## Operator Support Functions

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_score_ids_op` | `(doc_ids int4[], query_ids int4[])` | `float8` | Score function behind ids `<=>`. | Operator support. |
| `psql_bm25s_score_tokens_op` | `(doc_tokens text[], query_tokens text[])` | `float8` | Score function behind token `<=>`. | Operator support. |
| `psql_bm25s_score_tokens_op` | `(doc_tokens text[], query_tokens varchar[])` | `float8` | Score function behind mixed token `<=>`. | Operator support. |
| `psql_bm25s_score_tokens_op` | `(doc_tokens varchar[], query_tokens text[])` | `float8` | Score function behind mixed token `<=>`. | Operator support. |
| `psql_bm25s_score_tokens_op` | `(doc_tokens varchar[], query_tokens varchar[])` | `float8` | Score function behind token `<=>`. | Operator support. |
| `psql_bm25s_score_scalar_text_op` | `(doc_text text, query_tokens text[])` | `float8` | Score function behind scalar text `<=>`. | Operator support. |
| `psql_bm25s_score_scalar_text_op` | `(doc_text text, query_tokens varchar[])` | `float8` | Score function behind scalar text `<=>`. | Operator support. |
| `psql_bm25s_score_scalar_text_op` | `(doc_text varchar, query_tokens text[])` | `float8` | Score function behind scalar varchar `<=>`. | Operator support. |
| `psql_bm25s_score_scalar_text_op` | `(doc_text varchar, query_tokens varchar[])` | `float8` | Score function behind scalar varchar `<=>`. | Operator support. |
| `psql_bm25s_match_query_tokens_op` | `(doc_tokens text[], query_text text)` | `boolean` | Match function behind token-array `@@`. | Operator support. |
| `psql_bm25s_match_query_tokens_op` | `(doc_tokens varchar[], query_text text)` | `boolean` | Match function behind varchar-token `@@`. | Operator support. |
| `psql_bm25s_match_query_scalar_op` | `(doc_text text, query_text text)` | `boolean` | Match function behind scalar text `@@`. | Operator support. |
| `psql_bm25s_match_query_scalar_op` | `(doc_text varchar, query_text text)` | `boolean` | Match function behind scalar varchar `@@`. | Operator support. |
| `psql_bm25s_match_prepared_query_op` | `(doc_tokens text[], prepared_query)` | `boolean` | Match function behind token-array `@@@`. | Operator support. |
| `psql_bm25s_match_prepared_query_op` | `(doc_tokens varchar[], prepared_query)` | `boolean` | Match function behind varchar-token `@@@`. | Operator support. |
| `psql_bm25s_match_prepared_query_scalar_op` | `(doc_text text, prepared_query)` | `boolean` | Match function behind scalar text `@@@`. | Operator support. |
| `psql_bm25s_match_prepared_query_scalar_op` | `(doc_text varchar, prepared_query)` | `boolean` | Match function behind scalar varchar `@@@`. | Operator support. |

## Extension / Type Internals

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_handler` | `(internal)` | `index_am_handler` | PostgreSQL index access method handler. | Extension internal. |
| `psql_bm25s_in` | `(cstring)` | `psql_bm25s_index` | Text input for custom type. | Type internal. |
| `psql_bm25s_out` | `(psql_bm25s_index)` | `cstring` | Text output for custom type. | Type internal. |
| `psql_bm25s_recv` | `(internal)` | `psql_bm25s_index` | Binary input for custom type. | Type internal. |
| `psql_bm25s_send` | `(psql_bm25s_index)` | `bytea` | Binary output for custom type. | Type internal. |
