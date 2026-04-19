# API Reference

This page groups the SQL surface by role instead of listing every
function in implementation order.

## Canonical Exact Retrieval

Preferred exact BM25 APIs:

- `psql_bm25s_search_ids_result(regclass, int4[], k, weight_mask)`
- `psql_bm25s_search_tokens_result(regclass, text[], k, weight_mask)`

These are the canonical exact BM25 interfaces and the main performance
path.

For supported source-column types and their trade-offs, see
[Supported Input Types](input-types.md).

They are also the recommended exact retrieval surface for multicolumn
fusion indexes. See
[Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

Set-returning equivalents:

- `psql_bm25s_search_ids(...)`
- `psql_bm25s_search_tokens(...)`

## Raw Query Retrieval

Convenience retrieval over text-backed indexes:

- `text[]`
- `varchar[]`
- `text`
- `varchar`

- `psql_bm25s_search_query(...)`
- `psql_bm25s_search_query_result(...)`
- `psql_bm25s_search_query_cfg(...)`
- `psql_bm25s_search_query_result_cfg(...)`

The `_cfg(...)` variants expose optional:

- `lowercase`
- `stopwords`
- `stem_english`
- `fold_diacritics`

Prepared/index-bound query values:

- `psql_bm25s_prepare_query(...)`
- `psql_bm25s_query(...)`
- `psql_bm25s_ranked_query(...)`
- `psql_bm25s_weighted_query(...)`
- `psql_bm25s_field_query(...)`
- `psql_bm25s_weighted_queries(index_names[], query_text, weights, ...)`
- `psql_bm25s_field_queries(field_names[], index_names[], query_text, weights, ...)`
- `psql_bm25s_fast_path_advice(index_name)`
- `psql_bm25s_plan_fast_path(index_name, explain_plan_json)`
- `psql_bm25s_explain_fast_path(index_name, sql_text)`
- `psql_bm25s_search_prepared_query(...)`
- `psql_bm25s_search_prepared_query_result(...)`
- `psql_bm25s_search(...)`
- `psql_bm25s_search_result(...)`
- `psql_bm25s_filter_query(ranked_query)`
- `psql_bm25s_search_weighted_queries(weighted_queries[], k, candidate_k, weight_mask)`
- `psql_bm25s_search_field_queries(field_queries[], k, candidate_k, weight_mask)`
- `psql_bm25s_search_fields(index_names[], query_text, weights, k, candidate_k, weight_mask, ...)`
- `psql_bm25s_search_fields(field_names[], index_names[], query_text, weights, k, candidate_k, weight_mask, ...)`
- `psql_bm25s_search_field_tokens(index_name, query_tokens, field_names, weights, k)`
- `psql_bm25s_search_fields_physical(index_name, query_text, field_names, weights, k)`
- `psql_bm25s_hits(index_name, query_text, ...)`
- `psql_bm25s_order_tokens(prepared_query)`
- `psql_bm25s_order_tokens(ranked_query)`
- `psql_bm25s_order_tokens(index_name, query_text, ...)`
- `psql_bm25s_hits(...)`
- `psql_bm25s_query_hits(...)`
- `psql_bm25s_match_prepared_query(...)`
- `psql_bm25s_match_query(...)`
- `psql_bm25s_score_query(...)`
- `psql_bm25s_score_prepared_query(...)`

These let SQL bind a parsed query configuration to an explicit index
context without changing the canonical execution path.

For scalar `text` and `varchar` indexes, omitted query options in
index-bound raw-query helpers inherit the named index's text reloptions.
That includes `psql_bm25s_prepare_query(index_name, ...)`,
`psql_bm25s_query(index_name, ...)`, `psql_bm25s_query_hits(...)`, and
the short `psql_bm25s_search(...)`/`psql_bm25s_hits(...)` wrappers. This
makes prepared-query predicates and helper functions stable even when the
surrounding SQL does not use a real index scan.

`psql_bm25s_ranked_query(...)` packages:

- a prepared/index-bound query
- the matching `<=>` order tokens
- the intended top-k
- an optional `weight_mask`

This is a convenience bundle for common filtered/ranked SQL shapes. It
does not change ranking semantics and it does not introduce a second
retrieval implementation.

For a full advanced example of weighted title/abstract/body search, see
[Multi-Field Search](multi-field-search.md).

For one-index fused `text[]` retrieval across multiple indexed columns,
see [Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

For one-index field-aware physical retrieval over a multicolumn index
created with `field_aware = true`, generic direct APIs search all fields
with equal weight for token and simple raw term queries. Use
`psql_bm25s_search_field_tokens(...)` or
`psql_bm25s_search_fields_physical(...)` when a query needs custom
field weights or a field subset. The physical engine stores field-scoped
terms in one BM25 payload, but it does not implement BM25F or per-field
length normalization. See
[Field-Aware Physical Indexes](field-aware-physical-indexes.md).

For BM25/vector late fusion that keeps vector extensions optional, see
[Hybrid Vector/BM25 Search](hybrid-search.md) and
[Hybrid Fusion Engine](hybrid-fusion-engine.md).

For type-specific usage guidance, see
[Supported Input Types](input-types.md).

`psql_bm25s_fast_path_advice(index_name)` returns a JSON summary of:

- the index key type
- which predicate/order surfaces are supported
- whether filtered ranked SQL is eligible
- the canonical API
- the recommended SQL filter/order shape

`psql_bm25s_plan_fast_path(...)` and
`psql_bm25s_explain_fast_path(...)` report whether a concrete plan
actually used:

- a `psql_bm25s` index node
- bitmap versus ordered index scan
- `@@` / `@@@`-style match predicates
- `<=>` ordering inside the plan

Short raw-query overloads also exist for:

- `psql_bm25s_hits(index_name, query_text, ...)`
- `psql_bm25s_search(index_name, query_text, ...)`
- `psql_bm25s_search_result(index_name, query_text, ...)`

These are convenience overloads over the same exact query implementation.

Recommended score-carrying SQL surface:

- `psql_bm25s_hits(...)`
- `psql_bm25s_query_hits(...)`
- `psql_bm25s_search(index_name, query_text, ...)`
- `psql_bm25s_fuse_results(left_result, left_weight, right_result, right_weight, k)`

These return `psql_bm25s_hit`, which carries:

- `ctid`
- `doc_id`
- `score`

The intended pattern is to join `ctid` back to application rows when a
query needs both row data and the query-time score.

This is preferred over a hypothetical scalar `score(id)` API because:

- retrieval and scoring stay on the same exact top-k path
- scores remain attached to the current query execution
- SQL avoids row-by-row re-scoring outside the retrieval executor
- planner behavior stays easier to reason about

For limited multi-field or multi-index score fusion, use:

- `psql_bm25s_fuse_results(...)`
- `psql_bm25s_weighted_query(...)`
- `psql_bm25s_field_query(...)`
- `psql_bm25s_search_weighted_queries(...)`
- `psql_bm25s_search_field_queries(...)`

This fuses two query-scoped result sets by weighted score sum and
returns another `psql_bm25s_result`. It is intended for post-retrieval
 composition of top-k result sets, not as a replacement for the
underlying exact retrieval path.

`psql_bm25s_search_weighted_queries(...)` is the more structured helper
for a small set of field- or index-specific prepared queries with
weights. It runs exact retrieval per query, then fuses the top-k result
sets by weighted score sum.

`psql_bm25s_field_query(...)` and
`psql_bm25s_search_field_queries(...)` make the field-aware contract
more explicit:

- each field has a stable field name
- each field still owns one weighted prepared query
- retrieval stays per field/index
- fusion still happens only after those top-k results exist

`psql_bm25s_weighted_queries(...)`, `psql_bm25s_field_queries(...)`,
and `psql_bm25s_search_fields(...)` are the convenience layer for the
common case where multiple field indexes share the same query text and
normalization options.

For end-to-end examples, see
[Multi-Field Search](multi-field-search.md) and
[Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

For the opt-in single-index field-aware physical engine, see
[Field-Aware Physical Indexes](field-aware-physical-indexes.md).

## Hybrid Vector/BM25 Fusion

Hybrid fusion accepts generic candidate rows and therefore does not require
`pgvector`, VectorChord, or any vector type at extension install time.

Types:

- `psql_bm25s_hybrid_candidate`
- `psql_bm25s_hybrid_hit`

Candidate constructors:

- `psql_bm25s_hybrid_candidate(source_name, ctid, raw_value, source_rank, weight, normalizer, direction)`
- `psql_bm25s_hybrid_bm25_candidate(source_name, ctid, score, source_rank, weight, normalizer)`
- `psql_bm25s_hybrid_vector_candidate(source_name, ctid, distance, source_rank, weight, normalizer)`
- `psql_bm25s_hybrid_bm25_candidates(source_name, index_name, query_text, weight, candidate_k, normalizer, ...)`

Fusion:

- `psql_bm25s_hybrid_fuse_candidates(candidates, k, fusion, rrf_k, epsilon)`

The public fusion function is C-backed. A slower
`psql_bm25s_hybrid_fuse_candidates_sql_reference(...)` function is kept for
diagnostics and regression comparison.

See [Hybrid Fusion Engine](hybrid-fusion-engine.md) for the execution model,
performance boundary, and validation coverage.

Supported fusion methods:

- `rrf`
- `score`

Supported score normalizers:

- `identity`
- `negative_distance`
- `inverse_distance`
- `minmax`
- `zscore`
- `rank`

Use `rrf` as the default for mixed BM25/vector retrieval. Use `score` only
when the application has chosen and benchmarked a normalization strategy.

## Operators

Document predicate:

- `tokens @@ 'query text'`
- `tokens @@@ psql_bm25s_query(...)`
- `tokens @@@ psql_bm25s_filter_query(psql_bm25s_ranked_query(...))`
- `column @@ 'query text'`
- `column @@@ psql_bm25s_query(...)`

Ordered retrieval surface:

- `ORDER BY tokens <=> ... ASC LIMIT k`
- `ORDER BY token_ids <=> ... ASC LIMIT k`
- `ORDER BY tokens <=> psql_bm25s_order_tokens(psql_bm25s_query(...))`
- `ORDER BY tokens <=> psql_bm25s_order_tokens(psql_bm25s_ranked_query(...))`
- `ORDER BY tokens <=> psql_bm25s_order_tokens(index_name, query_text, ...)`

Important:

- `@@` is a boolean document-match predicate
- `@@@` is the prepared-query boolean predicate
- if you want prepared-query filtering and SQL-native ranking together,
  use `@@@` plus `psql_bm25s_order_tokens(prepared_query)`
- `@@` is useful for filtering, not for ranking
- for scalar `text` and `varchar`, raw `@@` outside a real index scan
  does not discover hidden index reloptions on its own
- for scalar `text` and `varchar`, `@@@ psql_bm25s_query(...)`,
  `psql_bm25s_match_query(...)`, and `psql_bm25s_score_query(...)`
  inherit omitted query options from the named index reloptions
- `<=>` is only true BM25 ordering when PostgreSQL chooses a real
  `psql_bm25s` index scan
- if you need the clearest exact BM25 contract regardless of planner
  shape, prefer `psql_bm25s_search_tokens_result(...)` or
  `psql_bm25s_search_ids_result(...)`
- use `psql_bm25s_fast_path_advice(index_name)` when you want a compact
  summary of which SQL shapes are eligible for that index

## Text Processing Helpers

- `psql_bm25s_tokenize_text(text, ...)`
- `psql_bm25s_normalize_tokens(text[], ...)`
- `psql_bm25s_match_query_tokens(text[], text, ...)`
- `psql_bm25s_match_prepared_query(text[], psql_bm25s_prepared_query)`
- `psql_bm25s_match_prepared_query(text, psql_bm25s_prepared_query)`
- `psql_bm25s_match_prepared_query(varchar, psql_bm25s_prepared_query)`
- `psql_bm25s_match_query(text, index_name, query_text, ...)`
- `psql_bm25s_match_query(varchar, index_name, query_text, ...)`
- `psql_bm25s_score_query_tokens(text[], text, ...)`
- `psql_bm25s_score_prepared_query(text[], psql_bm25s_prepared_query)`
- `psql_bm25s_score_prepared_query(text, psql_bm25s_prepared_query)`
- `psql_bm25s_score_prepared_query(varchar, psql_bm25s_prepared_query)`
- `psql_bm25s_score_query(text, index_name, query_text, ...)`
- `psql_bm25s_score_query(varchar, index_name, query_text, ...)`
- `psql_bm25s_highlight_tokens(text[], text, ...)`
- `psql_bm25s_highlight_tokens(text, text, ...)`
- `psql_bm25s_highlight_tokens(varchar, text, ...)`
- `psql_bm25s_snippet_tokens(text[], text, ...)`
- `psql_bm25s_snippet_tokens(text, text, ...)`
- `psql_bm25s_snippet_tokens(varchar, text, ...)`
- `psql_bm25s_highlight_tokens_cfg(...)`
- `psql_bm25s_snippet_tokens_cfg(...)`

Important:

- the local score helpers are document-local convenience helpers
- they use the existing local token-score path
- they are not the canonical exact BM25 retrieval contract
- wrappers that take `index_name, query_text, ...` are thin convenience
  layers over prepared-query helpers, not a separate scoring model
- when scalar text options matter outside a real index scan, pass them
  explicitly through the helper overloads

## Standalone Builder / Value APIs

- `psql_bm25s_build_tokens(jsonb, ...)`
- `psql_bm25s_build_ids(jsonb, ...)`
- `psql_bm25s_prepare_query(regclass, text, ...)`
- `psql_bm25s_query(regclass, text, ...)`
- `psql_bm25s_topk_tokens(psql_bm25s_index, text[], ...)`
- `psql_bm25s_topk_ids(psql_bm25s_index, int4[], ...)`

## Introspection and Maintenance

- `psql_bm25s_index_value(regclass)`
- `psql_bm25s_index_describe(regclass)`
- `psql_bm25s_index_maintenance_state(regclass)`
- `psql_bm25s_index_maintenance_policy(regclass)`
- `psql_bm25s_index_maintenance_policy_details(regclass)`
- `psql_bm25s_recommend_maintenance_policy(regclass, profile text)`
- `psql_bm25s_refresh_index(regclass)`
- `psql_bm25s_maintain_index(regclass)`
- `psql_bm25s_try_maintain_index(regclass)`
- `psql_bm25s_maintain_due_indexes(max_indexes integer DEFAULT 1)`
- `psql_bm25s_generation_cache_clear()`
- `psql_bm25s_generation_cache_state(regclass)`
- `psql_bm25s_generation_cache_preload(regclass)`
- `psql_bm25s_describe(psql_bm25s_index)`

`psql_bm25s_maintain_index(...)` is intended for scheduled convergence of
pending or stale indexes. It no-ops when no maintenance is needed.

`psql_bm25s_try_maintain_index(...)` is the non-blocking scheduler primitive.
For query-first eventual indexes, it builds a replacement payload first and
takes only a short non-blocking swap lock. If the lock is busy, it returns a
retryable no-op result. Append-only delta records created while the replacement
was building are carried forward after the swap; non-tail-compatible concurrent
changes still return a retryable no-op result.

`psql_bm25s_maintain_due_indexes(...)` scans due `eventual` indexes owned by
the current role, then calls the same try-maintenance primitive. It is suitable
for pg_cron, systemd timers, or application schedulers.

`psql_bm25s_index_maintenance_policy_details(...)` exposes the extended
maintenance reloptions while `psql_bm25s_index_maintenance_policy(...)` keeps
the compact output shape.

`psql_bm25s_generation_cache_state(...)` reports the observable immutable
generation key and shared-cache state for one index, including DSM descriptor
state and optional shared-preload arena counters. Use it for debugging shared
generation reuse and invalidation, not in latency-sensitive query paths.

`psql_bm25s_generation_cache_clear()` clears backend-local cache state and
best-effort volatile shared-generation descriptors, failure markers,
interrupted temp descriptors, old lock files, and shared-preload registry
entries. It does not modify durable index contents; later readers can rebuild
from the index relation.

`psql_bm25s_generation_cache_preload(...)` opens the index and warms the best
available generation-cache tier for the current deployment. In a configured
shared-preload deployment it can populate the main shared-memory arena before
application traffic reaches an index; otherwise it warms the DSM tier for
share-eligible generations or the selected backend-local path for small
indexes.

See [Index Policy](index-policy.md) for consistency modes, maintenance
behavior, and scheduler guidance.
See [Shared Generation Cache](shared-generation-cache.md) for cache tiers,
large connection-pool deployment guidance, and the optional shared-preload
arena.
See [Connection Memory and Index Prewarming](connection-memory.md) for
workspace retention settings, memory sizing, and active warmup examples.
See [Index Parameters](index-parameters.md) for the complete
`CREATE INDEX ... WITH (...)` option reference.

## Policy Recommendation Profiles

Current helper profiles:

- `query_first`
- `balanced`
- `small_mixed_churn`
- `heavy_mixed_churn`
- `heavy_insert_skew`
- `longrun_mixed_churn`
- `write_tolerant_query_first`
