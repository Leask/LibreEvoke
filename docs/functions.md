# Functions

It is ordered by what application users normally need first:

- top-k retrieval APIs
- SQL composition and operator helpers
- field-aware single-index multicolumn search
- multi-index, multi-field, and hybrid fusion
- experimental BM25v query surface and diagnostics
- index maintenance and operational diagnostics
- local scalar/token helpers
- result types and PostgreSQL catalog support functions

Exposure levels used below:

- `public`: supported user-facing SQL API.
- `ops`: supported administrative or diagnostic API.
- `support`: PostgreSQL operator, type, or access-method support surface. It
  may still be SQL-visible because PostgreSQL resolves it through catalogs, but
  users should not call it directly.

For behavior-level guidance, start with [API Reference](api-reference.md) and
[Query Semantics](query-semantics.md). This page is the full function inventory.

## Exact BM25 Retrieval

These are the main rowset-returning query APIs. They are the primary surface
applications should use for top-k retrieval.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_query` | `(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_result_hit` | Raw text query using index text options, or explicit query-time options when supplied. | Text-backed table indexes. |
| `psql_bm25s_query_tokens` | `(index_name regclass, query_tokens text[], k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_result_hit` | Exact BM25 top-k over token text. | `text[]` / `varchar[]` table indexes and simple fusion indexes. |
| `psql_bm25s_query_ids` | `(index_name regclass, query_ids int4[], k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_result_hit` | Exact BM25 top-k over token ids. | `int4[]` table indexes. |
| `psql_bm25s_query_prepared` | `(prepared_query psql_bm25s_result_prepared_query, k int4 = 10, weight_mask real[] = NULL)` | `SETOF psql_bm25s_result_hit` | Execute a prepared query value. | Prepared-query retrieval. |

## Operators And Prepared Query Builders

Use these when SQL needs index-bound query values, `@@@` predicates, or
`<=>` ordering composition.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_prepared_query` | `(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_result_prepared_query` | Build an index-bound prepared query value. | Query construction. |
| `psql_bm25s_ranked_query` | `(prepared_query psql_bm25s_result_prepared_query, k int4 = 10, weight_mask real[] = NULL)`<br>`(index_name regclass, query_text text, k int4 = 10, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_result_ranked_query` | Package prepared query, order tokens, top-k, and mask.<br>Build ranked query from raw text. | Filtered/ranked SQL. |
| `psql_bm25s_filter_query` | `(ranked_query psql_bm25s_result_ranked_query)` | `psql_bm25s_result_prepared_query` | Extract the predicate side of a ranked query. | `@@@` predicate helpers. |
| `psql_bm25s_order_tokens` | `(prepared_query psql_bm25s_result_prepared_query)`<br>`(ranked_query psql_bm25s_result_ranked_query)`<br>`(index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `text[]` | Produce order tokens from a prepared query.<br>Extract stored order tokens.<br>Produce order tokens from raw text and index options. | `<=>` ordering. |

Operator-facing SQL usually looks like:

- `tokens @@ 'query text'`
- `tokens @@@ psql_bm25s_prepared_query(...)`
- `tokens @@@ psql_bm25s_filter_query(psql_bm25s_ranked_query(...))`
- `ORDER BY tokens <=> psql_bm25s_order_tokens(...) ASC LIMIT k`

## Field-Aware Query

These functions target `field_aware = true` multicolumn indexes. They
search one BM25 payload with field-scoped terms and query-time field weights.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_field_aware_query_tokens` | `(index_name regclass, query_tokens text[], field_names text[], weights real[] = NULL, k int4 = 10)` | `SETOF psql_bm25s_result_hit` | Search a field-aware index with field subset and weights. | `field_aware = true` multicolumn indexes. |
| `psql_bm25s_field_aware_query` | `(index_name regclass, query_text text, field_names text[], weights real[] = NULL, k int4 = 10)` | `SETOF psql_bm25s_result_hit` | Raw-text wrapper over field-aware search. | `field_aware = true` multicolumn indexes. |

## Multi-Index / Multi-Field Fusion

These functions combine result sets from multiple BM25 indexes or fields.
Fusion happens after each source has produced query-scoped hits.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_fusion` | `(left_hits psql_bm25s_result_hit[], left_weight real, right_hits psql_bm25s_result_hit[], right_weight real, k int4 = NULL)`<br>`(hits psql_bm25s_result_hit[], k int4 = NULL)` | `SETOF psql_bm25s_result_hit` | Weighted score fusion of two materialized hit sets.<br>Sort and truncate one hit set. | Late fusion. |
| `psql_bm25s_fusion_weighted_query` | `(prepared_query psql_bm25s_result_prepared_query, weight real = 1.0)`<br>`(index_name regclass, query_text text, weight real = 1.0, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_result_fusion_weighted_query` | Attach a weight to a prepared query.<br>Build weighted query from raw text. | Multi-query fusion. |
| `psql_bm25s_fusion_weighted_queries` | `(index_names regclass[], query_text text, weights real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_result_fusion_weighted_query[]` | Build weighted queries for multiple indexes. | Multi-query fusion. |
| `psql_bm25s_fusion_field_query` | `(field_name text, weighted_query psql_bm25s_result_fusion_weighted_query)`<br>`(field_name text, prepared_query psql_bm25s_result_prepared_query, weight real = 1.0)`<br>`(field_name text, index_name regclass, query_text text, weight real = 1.0, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_result_fusion_field_query` | Attach a field name to a weighted query.<br>Build field query from prepared query.<br>Build field query from raw text. | Field-labeled fusion. |
| `psql_bm25s_fusion_field_queries` | `(field_names text[], index_names regclass[], query_text text, weights real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `psql_bm25s_result_fusion_field_query[]` | Build field queries for multiple indexes. | Field-labeled fusion. |
| `psql_bm25s_fusion_query_weighted` | `(weighted_queries psql_bm25s_result_fusion_weighted_query[], k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)`<br>`(weighted_queries psql_bm25s_result_fusion_weighted_query[], query_text text, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF psql_bm25s_result_hit` | Execute weighted queries and fuse hits.<br>Execute weighted queries with replaced query text. | Multi-index search. |
| `psql_bm25s_fusion_query_fields` | `(field_queries psql_bm25s_result_fusion_field_query[], k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL)` | `SETOF psql_bm25s_result_hit` | Execute field-labeled queries and fuse hits. | Multi-field search. |
| `psql_bm25s_fusion_query` | `(index_names regclass[], query_text text, weights real[] = NULL, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(field_names text[], index_names regclass[], query_text text, weights real[] = NULL, k int4 = 10, candidate_k int4 = NULL, weight_mask real[] = NULL, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_result_hit` | Convenience multi-index search for shared query text.<br>Convenience multi-index search with field labels. | Multi-index search. |

## Hybrid Vector / BM25 Fusion

Hybrid fusion accepts generic candidate rows and therefore does not require
`pgvector`, VectorChord, or any vector type at extension install time.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_hybrid_candidate` | `(source_name text, ctid tid, raw_value real, source_rank int4, weight real = 1.0, normalizer text = 'identity', direction text = 'higher_is_better')` | `psql_bm25s_result_hybrid_candidate` | Build a generic hybrid candidate. | Hybrid fusion. |
| `psql_bm25s_hybrid_bm25_candidate` | `(source_name text, ctid tid, score real, source_rank int4, weight real = 1.0, normalizer text = 'identity')` | `psql_bm25s_result_hybrid_candidate` | Build a BM25 score candidate. | Hybrid fusion. |
| `psql_bm25s_hybrid_vector_candidate` | `(source_name text, ctid tid, distance real, source_rank int4, weight real = 1.0, normalizer text = 'negative_distance')` | `psql_bm25s_result_hybrid_candidate` | Build a vector distance candidate. | Hybrid fusion. |
| `psql_bm25s_hybrid_bm25_candidates` | `(source_name text, index_name regclass, query_text text, weight real = 1.0, candidate_k int4 = 100, normalizer text = 'identity', lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `SETOF psql_bm25s_result_hybrid_candidate` | Generate hybrid candidates from BM25 retrieval. | Hybrid fusion. |
| `psql_bm25s_hybrid_fuse_candidates` | `(candidates psql_bm25s_result_hybrid_candidate[], k int4 = 10, fusion text = 'rrf', rrf_k real = 60.0, epsilon real = 0.000001)` | `SETOF psql_bm25s_result_hybrid_hit` | Fuse BM25/vector/rank candidates. | Hybrid fusion. |

## Experimental BM25v Query Surface

BM25v is experimental. These two wrappers are the product-shaped Source-Union V0
entrypoints under validation. They fix the internal scheduler to the current
validated default, currently `source_aware_verify_rq_affine`, and hide
research-only knobs. Build/publish currently happens through
`scripts/bm25v_build_index_from_table.py`, not a stable SQL DDL API.

For usage details, see [Experimental BM25v](bm25v-experimental.md).

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_bm25v_query` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, top_k int4 = 100)` | `TABLE(doc_id int8, ctid tid, rank int4, score real, bm25_score real, vector_score real, generation_id int8)` | Query a PostgreSQL-owned BM25v Source-Union V0 generation and return exact fused top-k rows with optional heap TID plus BM25/vector score components. The wrapper uses generation-owned `BM25VP2` RQ-affine vector metadata when available and preserves exact fused rerank. `ctid` is `NULL` for generations without a heap TID map. | Experimental BM25v API. |
| `psql_bm25s_bm25v_explain` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, top_k int4 = 100)` | `jsonb` | Explain the same Source-Union V0 query path with candidate, rerank, source multiplier, stop reason, payload-page, and timing telemetry. | Experimental BM25v API. |

## Internal BM25v Diagnostics

These functions are part of the BM25v engineering harness, not the
product-shaped BM25v API. Application code should use
`psql_bm25s_bm25v_query(...)` and `psql_bm25s_bm25v_explain(...)` instead.
The diagnostics remain SQL-visible while BM25v is experimental, but scheduler
constants, fused-frontier variants, VU sections, file-path segment scanners,
and `BM25VS1` paths are not stable product surface. The file-path variants are
superuser-only because they read external segment files from the server
filesystem. The `_bytes` variants read caller-supplied `bytea` payloads and
support the database-owned storage prototype.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_bm25v_segment_inspect` | `(segment_path text)` | `TABLE(format text, generation_id int8, base_records int8, dimensions int4, levels int4, code_bytes_per_record int4, full_vector_bytes_per_record int4, total_bytes int8, code_payload_bytes int8, full_vector_bytes int8, segment_to_full_vector_ratio float8, mins_offset int8, steps_offset int8, errors_offset int8, doc_ids_offset int8, codes_offset int8, block_size int4, block_count int8, block_metadata_offset int8, block_metadata_bytes int8, flags int4)` | Validate and report a canonical V1 `.bm25vseg` file. | BM25v diagnostics. |
| `psql_bm25s_bm25v_segment_inspect_bytes` | `(segment_bytes bytea)` | `TABLE(format text, generation_id int8, base_records int8, dimensions int4, levels int4, code_bytes_per_record int4, full_vector_bytes_per_record int4, total_bytes int8, code_payload_bytes int8, full_vector_bytes int8, segment_to_full_vector_ratio float8, mins_offset int8, steps_offset int8, errors_offset int8, doc_ids_offset int8, codes_offset int8, block_size int4, block_count int8, block_metadata_offset int8, block_metadata_bytes int8, flags int4)` | Validate and report a canonical V1 segment stored as `bytea`. | BM25v DB-owned prototype. |
| `psql_bm25s_bm25v_segment_layout_inspect` | `(segment_path text)` | `TABLE(format text, generation_id int8, has_shard_forest_metadata bool, shard_forest_metadata_offset int8, shard_forest_metadata_bytes int8, shard_count int8, base_records int8, labels_bytes int8, layout_metadata_offset int8, layout_metadata_bytes int8, hivf_blobs_offset int8, total_shard_rows int8, lexical_upper_metadata_offset int8, lexical_upper_metadata_bytes int8, lexical_upper_field_term_count int8, lexical_upper_posting_count int8, layout_metadata text)` | Validate and report the `BM25VF1` shard-forest directory, optional `BM25VD1`/`BM25VL1` lexical-upper counters, and raw generation layout metadata from an external segment. `BM25VS1` owned score tables are validated by generation readers, not exposed as row columns yet. | BM25v diagnostics. |
| `psql_bm25s_bm25v_segment_layout_inspect_bytes` | `(segment_bytes bytea)` | `TABLE(format text, generation_id int8, has_shard_forest_metadata bool, shard_forest_metadata_offset int8, shard_forest_metadata_bytes int8, shard_count int8, base_records int8, labels_bytes int8, layout_metadata_offset int8, layout_metadata_bytes int8, hivf_blobs_offset int8, total_shard_rows int8, lexical_upper_metadata_offset int8, lexical_upper_metadata_bytes int8, lexical_upper_field_term_count int8, lexical_upper_posting_count int8, layout_metadata text)` | Validate and report the `BM25VF1` shard-forest directory, optional `BM25VD1`/`BM25VL1` lexical-upper counters, and raw generation layout metadata from a `bytea` segment. `BM25VS1` owned score tables are validated by generation readers, not exposed as row columns yet. | BM25v DB-owned prototype. |
| `psql_bm25s_bm25v_segment_query_l2` | `(segment_path text, query_vector real[], k int4 = 10)` | `TABLE(doc_id int8, rank int4, lower_bound real, gate real, generation_id int8)` | Run the V1 upper-gate L2 candidate scan over an external segment. | BM25v diagnostics. |
| `psql_bm25s_bm25v_segment_query_l2_bytes` | `(segment_bytes bytea, query_vector real[], k int4 = 10)` | `TABLE(doc_id int8, rank int4, lower_bound real, gate real, generation_id int8)` | Run the V1 upper-gate L2 candidate scan over a `bytea` segment. | BM25v DB-owned prototype. |
| `psql_bm25s_bm25v_segment_query_l2_explain` | `(segment_path text, query_vector real[], k int4 = 10)` | `TABLE(generation_id int8, scanned_records int8, candidate_records int8, compressed_bytes_scanned int8, full_vector_bytes_rerank int8, gate real, path text, certificate_state text, stop_reason text, blocks_total int8, blocks_scanned int8, blocks_skipped int8, block_size int4)` | Explain candidate-count, byte-count, gate, certificate state, and block metadata counters for the diagnostic scan. File diagnostics remain full-segment scans. | BM25v diagnostics. |
| `psql_bm25s_bm25v_segment_query_l2_explain_bytes` | `(segment_bytes bytea, query_vector real[], k int4 = 10)` | `TABLE(generation_id int8, scanned_records int8, candidate_records int8, compressed_bytes_scanned int8, full_vector_bytes_rerank int8, gate real, path text, certificate_state text, stop_reason text, blocks_total int8, blocks_scanned int8, blocks_skipped int8, block_size int4)` | Explain candidate-count, byte-count, gate, certificate state, and block metadata counters for a `bytea` segment scan. `bytea` diagnostics remain full-segment scans. | BM25v DB-owned prototype. |
| `psql_bm25s_bm25v_index_publish` | `(index_name regclass, segment_bytes bytea)` | `text` | Publish an immutable BM25v generation into a `USING bm25v` index relation. The generation is visible only to the current transaction until commit; other readers fall back to the previous visible generation. | BM25v index-relation prototype. |
| `psql_bm25s_bm25v_index_compact` | `(index_name regclass)` | `int8` | Rewrite the currently visible generation into a new relfilenode and drop unreachable/older generation pages at commit. Returns reclaimed page count. | BM25v index-relation prototype. |
| `psql_bm25s_bm25v_index_inspect` | `(index_name regclass)` | `TABLE(index_name regclass, has_visible_generation bool, active_generation_id int8, active_directory_block int8, previous_generation_id int8, previous_directory_block int8, newest_generation_id int8, visible_generation_id int8, visible_directory_block int8, base_records int8, dimensions int4, levels int4, segment_total_bytes int8, payload_page_count int4, publish_xid int8, pages int8)` | Inspect the BM25v metapage and currently visible generation directory. | BM25v index-relation prototype. |
| `psql_bm25s_bm25v_index_layout_inspect` | `(index_name regclass)` | `TABLE(index_name regclass, has_visible_generation bool, format text, generation_id int8, has_shard_forest_metadata bool, shard_forest_metadata_offset int8, shard_forest_metadata_bytes int8, shard_count int8, base_records int8, labels_bytes int8, layout_metadata_offset int8, layout_metadata_bytes int8, hivf_blobs_offset int8, total_shard_rows int8, lexical_upper_metadata_offset int8, lexical_upper_metadata_bytes int8, lexical_upper_field_term_count int8, lexical_upper_posting_count int8, layout_metadata text)` | Inspect the visible generation's `BM25VF1` shard-forest directory, optional `BM25VD1`/`BM25VL1` lexical-upper counters, and raw layout metadata from a `USING bm25v` index relation. `BM25VS1` owned score tables are consumed by owned-score diagnostics, not exposed as row columns yet. | BM25v index-relation prototype. |
| `psql_bm25s_bm25v_index_query_l2` | `(index_name regclass, query_vector real[], k int4 = 10)` | `TABLE(doc_id int8, rank int4, lower_bound real, gate real, generation_id int8)` | Run the V1 upper-gate L2 candidate scan over the visible generation stored in a `USING bm25v` index relation. | BM25v index-relation prototype. |
| `psql_bm25s_bm25v_index_query_l2_explain` | `(index_name regclass, query_vector real[], k int4 = 10)` | `TABLE(generation_id int8, scanned_records int8, candidate_records int8, compressed_bytes_scanned int8, full_vector_bytes_rerank int8, gate real, path text, certificate_state text, stop_reason text, blocks_total int8, blocks_scanned int8, blocks_skipped int8, block_size int4, shards_total int8, shards_scanned int8, shards_skipped int8, shard_layout_metadata_bytes int8, payload_pages int4)` | Explain candidate-count, byte-count, gate, certificate state, block-pruning counters, shard-selector counters, and payload-page count for an index-relation scan. | BM25v index-relation prototype. |
| `psql_bm25s_bm25v_index_query_fused` | `(index_name regclass, query_vector real[], node_bm25_upper real[], row_scores real[], vector_weight real = 1.0, k int4 = 10)` | `TABLE(doc_id int8, rank int4, score real, frontier_upper real, topk_threshold real, generation_id int8)` | Run the fused-frontier diagnostic with caller-supplied per-node BM25 upper bounds and exact per-row fused scores. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_explain` | `(index_name regclass, query_vector real[], node_bm25_upper real[], row_scores real[], vector_weight real = 1.0, k int4 = 10)` | `TABLE(generation_id int8, scored_records int8, score_lookups int8, nodes_popped int8, leaves_opened int8, frontier_upper real, topk_threshold real, path text, certificate_state text, stop_reason text, shards_total int8, node_upper_count int8, payload_pages int4, mean_popped_bm25_upper float8, mean_popped_vector_upper float8, bm25_upper_dominant_nodes int8, vector_upper_dominant_nodes int8, hivf_shards_loaded int8, query_label_matched_shards int8, query_label_unmatched_shards int8, query_label_matched_nodes_popped int8, query_label_unmatched_nodes_popped int8, query_label_matched_hivf_shards_loaded int8, query_label_unmatched_hivf_shards_loaded int8, preload_shards_ms float8, upper_source_ms float8, score_source_setup_ms float8, scan_load_shards_ms float8, frontier_ms float8, hivf_load_ms float8, score_lookup_ms float8)` | Explain the explicit-upper fused-frontier diagnostic, including upper-source dominance, hIVF load telemetry, phase timing, and query-label shard/node split counters when labels are available. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_lexical` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], row_scores real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10)` | `TABLE(doc_id int8, rank int4, score real, frontier_upper real, topk_threshold real, generation_id int8)` | Run the same fused-frontier diagnostic, but derive per-node BM25 upper bounds from the generation's `BM25VL1` lexical-upper section using query-time field names and weights. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_lexical_explain` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], row_scores real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10)` | `TABLE(generation_id int8, scored_records int8, score_lookups int8, nodes_popped int8, leaves_opened int8, frontier_upper real, topk_threshold real, path text, certificate_state text, stop_reason text, shards_total int8, node_upper_count int8, payload_pages int4, mean_popped_bm25_upper float8, mean_popped_vector_upper float8, bm25_upper_dominant_nodes int8, vector_upper_dominant_nodes int8, hivf_shards_loaded int8, query_label_matched_shards int8, query_label_unmatched_shards int8, query_label_matched_nodes_popped int8, query_label_unmatched_nodes_popped int8, query_label_matched_hivf_shards_loaded int8, query_label_unmatched_hivf_shards_loaded int8, preload_shards_ms float8, upper_source_ms float8, score_source_setup_ms float8, scan_load_shards_ms float8, frontier_ms float8, hivf_load_ms float8, score_lookup_ms float8)` | Explain the generation-local field-aware lexical-upper fused-frontier diagnostic, including upper-source dominance, hIVF load telemetry, phase timing, and `field:term` query-label shard/node split counters. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_lexical_owned` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10)` | `TABLE(doc_id int8, rank int4, score real, frontier_upper real, topk_threshold real, generation_id int8)` | Run the generation-owned fused diagnostic: derive per-node BM25 upper bounds from `BM25VL1` and read exact row scores from an optional `BM25VS1` score-table section instead of a SQL `row_scores[]` argument. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_lexical_owned_explain` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10)` | `TABLE(generation_id int8, scored_records int8, score_lookups int8, nodes_popped int8, leaves_opened int8, frontier_upper real, topk_threshold real, path text, certificate_state text, stop_reason text, shards_total int8, node_upper_count int8, payload_pages int4, mean_popped_bm25_upper float8, mean_popped_vector_upper float8, bm25_upper_dominant_nodes int8, vector_upper_dominant_nodes int8, hivf_shards_loaded int8, query_label_matched_shards int8, query_label_unmatched_shards int8, query_label_matched_nodes_popped int8, query_label_unmatched_nodes_popped int8, query_label_matched_hivf_shards_loaded int8, query_label_unmatched_hivf_shards_loaded int8, preload_shards_ms float8, upper_source_ms float8, score_source_setup_ms float8, scan_load_shards_ms float8, frontier_ms float8, hivf_load_ms float8, score_lookup_ms float8)` | Explain the generation-owned fused diagnostic. The current `BM25VS1` table is benchmark/query-specific and exists to prove score-source ownership, not final user API stability. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_lexical_row_owned` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10)` | `TABLE(doc_id int8, rank int4, score real, frontier_upper real, topk_threshold real, generation_id int8)` | Run the fused diagnostic with generation-owned lexical row metadata: derive node upper bounds from `BM25VL1`, compute row BM25 scores from query-independent compressed `BM25VR2`, and compute vector scores from stored quantized codes. Query setup keeps only the `BM25VR2` directory/labels in backend memory, coalesces duplicate query labels, and uses bounded query-local score state for selected postings. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10)` | `TABLE(generation_id int8, scored_records int8, score_lookups int8, nodes_popped int8, leaves_opened int8, frontier_upper real, topk_threshold real, path text, certificate_state text, stop_reason text, shards_total int8, node_upper_count int8, payload_pages int4, mean_popped_bm25_upper float8, mean_popped_vector_upper float8, bm25_upper_dominant_nodes int8, vector_upper_dominant_nodes int8, hivf_shards_loaded int8, query_label_matched_shards int8, query_label_unmatched_shards int8, query_label_matched_nodes_popped int8, query_label_unmatched_nodes_popped int8, query_label_matched_hivf_shards_loaded int8, query_label_unmatched_hivf_shards_loaded int8, preload_shards_ms float8, upper_source_ms float8, score_source_setup_ms float8, scan_load_shards_ms float8, frontier_ms float8, hivf_load_ms float8, score_lookup_ms float8)` | Explain the generation-owned lexical-row and vector score-source path, including upper-source dominance, hIVF load telemetry, phase timing, and `field:term` query-label shard/node split counters. It avoids SQL `row_scores[]` and query-specific `BM25VS1`, but remains a BM25v engineering diagnostic. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_vector_owned` | `(index_name regclass, query_vector real[], vector_weight real = 1.0, k int4 = 10)` | `TABLE(doc_id int8, rank int4, score real, frontier_upper real, topk_threshold real, generation_id int8)` | Run the fused-frontier diagnostic with a generation-owned vector score source. Scores are computed from the stored quantized vector codes and avoid SQL `row_scores[]`. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_fused_vector_owned_explain` | `(index_name regclass, query_vector real[], vector_weight real = 1.0, k int4 = 10)` | `TABLE(generation_id int8, scored_records int8, score_lookups int8, nodes_popped int8, leaves_opened int8, frontier_upper real, topk_threshold real, path text, certificate_state text, stop_reason text, shards_total int8, node_upper_count int8, payload_pages int4, mean_popped_bm25_upper float8, mean_popped_vector_upper float8, bm25_upper_dominant_nodes int8, vector_upper_dominant_nodes int8, hivf_shards_loaded int8, query_label_matched_shards int8, query_label_unmatched_shards int8, query_label_matched_nodes_popped int8, query_label_unmatched_nodes_popped int8, query_label_matched_hivf_shards_loaded int8, query_label_unmatched_hivf_shards_loaded int8, preload_shards_ms float8, upper_source_ms float8, score_source_setup_ms float8, scan_load_shards_ms float8, frontier_ms float8, hivf_load_ms float8, score_lookup_ms float8)` | Explain the generation-owned vector score source path, including upper-source dominance, hIVF load telemetry, and phase timing. Query-label counters remain unmatched for vector-only calls without labels. This is exact relative to the stored quantized representation, not a full-vector rerank replacement. | BM25v fused diagnostic. |
| `psql_bm25s_bm25v_index_query_source_union` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10, initial_multiplier real = 1.0, max_multiplier real = 16.0, growth real = 2.0, scheduler text = 'adaptive_stable', stream_prefetch_row_cap int8 = 0)` | `TABLE(doc_id int8, ctid tid, rank int4, score real, bm25_score real, vector_score real, generation_id int8)` | Run the first generation-owned source-union diagnostic. It reads `BM25VP2` RQ-affine vector metadata when available, falls back to `BM25VP1` scalar-bound/PQ ADC vector metadata for older generations, reads `BM25VR2` lexical row candidate order, grows source budgets with cached axis-adaptive logic, and exact-reranks the final union through the existing generation-owned score source. `ctid` is populated from optional `BM25VI1` heap TID map metadata when present. `bm25_score` and `vector_score` expose the weighted score components used in the final fused score. `scheduler` currently accepts `adaptive_stable`, `lexical_biased_verify`, `source_aware_verify`, `source_aware_verify_pq`, `source_aware_verify_tail_prefetch`, `source_aware_verify_exact_eval`, `source_aware_verify_half_vector`, `source_aware_verify_tail_vector_upper`, `source_aware_verify_scalar_bound`, or `source_aware_verify_rq_affine` for A/B diagnostics. `stream_prefetch_row_cap = 0` uses the built-in dynamic cap. | BM25v source-union diagnostic. |
| `psql_bm25s_bm25v_index_query_source_union_explain` | `(index_name regclass, query_vector real[], query_terms text[], field_names text[], field_weights real[], bm25_weight real = 1.0, vector_weight real = 1.0, bm25_pivot real = 8.0, k int4 = 10, initial_multiplier real = 1.0, max_multiplier real = 16.0, growth real = 2.0, scheduler text = 'adaptive_stable', stream_prefetch_row_cap int8 = 0)` | `TABLE(generation_id int8, result_count int8, exact_rerank_count int8, exact_score_evaluations int8, vector_probe_score_evaluations int8, bm25_probe_score_evaluations int8, bm25_bound_skippable_probes int8, bm25_bound_skippable_score_evaluations int8, expansions int8, vector_source_count int8, bm25_source_count int8, vector_order_count int8, bm25_order_count int8, vector_scanned_rows int8, vector_scan_ranges int8, vector_label_matched_ranges int8, bm25_touched_rows int8, vector_candidate_count int8, bm25_candidate_count int8, union_candidate_count int8, final_vector_multiplier real, final_bm25_multiplier real, stop_reason text, payload_pages int4, vector_source_ms float8, bm25_source_ms float8, score_source_setup_ms float8, adaptive_ms float8, ..., bm25_bound_vector_upper_prefetch_* diagnostics, BM25VC1 field-term stream diagnostics, BM25VU3/BM25VU4 gather split diagnostics, source_union_probe_bound_* diagnostics, score_source_lexical_block_upper_* diagnostics)` | Explain the source-union diagnostic, including source counts, shortlist telemetry, source multiplier choices, scheduler stop reason, probe score-evaluation overhead, safe BM25/vector upper-bound skippability, ordered row-upper prefetch locality, VU3/VU4 map/record page-read split, compressed field/term stream decode telemetry, generation-owned `BM25RW1` lexical block-upper metadata telemetry and certified source-order pruning counters, explicit stream-prefetched/row-cap/over-cap status, discarded branch-probe score work, payload page count, and phase timing. `exact_rerank_count` is the final union candidate count; `exact_score_evaluations` is the number of concrete score materializations and can be lower when bound-aware probes skip impossible rows. `source_union_probe_bound_*` reports bound checks, skipped rows, vector-upper cache hits/misses, and bound-check timing at the source-union probe layer. | BM25v source-union diagnostic. |

## Index Maintenance / Operational Diagnostics

Use these to inspect index state, maintain mutable indexes, or prewarm shared
generation cache state for connection pools.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_index_details` | `(index_name regclass)` | `TABLE(index_name regclass, source_type text, docs int8, index_bytes int8, pages int8, stale bool, consistency text, rebuilds int8, pending_writes int8, pending_deletes int8, delta_records int8, delta_bytes int8, auto_rebuild_threshold int4, auto_rebuild_delta_bytes int4, auto_rebuild_churn_ratio float8, query_overlay_max_records int4, query_overlay_max_bytes int4)` | Inspect physical index state, consistency mode, pending maintenance debt, and active policy parameters. | Diagnostics/ops. |
| `psql_bm25s_index_policy_recommend` | `(index_name regclass, profile text = 'balanced')` | `TABLE(index_name regclass, profile text, confidence text, recommended_options text, recommended_consistency text, recommended_auto_rebuild_threshold int4, recommended_auto_rebuild_delta_bytes int4, recommended_auto_rebuild_churn_ratio float8, matches_current bool, refresh_now bool, docs int8, pending_total int8, reason text)` | Recommend policy settings for a named workload profile. | Ops helper. |
| `psql_bm25s_index_refresh` | `(index_name regclass)` | `text` | Force refresh/rebuild. | Manual maintenance. |
| `psql_bm25s_index_maintain` | `(index_name regclass)` | `text` | Run maintenance. | Manual/scheduled maintenance. |
| `psql_bm25s_index_try_maintain` | `(index_name regclass)` | `text` | Try-lock maintenance primitive. | Scheduler-safe maintenance. |
| `psql_bm25s_index_maintain_due` | `(max_indexes integer = 1)` | `TABLE(index_oid regclass, result text)` | Maintain due indexes. | Scheduler/pg_cron integration. |
| `psql_bm25s_generation_cache_preload` | `(index_name regclass)` | `text` | Preload index payload into generation cache. | Connection-pool warmup. |
| `psql_bm25s_generation_cache_state` | `(index_name regclass)` | `text` | Inspect generation cache state. | Cache diagnostics. |
| `psql_bm25s_generation_cache_clear` | `()` | `int4` | Clear generation cache. | Cache ops/debugging. |

## Local Match / Score Helpers

These helpers evaluate one supplied document value at a time. They are useful
for diagnostics, SQL composition, and scalar text handling outside an index
scan, but they do not run index top-k retrieval.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_match_query` | `(doc_tokens text[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_tokens varchar[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text text, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text varchar, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `boolean` | Match one document value with index-bound query options. | Local non-top-k helper. |
| `psql_bm25s_match_prepared_query` | `(doc_tokens text[], prepared_query)`<br>`(doc_tokens varchar[], prepared_query)`<br>`(doc_text text, prepared_query)`<br>`(doc_text varchar, prepared_query)` | `boolean` | Match one document value against a prepared query. | Local non-top-k helper. |
| `psql_bm25s_score_query` | `(doc_tokens text[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_tokens varchar[], index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text text, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)`<br>`(doc_text varchar, index_name regclass, query_text text, lowercase bool = NULL, stopwords text[] = NULL, stem_english bool = NULL, fold_diacritics bool = NULL)` | `float8` | Score one document value with index-bound query options. | Local non-top-k helper. |
| `psql_bm25s_score_prepared_query` | `(doc_tokens text[], prepared_query)`<br>`(doc_tokens varchar[], prepared_query)`<br>`(doc_text text, prepared_query)`<br>`(doc_text varchar, prepared_query)` | `float8` | Score one document value against a prepared query. | Local non-top-k helper. |

## Tokenization / Normalization

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_tokenize_text` | `(input_text text, lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Tokenize scalar text. | Tokenization helper. |
| `psql_bm25s_normalize_tokens` | `(tokens text[], lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(tokens varchar[], lowercase bool = true, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text[]` | Normalize token arrays.<br>Normalize varchar token arrays. | Tokenization helper. |

## Highlight / Snippet

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_highlight` | `(doc_tokens text[], query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_tokens varchar[], query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text text, query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text varchar, query_text text, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Highlight matches for token arrays or scalar text. | UI helper. |
| `psql_bm25s_snippet` | `(doc_tokens text[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_tokens varchar[], query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text text, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)`<br>`(doc_text varchar, query_text text, max_tokens int4 = 24, start_tag text = '<b>', end_tag text = '</b>', lowercase bool = false, stopwords text[] = NULL, stem_english bool = false, fold_diacritics bool = false)` | `text` | Build highlighted snippets for token arrays or scalar text. | UI helper. |

## Result Types

These composite types are visible because the SQL APIs return or accept them.

| Type | Structure | Used By | Notes |
|---|---|---|---|
| `psql_bm25s_result_hit` | `(ctid tid, doc_id int4, score real)` | table query and fusion | Main rowset query result type. |
| `psql_bm25s_result_prepared_query` | `(index_name regclass, query_text text, lowercase bool, stopwords text[], stem_english bool, fold_diacritics bool)` | prepared query helpers | Carries query text plus index-bound tokenizer options. |
| `psql_bm25s_result_ranked_query` | `(prepared_query, order_tokens text[], k int4, weight_mask real[])` | filtered/ranked helpers | Bundles filter and order state. |
| `psql_bm25s_result_fusion_weighted_query` | `(prepared_query, weight real)` | weighted fusion | Query plus weight. |
| `psql_bm25s_result_fusion_field_query` | `(field_name text, weighted_query)` | field-labeled fusion helpers | Field label plus weighted query. |
| `psql_bm25s_result_hybrid_candidate` | `(source_name text, ctid tid, raw_value real, source_rank int4, weight real, normalizer text, direction text)` | hybrid fusion | Generic BM25/vector/rank candidate. |
| `psql_bm25s_result_hybrid_hit` | `(ctid tid, score real, source_count int4, source_names text[], raw_values real[], normalized_scores real[], weighted_scores real[], ranks int4[])` | hybrid fusion | Fused result plus source details. |

## Advanced Planner / Fast-Path Diagnostics

These functions are user-visible because they inspect SQL plans and index
eligibility, but they are diagnostics. They should not be treated as part of
the ordinary retrieval API flow.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_fast_path_advice` | `(index_name regclass)` | `jsonb` | Summarize supported API/operator paths for one index. | Advanced diagnostics. |
| `psql_bm25s_fast_path_plan` | `(index_name regclass, explain_plan jsonb)` | `jsonb` | Analyze an existing EXPLAIN JSON plan. | Advanced diagnostics. |
| `psql_bm25s_fast_path_explain` | `(index_name regclass, sql_text text)` | `jsonb` | Run EXPLAIN and analyze fast-path usage. | Advanced diagnostics. |

## Operator Support Functions

These functions back PostgreSQL operators and opclasses. They remain
catalog-visible, but users should normally call the operators or public query
APIs instead.

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_op_score_ids` | `(doc_ids int4[], query_ids int4[])` | `float8` | Score function behind ids `<=>`. | Operator support. |
| `psql_bm25s_op_score_tokens` | `(doc_tokens text[], query_tokens text[])`<br>`(doc_tokens text[], query_tokens varchar[])`<br>`(doc_tokens varchar[], query_tokens text[])`<br>`(doc_tokens varchar[], query_tokens varchar[])` | `float8` | Score function behind token `<=>`. | Operator support. |
| `psql_bm25s_op_score_scalar_text` | `(doc_text text, query_tokens text[])`<br>`(doc_text text, query_tokens varchar[])`<br>`(doc_text varchar, query_tokens text[])`<br>`(doc_text varchar, query_tokens varchar[])` | `float8` | Score function behind scalar text/varchar `<=>`. | Operator support. |
| `psql_bm25s_op_match_query_tokens` | `(doc_tokens text[], query_text text)`<br>`(doc_tokens varchar[], query_text text)` | `boolean` | Match function behind token-array `@@`. | Operator support. |
| `psql_bm25s_op_match_query_scalar` | `(doc_text text, query_text text)`<br>`(doc_text varchar, query_text text)` | `boolean` | Match function behind scalar text/varchar `@@`. | Operator support. |
| `psql_bm25s_op_match_prepared_query` | `(doc_tokens text[], prepared_query)`<br>`(doc_tokens varchar[], prepared_query)` | `boolean` | Match function behind token-array `@@@`. | Operator support. |
| `psql_bm25s_op_match_prepared_query_scalar` | `(doc_text text, prepared_query)`<br>`(doc_text varchar, prepared_query)` | `boolean` | Match function behind scalar text/varchar `@@@`. | Operator support. |

## Extension / Catalog Internals

Some objects cannot be hidden completely without a larger storage/type or
operator redesign. They remain catalog-visible because PostgreSQL resolves
access methods, custom types, operators, and opclasses through catalog entries,
but they are not user-facing APIs.

| Object | Current Status | Why It Remains | Future Plan |
|---|---|---|---|
| `psql_bm25s_handler` | `support` | PostgreSQL needs the access-method handler to create and use `USING psql_bm25s` indexes. | Keep catalog-visible; do not document as user API. |
| `psql_bm25s_in`, `psql_bm25s_out`, `psql_bm25s_recv`, `psql_bm25s_send` | `support` | PostgreSQL custom type I/O functions must be catalog-visible for `psql_bm25s_index`. | Keep until a larger storage/type cleanup removes or replaces the SQL type. |
| Operator support functions | `support` | `<=>`, `@@`, `@@@`, and opclasses resolve their backing functions through PostgreSQL catalogs. | Keep catalog-visible for now; consider internal naming/schema cleanup only if it does not complicate operator resolution. |
| `psql_bm25s_index` type | `support` | The serialized payload representation is still used by type I/O and historical upgrade paths. | Keep as an internal catalog type for now; revisit after raw payload SQL functions stay removed for a release cycle. |

Catalog-visible internal functions:

| Function | Parameters | Returns | Purpose | Scope |
|---|---|---|---|---|
| `psql_bm25s_handler` | `(internal)` | `index_am_handler` | PostgreSQL index access method handler. | Extension internal. |
| `psql_bm25s_in` | `(cstring)` | `psql_bm25s_index` | Text input for custom type. | Type internal. |
| `psql_bm25s_out` | `(psql_bm25s_index)` | `cstring` | Text output for custom type. | Type internal. |
| `psql_bm25s_recv` | `(internal)` | `psql_bm25s_index` | Binary input for custom type. | Type internal. |
| `psql_bm25s_send` | `(psql_bm25s_index)` | `bytea` | Binary output for custom type. | Type internal. |
