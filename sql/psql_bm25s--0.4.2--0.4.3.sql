-- generated release upgrade
DROP FUNCTION IF EXISTS psql_bm25s_index_details(regclass);

CREATE FUNCTION psql_bm25s_index_details(index_name regclass)
RETURNS TABLE(
    index_name regclass,
    source_type text,
    docs int8,
    index_bytes int8,
    pages int8,
    stale bool,
    consistency text,
    rebuilds int8,
    pending_writes int8,
    pending_deletes int8,
    delta_records int8,
    delta_bytes int8,
    auto_rebuild_threshold int4,
    auto_rebuild_delta_bytes int4,
    auto_rebuild_churn_ratio float8,
    query_overlay_max_records int4,
    query_overlay_max_bytes int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_index_details'
LANGUAGE C STABLE PARALLEL SAFE;

-- 0.4.3 refreshes the BM25v layout inspection SQL surface so PostgreSQL can
-- expose optional BM25VL1 lexical-upper counters, and adds BM25VD1/BM25VS1
-- fused diagnostic helpers.

DROP FUNCTION IF EXISTS psql_bm25s_bm25v_segment_layout_inspect(text);
DROP FUNCTION IF EXISTS psql_bm25s_bm25v_segment_layout_inspect_bytes(bytea);
DROP FUNCTION IF EXISTS psql_bm25s_bm25v_index_layout_inspect(regclass);

CREATE FUNCTION psql_bm25s_bm25v_segment_layout_inspect(segment_path text)
RETURNS TABLE(
    format text,
    generation_id int8,
    has_shard_forest_metadata bool,
    shard_forest_metadata_offset int8,
    shard_forest_metadata_bytes int8,
    shard_count int8,
    base_records int8,
    labels_bytes int8,
    layout_metadata_offset int8,
    layout_metadata_bytes int8,
    hivf_blobs_offset int8,
    total_shard_rows int8,
    lexical_upper_metadata_offset int8,
    lexical_upper_metadata_bytes int8,
    lexical_upper_field_term_count int8,
    lexical_upper_posting_count int8,
    layout_metadata text
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_layout_inspect'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_segment_layout_inspect_bytes(
    segment_bytes bytea
)
RETURNS TABLE(
    format text,
    generation_id int8,
    has_shard_forest_metadata bool,
    shard_forest_metadata_offset int8,
    shard_forest_metadata_bytes int8,
    shard_count int8,
    base_records int8,
    labels_bytes int8,
    layout_metadata_offset int8,
    layout_metadata_bytes int8,
    hivf_blobs_offset int8,
    total_shard_rows int8,
    lexical_upper_metadata_offset int8,
    lexical_upper_metadata_bytes int8,
    lexical_upper_field_term_count int8,
    lexical_upper_posting_count int8,
    layout_metadata text
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_layout_inspect_bytes'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_layout_inspect(index_name regclass)
RETURNS TABLE(
    index_name regclass,
    has_visible_generation bool,
    format text,
    generation_id int8,
    has_shard_forest_metadata bool,
    shard_forest_metadata_offset int8,
    shard_forest_metadata_bytes int8,
    shard_count int8,
    base_records int8,
    labels_bytes int8,
    layout_metadata_offset int8,
    layout_metadata_bytes int8,
    hivf_blobs_offset int8,
    total_shard_rows int8,
    lexical_upper_metadata_offset int8,
    lexical_upper_metadata_bytes int8,
    lexical_upper_field_term_count int8,
    lexical_upper_posting_count int8,
    layout_metadata text
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_layout_inspect'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_lexical(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    row_scores real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    bm25_pivot real DEFAULT 8.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    doc_id int8,
    rank int4,
    score real,
    frontier_upper real,
    topk_threshold real,
    generation_id int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_fused_lexical'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_lexical_explain(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    row_scores real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    bm25_pivot real DEFAULT 8.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    generation_id int8,
    scored_records int8,
    score_lookups int8,
    nodes_popped int8,
    leaves_opened int8,
    frontier_upper real,
    topk_threshold real,
    path text,
    certificate_state text,
    stop_reason text,
    shards_total int8,
    node_upper_count int8,
    payload_pages int4,
    mean_popped_bm25_upper float8,
    mean_popped_vector_upper float8,
    bm25_upper_dominant_nodes int8,
    vector_upper_dominant_nodes int8,
    hivf_shards_loaded int8,
    query_label_matched_shards int8,
    query_label_unmatched_shards int8,
    query_label_matched_nodes_popped int8,
    query_label_unmatched_nodes_popped int8,
    query_label_matched_hivf_shards_loaded int8,
    query_label_unmatched_hivf_shards_loaded int8,
    preload_shards_ms float8,
    upper_source_ms float8,
    score_source_setup_ms float8,
    scan_load_shards_ms float8,
    frontier_ms float8,
    hivf_load_ms float8,
    score_lookup_ms float8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_fused_lexical_explain'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_lexical_owned(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    bm25_pivot real DEFAULT 8.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    doc_id int8,
    rank int4,
    score real,
    frontier_upper real,
    topk_threshold real,
    generation_id int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_fused_lexical_owned'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_lexical_owned_explain(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    bm25_pivot real DEFAULT 8.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    generation_id int8,
    scored_records int8,
    score_lookups int8,
    nodes_popped int8,
    leaves_opened int8,
    frontier_upper real,
    topk_threshold real,
    path text,
    certificate_state text,
    stop_reason text,
    shards_total int8,
    node_upper_count int8,
    payload_pages int4,
    mean_popped_bm25_upper float8,
    mean_popped_vector_upper float8,
    bm25_upper_dominant_nodes int8,
    vector_upper_dominant_nodes int8,
    hivf_shards_loaded int8,
    query_label_matched_shards int8,
    query_label_unmatched_shards int8,
    query_label_matched_nodes_popped int8,
    query_label_unmatched_nodes_popped int8,
    query_label_matched_hivf_shards_loaded int8,
    query_label_unmatched_hivf_shards_loaded int8,
    preload_shards_ms float8,
    upper_source_ms float8,
    score_source_setup_ms float8,
    scan_load_shards_ms float8,
    frontier_ms float8,
    hivf_load_ms float8,
    score_lookup_ms float8
)
AS 'MODULE_PATHNAME',
   'psql_bm25s_bm25v_index_query_fused_lexical_owned_explain'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_lexical_row_owned(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    bm25_pivot real DEFAULT 8.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    doc_id int8,
    rank int4,
    score real,
    frontier_upper real,
    topk_threshold real,
    generation_id int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_fused_lexical_row_owned'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain(
    index_name regclass,
    query_vector real[],
    query_terms text[],
    field_names text[],
    field_weights real[],
    bm25_weight real DEFAULT 1.0,
    vector_weight real DEFAULT 1.0,
    bm25_pivot real DEFAULT 8.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    generation_id int8,
    scored_records int8,
    score_lookups int8,
    nodes_popped int8,
    leaves_opened int8,
    frontier_upper real,
    topk_threshold real,
    path text,
    certificate_state text,
    stop_reason text,
    shards_total int8,
    node_upper_count int8,
    payload_pages int4,
    mean_popped_bm25_upper float8,
    mean_popped_vector_upper float8,
    bm25_upper_dominant_nodes int8,
    vector_upper_dominant_nodes int8,
    hivf_shards_loaded int8,
    query_label_matched_shards int8,
    query_label_unmatched_shards int8,
    query_label_matched_nodes_popped int8,
    query_label_unmatched_nodes_popped int8,
    query_label_matched_hivf_shards_loaded int8,
    query_label_unmatched_hivf_shards_loaded int8,
    preload_shards_ms float8,
    upper_source_ms float8,
    score_source_setup_ms float8,
    scan_load_shards_ms float8,
    frontier_ms float8,
    hivf_load_ms float8,
    score_lookup_ms float8
)
AS 'MODULE_PATHNAME',
   'psql_bm25s_bm25v_index_query_fused_lexical_row_owned_explain'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_vector_owned(
    index_name regclass,
    query_vector real[],
    vector_weight real DEFAULT 1.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    doc_id int8,
    rank int4,
    score real,
    frontier_upper real,
    topk_threshold real,
    generation_id int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_fused_vector_owned'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_fused_vector_owned_explain(
    index_name regclass,
    query_vector real[],
    vector_weight real DEFAULT 1.0,
    k int4 DEFAULT 10
)
RETURNS TABLE(
    generation_id int8,
    scored_records int8,
    score_lookups int8,
    nodes_popped int8,
    leaves_opened int8,
    frontier_upper real,
    topk_threshold real,
    path text,
    certificate_state text,
    stop_reason text,
    shards_total int8,
    node_upper_count int8,
    payload_pages int4,
    mean_popped_bm25_upper float8,
    mean_popped_vector_upper float8,
    bm25_upper_dominant_nodes int8,
    vector_upper_dominant_nodes int8,
    hivf_shards_loaded int8,
    query_label_matched_shards int8,
    query_label_unmatched_shards int8,
    query_label_matched_nodes_popped int8,
    query_label_unmatched_nodes_popped int8,
    query_label_matched_hivf_shards_loaded int8,
    query_label_unmatched_hivf_shards_loaded int8,
    preload_shards_ms float8,
    upper_source_ms float8,
    score_source_setup_ms float8,
    scan_load_shards_ms float8,
    frontier_ms float8,
    hivf_load_ms float8,
    score_lookup_ms float8
)
AS 'MODULE_PATHNAME',
   'psql_bm25s_bm25v_index_query_fused_vector_owned_explain'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;
