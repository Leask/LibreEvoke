-- 0.4.3 refreshes the BM25v layout inspection SQL surface so PostgreSQL can
-- expose optional BM25VL1 lexical-upper trailer counters.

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
