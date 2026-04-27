-- 0.4.1 updates binary behavior for oversized delta payloads and adds the
-- experimental BM25v index-relation storage prototype.

CREATE FUNCTION psql_bm25s_bm25v_handler(internal)
RETURNS index_am_handler
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_handler'
LANGUAGE C;

CREATE ACCESS METHOD bm25v TYPE INDEX HANDLER psql_bm25s_bm25v_handler;

COMMENT ON ACCESS METHOD bm25v IS
'Experimental BM25v immutable-generation storage access method';

CREATE OPERATOR CLASS bm25v_bytea_ops
DEFAULT FOR TYPE bytea USING bm25v AS
    STORAGE bytea;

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
    layout_metadata text
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_layout_inspect_bytes'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_publish(
    index_name regclass,
    segment_bytes bytea
)
RETURNS text
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_publish'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_compact(index_name regclass)
RETURNS int8
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_compact'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_inspect(index_name regclass)
RETURNS TABLE(
    index_name regclass,
    has_visible_generation bool,
    active_generation_id int8,
    active_directory_block int8,
    previous_generation_id int8,
    previous_directory_block int8,
    newest_generation_id int8,
    visible_generation_id int8,
    visible_directory_block int8,
    base_records int8,
    dimensions int4,
    levels int4,
    segment_total_bytes int8,
    payload_page_count int4,
    publish_xid int8,
    pages int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_inspect'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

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
    layout_metadata text
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_layout_inspect'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_l2(
    index_name regclass,
    query_vector real[],
    k int4 DEFAULT 10
)
RETURNS TABLE(
    doc_id int8,
    rank int4,
    lower_bound real,
    gate real,
    generation_id int8
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_l2'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_index_query_l2_explain(
    index_name regclass,
    query_vector real[],
    k int4 DEFAULT 10
)
RETURNS TABLE(
    generation_id int8,
    scanned_records int8,
    candidate_records int8,
    compressed_bytes_scanned int8,
    full_vector_bytes_rerank int8,
    gate real,
    path text,
    certificate_state text,
    stop_reason text,
    blocks_total int8,
    blocks_scanned int8,
    blocks_skipped int8,
    block_size int4,
    shards_total int8,
    shards_scanned int8,
    shards_skipped int8,
    shard_layout_metadata_bytes int8,
    payload_pages int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_index_query_l2_explain'
LANGUAGE C STABLE STRICT PARALLEL UNSAFE;
