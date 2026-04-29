-- 0.4.1 updates binary behavior, refreshes scheduler-helper priority, and
-- adds the experimental BM25v index-relation storage prototype.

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
    query_overlay_max_bytes int4,
    query_overlay_timeout_ms int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_index_details'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE OR REPLACE FUNCTION psql_bm25s_index_maintain_due(
    max_indexes integer DEFAULT 1
)
RETURNS TABLE(index_oid regclass, result text)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    candidate regclass;
    extension_schema name;
    attempt text;
    emitted integer := 0;
BEGIN
    IF max_indexes IS NULL OR max_indexes < 1 THEN
        RETURN;
    END IF;

    SELECT n.nspname
    INTO extension_schema
    FROM pg_extension e
    JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'psql_bm25s';

    IF extension_schema IS NULL THEN
        RAISE EXCEPTION 'psql_bm25s extension schema not found';
    END IF;

    FOR candidate IN EXECUTE format(
        $query$
        SELECT c.oid::regclass
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_am am ON am.oid = c.relam
        JOIN pg_catalog.pg_index i ON i.indexrelid = c.oid
        CROSS JOIN LATERAL %I.psql_bm25s_index_details(
            c.oid::regclass
        ) AS d
        WHERE c.relkind = 'i'
          AND am.amname = 'psql_bm25s'
          AND i.indisvalid
          AND i.indisready
          AND pg_catalog.pg_has_role(c.relowner, 'USAGE')
          AND coalesce(c.reloptions, ARRAY[]::text[])
              @> ARRAY['consistency=eventual']::text[]
          AND d.consistency = 'eventual'
          AND (
              d.stale
              OR (
                  d.pending_writes + d.pending_deletes > 0
                  AND (
                      d.pending_writes + d.pending_deletes <> d.delta_records
                      OR (
                          d.auto_rebuild_threshold > 0
                          AND d.pending_writes + d.pending_deletes
                              >= d.auto_rebuild_threshold
                      )
                      OR d.query_overlay_max_records = 0
                      OR d.delta_records > d.query_overlay_max_records
                      OR d.query_overlay_max_bytes = 0
                      OR d.delta_bytes > d.query_overlay_max_bytes
                  )
              )
          )
        ORDER BY d.stale DESC,
                 (
                     d.pending_writes + d.pending_deletes > 0
                     AND (
                         d.pending_writes + d.pending_deletes
                             <> d.delta_records
                         OR (
                             d.auto_rebuild_threshold > 0
                             AND d.pending_writes + d.pending_deletes
                                 >= d.auto_rebuild_threshold
                         )
                         OR d.query_overlay_max_records = 0
                         OR d.delta_records > d.query_overlay_max_records
                         OR d.query_overlay_max_bytes = 0
                         OR d.delta_bytes > d.query_overlay_max_bytes
                     )
                 ) DESC,
                 GREATEST(
                     d.pending_writes + d.pending_deletes,
                     d.delta_records
                 ) DESC,
                 d.delta_bytes DESC,
                 c.oid
        $query$,
        extension_schema
    )
    LOOP
        EXECUTE format(
            'SELECT %I.psql_bm25s_index_try_maintain($1)',
            extension_schema
        )
        INTO attempt
        USING candidate;
        IF attempt NOT LIKE '%reason=no_pending%'
           AND attempt NOT LIKE '%reason=lock_busy%'
           AND attempt NOT LIKE '%reason=concurrent_change%' THEN
            index_oid := candidate;
            result := attempt;
            RETURN NEXT;
            emitted := emitted + 1;
            IF emitted >= max_indexes THEN
                RETURN;
            END IF;
        END IF;
    END LOOP;
END;
$$;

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

CREATE FUNCTION psql_bm25s_bm25v_segment_inspect(segment_path text)
RETURNS TABLE(
    format text,
    generation_id int8,
    base_records int8,
    dimensions int4,
    levels int4,
    code_bytes_per_record int4,
    full_vector_bytes_per_record int4,
    total_bytes int8,
    code_payload_bytes int8,
    full_vector_bytes int8,
    segment_to_full_vector_ratio float8,
    mins_offset int8,
    steps_offset int8,
    errors_offset int8,
    doc_ids_offset int8,
    codes_offset int8,
    block_size int4,
    block_count int8,
    block_metadata_offset int8,
    block_metadata_bytes int8,
    flags int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_inspect'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_segment_inspect_bytes(segment_bytes bytea)
RETURNS TABLE(
    format text,
    generation_id int8,
    base_records int8,
    dimensions int4,
    levels int4,
    code_bytes_per_record int4,
    full_vector_bytes_per_record int4,
    total_bytes int8,
    code_payload_bytes int8,
    full_vector_bytes int8,
    segment_to_full_vector_ratio float8,
    mins_offset int8,
    steps_offset int8,
    errors_offset int8,
    doc_ids_offset int8,
    codes_offset int8,
    block_size int4,
    block_count int8,
    block_metadata_offset int8,
    block_metadata_bytes int8,
    flags int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_inspect_bytes'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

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

CREATE FUNCTION psql_bm25s_bm25v_segment_query_l2(
    segment_path text,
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
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_query_l2'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_segment_query_l2_bytes(
    segment_bytes bytea,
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
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_query_l2_bytes'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION psql_bm25s_bm25v_segment_query_l2_explain(
    segment_path text,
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
    block_size int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_query_l2_explain'
LANGUAGE C VOLATILE STRICT PARALLEL UNSAFE;

CREATE FUNCTION psql_bm25s_bm25v_segment_query_l2_explain_bytes(
    segment_bytes bytea,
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
    block_size int4
)
AS 'MODULE_PATHNAME', 'psql_bm25s_bm25v_segment_query_l2_explain_bytes'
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
    lexical_upper_metadata_offset int8,
    lexical_upper_metadata_bytes int8,
    lexical_upper_field_term_count int8,
    lexical_upper_posting_count int8,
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
