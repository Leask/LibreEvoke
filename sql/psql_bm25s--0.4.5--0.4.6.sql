-- 0.4.6 moves on-disk payloads to append-only generations. Existing 0.4.5
-- indexes that still use the legacy page-data layout must be rebuilt during
-- extension upgrade; otherwise the new reader intentionally reports the old
-- storage layout as unsupported.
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

DO $$
DECLARE
    extension_schema name;
    candidate regclass;
    state text;
    refreshed integer := 0;
BEGIN
    SELECT n.nspname
    INTO extension_schema
    FROM pg_catalog.pg_extension e
    JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'psql_bm25s';

    IF extension_schema IS NULL THEN
        RAISE EXCEPTION 'psql_bm25s extension schema not found';
    END IF;

    FOR candidate IN
        SELECT c.oid::regclass
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_am am ON am.oid = c.relam
        JOIN pg_catalog.pg_index i ON i.indexrelid = c.oid
        WHERE c.relkind = 'i'
          AND am.amname = 'psql_bm25s'
          AND i.indisvalid
          AND i.indisready
        ORDER BY c.oid
    LOOP
        EXECUTE format(
            'SELECT %I.psql_bm25s_generation_cache_state($1)',
            extension_schema
        )
        INTO state
        USING candidate;

        IF state LIKE '%payload_health_reason=unsupported_storage_layout%' THEN
            RAISE NOTICE
                'refreshing legacy psql_bm25s index % for 0.4.6 storage',
                candidate;
            EXECUTE format(
                'SELECT %I.psql_bm25s_index_refresh($1)',
                extension_schema
            )
            INTO state
            USING candidate;
            refreshed := refreshed + 1;
        END IF;
    END LOOP;

    IF refreshed > 0 THEN
        RAISE NOTICE
            'refreshed % legacy psql_bm25s index(es) for 0.4.6 storage',
            refreshed;
    END IF;
END;
$$;
