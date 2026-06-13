CREATE TYPE ii42_index;

CREATE FUNCTION ii42_handler(internal)
RETURNS index_am_handler
AS 'MODULE_PATHNAME', 'ii42_handler'
LANGUAGE C;

CREATE FUNCTION ii42_in(cstring)
RETURNS ii42_index
AS 'MODULE_PATHNAME', 'ii42_in'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_out(ii42_index)
RETURNS cstring
AS 'MODULE_PATHNAME', 'ii42_out'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_recv(internal)
RETURNS ii42_index
AS 'MODULE_PATHNAME', 'ii42_recv'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_send(ii42_index)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_send'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE TYPE ii42_index (
    INPUT = ii42_in,
    OUTPUT = ii42_out,
    RECEIVE = ii42_recv,
    SEND = ii42_send,
    INTERNALLENGTH = variable,
    STORAGE = extended,
    ALIGNMENT = int4
);

CREATE TYPE ii42_result_hit AS (
    ctid tid,
    doc_id int4,
    score real
);

CREATE TYPE ii42_result_prepared_query AS (
    index_name regclass,
    query_text text,
    lowercase boolean,
    stopwords text[],
    stem_english boolean,
    fold_diacritics boolean
);

CREATE TYPE ii42_result_ranked_query AS (
    prepared_query ii42_result_prepared_query,
    order_tokens text[],
    k int4,
    weight_mask real[]
);

CREATE TYPE ii42_result_fusion_weighted_query AS (
    prepared_query ii42_result_prepared_query,
    weight real
);

CREATE TYPE ii42_result_fusion_field_query AS (
    field_name text,
    weighted_query ii42_result_fusion_weighted_query
);

CREATE TYPE ii42_result_hybrid_candidate AS (
    source_name text,
    ctid tid,
    raw_value real,
    source_rank int4,
    weight real,
    normalizer text,
    direction text
);

CREATE TYPE ii42_result_hybrid_hit AS (
    ctid tid,
    score real,
    source_count int4,
    source_names text[],
    raw_values real[],
    normalized_scores real[],
    weighted_scores real[],
    ranks int4[]
);

CREATE ACCESS METHOD ii42 TYPE INDEX HANDLER ii42_handler;

COMMENT ON ACCESS METHOD ii42 IS
'BM25S index access method backed by a serialized eager sparse index';

CREATE FUNCTION ii42_index_details(index_name regclass)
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
AS 'MODULE_PATHNAME', 'ii42_index_details'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_generation_cache_clear()
RETURNS int4
AS 'MODULE_PATHNAME', 'ii42_generation_cache_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_generation_cache_state(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_generation_cache_state'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_try_maintenance_lock(index_name regclass)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_index_try_maintenance_lock'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_maintenance_unlock(index_name regclass)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_index_maintenance_unlock'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_maintenance_lock_held(index_name regclass)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_index_maintenance_lock_held'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_try_maintenance_lock(regclass) IS
$ii42_comment$
Try to acquire the ii42 per-index maintenance lock used by C background
workers. SQL maintenance wrappers use this to deduplicate manual or external
scheduler calls with worker-driven native semantic apply/fold lifecycle work.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_maintenance_unlock(regclass) IS
$ii42_comment$
Release the ii42 per-index maintenance lock acquired by
ii42_index_try_maintenance_lock. This is an internal lifecycle coordination
helper for SQL maintenance wrappers.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_maintenance_lock_held(regclass) IS
$ii42_comment$
Return whether the current backend already holds the ii42 per-index maintenance
lock. Locked native semantic helpers use this to enforce their caller-owned lock
contract instead of treating `caller_must_hold_maintenance_lock` as metadata.
$ii42_comment$;

CREATE FUNCTION ii42_index_native_semantic_delta_status(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_delta_status'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_delta_validate(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_delta_validate'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_delta_store(
    index_name regclass,
    payload bytea,
    record_count int4 DEFAULT 0
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_delta_store'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_delta_load(index_name regclass)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_delta_load'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_delta_clear(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_delta_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_tail_status(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tail_status'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_sidecar_state(
    index_name regclass
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_sidecar_state'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_payload_state(
    index_name regclass
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_payload_state'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_batch_state(
    index_name regclass,
    max_rows int4
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_batch_state'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_tail_payload_load(
    index_name regclass
)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tail_payload_load'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_tail_clear(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tail_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_tail_store(
    index_name regclass,
    semantic_payload bytea,
    semantic_record_count int4,
    tombstone_payload bytea,
    tombstone_record_count int4
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tail_store'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_status(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_status'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_set(
    index_name regclass,
    pending_encode int4,
    pending_replace int4,
    pending_delete int4,
    failed int4,
    pending_bytes int8
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_set'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_status(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_status'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_validate(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_validate'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_store(
    index_name regclass,
    payload bytea,
    record_count int4 DEFAULT 0
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_store'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_load(
    index_name regclass
)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_load'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_debt_log_clear(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_debt_log_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_tombstone_status(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tombstone_status'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_tombstone_validate(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tombstone_validate'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_tombstone_store(
    index_name regclass,
    payload bytea,
    record_count int4 DEFAULT 0
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tombstone_store'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_native_semantic_tombstone_load(
    index_name regclass
)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tombstone_load'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_index_native_semantic_tombstone_clear(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_native_semantic_tombstone_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_native_semantic_delta_status(regclass) IS
'Return A200g native index-relation semantic delta page counters.';

COMMENT ON FUNCTION ii42_index_native_semantic_delta_validate(regclass) IS
'Validate A200g native semantic delta metapage and payload-page structure.';

COMMENT ON FUNCTION ii42_index_native_semantic_delta_store(regclass, bytea, int4)
IS
'Store one A200g native semantic delta payload in ii42 index pages while holding the per-index maintenance lock.';

COMMENT ON FUNCTION ii42_index_native_semantic_delta_load(regclass) IS
'Load the current A200g native semantic delta payload from ii42 index pages.';

COMMENT ON FUNCTION ii42_index_native_semantic_delta_clear(regclass) IS
'Clear the current A200g native semantic delta metapage pointer while holding the per-index maintenance lock.';

COMMENT ON FUNCTION ii42_index_native_semantic_tail_status(regclass) IS
'Return one A210 C-level status line for native semantic delta, debt-log, and tombstone tail segments.';

COMMENT ON FUNCTION ii42_index_native_semantic_sidecar_state(regclass) IS
'Return structured A210 native semantic delta, debt-log, and tombstone page state directly from the index metapage and validators.';

COMMENT ON FUNCTION
ii42_index_native_semantic_debt_log_payload_state(regclass) IS
'Return structured A210 native semantic debt-log payload state, checksum, and loaded snapshot directly from index pages.';

COMMENT ON FUNCTION
ii42_index_native_semantic_debt_log_batch_state(regclass, int4) IS
'Return a bounded A210 native semantic debt-log batch directly selected and summarized from index pages.';

COMMENT ON FUNCTION ii42_index_native_semantic_tail_payload_load(regclass) IS
'Load A210 native semantic delta and tombstone tail payloads as one C-level bundle.';

COMMENT ON FUNCTION ii42_index_native_semantic_tail_clear(regclass) IS
'Clear A210 native semantic delta, debt-log, and tombstone tail segments in one C maintenance primitive while holding the per-index maintenance lock.';

COMMENT ON FUNCTION ii42_index_native_semantic_tail_store(
    regclass,
    bytea,
    int4,
    bytea,
    int4
) IS
'Store A210 native semantic delta and tombstone tail segments through one C maintenance primitive while holding the per-index maintenance lock.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_status(regclass) IS
'Return the A210 native index-relation semantic debt counter mirror.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_set(
    regclass,
    int4,
    int4,
    int4,
    int4,
    int8
) IS
'Update the A210 native semantic debt counter mirror from the SQL debt ledger.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_log_status(regclass) IS
'Return the A210 native semantic debt log page counters.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_log_validate(regclass) IS
'Validate A210 native semantic debt log metapage and payload-page structure.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_log_store(
    regclass,
    bytea,
    int4
) IS
'Store an opaque A210 native semantic debt record log in ii42 index pages.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_log_load(regclass) IS
'Load the current opaque A210 native semantic debt record log from ii42 pages.';

COMMENT ON FUNCTION ii42_index_native_semantic_debt_log_clear(regclass) IS
'Clear the current A210 native semantic debt log metapage pointer.';

COMMENT ON FUNCTION ii42_index_native_semantic_tombstone_status(regclass) IS
'Return the A210 native semantic tombstone page counters.';

COMMENT ON FUNCTION ii42_index_native_semantic_tombstone_validate(regclass) IS
'Validate A210 native semantic tombstone metapage and payload-page structure.';

COMMENT ON FUNCTION ii42_index_native_semantic_tombstone_store(
    regclass,
    bytea,
    int4
) IS
'Store an opaque A210 native semantic tombstone payload in ii42 index pages while holding the per-index maintenance lock.';

COMMENT ON FUNCTION ii42_index_native_semantic_tombstone_load(regclass) IS
'Load the current opaque A210 native semantic tombstone payload from ii42 pages.';

COMMENT ON FUNCTION ii42_index_native_semantic_tombstone_clear(regclass) IS
'Clear the current A210 native semantic tombstone metapage pointer while holding the per-index maintenance lock.';

CREATE FUNCTION ii42_bytea_sha256(payload bytea)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_bytea_sha256'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_bytea_sha256(bytea) IS
'Return a lowercase SHA-256 hex digest for native payload integrity checks.';

CREATE FUNCTION ii42_native_semantic_delta_bundle(
    payload bytea,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS bytea
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    metadata_with_checksum jsonb;
    metadata_bytes bytea;
    payload_len int4;
    metadata_len int4;
BEGIN
    IF payload IS NULL THEN
        RAISE EXCEPTION 'ii42 native semantic payload must not be null';
    END IF;

    payload_len := octet_length(payload);
    metadata_with_checksum := COALESCE(metadata, '{}'::jsonb)
        || jsonb_build_object(
            'native_payload_sha256', ii42_bytea_sha256(payload),
            'native_payload_bytes', payload_len
        );
    metadata_bytes := convert_to(metadata_with_checksum::text, 'UTF8');
    metadata_len := octet_length(metadata_bytes);

    RETURN convert_to(
        'II42NSB1'
        || lpad(metadata_len::text, 12, '0')
        || lpad(payload_len::text, 12, '0'),
        'UTF8'
    ) || metadata_bytes || payload;
END;
$$;

CREATE FUNCTION ii42_native_semantic_delta_metadata(native_bytes bytea)
RETURNS jsonb
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    metadata_len_text text;
    payload_len_text text;
    metadata_len int4;
    payload_len int4;
BEGIN
    IF native_bytes IS NULL THEN
        RETURN '{}'::jsonb;
    END IF;
    IF octet_length(native_bytes) < 32
        OR substring(native_bytes FROM 1 FOR 8)
            <> convert_to('II42NSB1', 'UTF8') THEN
        RETURN '{}'::jsonb;
    END IF;

    metadata_len_text :=
        convert_from(substring(native_bytes FROM 9 FOR 12), 'UTF8');
    payload_len_text :=
        convert_from(substring(native_bytes FROM 21 FOR 12), 'UTF8');
    IF metadata_len_text !~ '^[0-9]{12}$'
        OR payload_len_text !~ '^[0-9]{12}$' THEN
        RAISE EXCEPTION 'invalid ii42 native semantic bundle header';
    END IF;
    metadata_len := metadata_len_text::int4;
    payload_len := payload_len_text::int4;
    IF octet_length(native_bytes) <> 32 + metadata_len + payload_len THEN
        RAISE EXCEPTION 'invalid ii42 native semantic bundle length';
    END IF;
    IF metadata_len = 0 THEN
        RETURN '{}'::jsonb;
    END IF;

    RETURN convert_from(
        substring(native_bytes FROM 33 FOR metadata_len),
        'UTF8'
    )::jsonb;
END;
$$;

CREATE FUNCTION ii42_native_semantic_delta_payload(native_bytes bytea)
RETURNS bytea
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    metadata_len_text text;
    payload_len_text text;
    metadata_len int4;
    payload_len int4;
BEGIN
    IF native_bytes IS NULL THEN
        RETURN ''::bytea;
    END IF;
    IF octet_length(native_bytes) < 32
        OR substring(native_bytes FROM 1 FOR 8)
            <> convert_to('II42NSB1', 'UTF8') THEN
        RETURN native_bytes;
    END IF;

    metadata_len_text :=
        convert_from(substring(native_bytes FROM 9 FOR 12), 'UTF8');
    payload_len_text :=
        convert_from(substring(native_bytes FROM 21 FOR 12), 'UTF8');
    IF metadata_len_text !~ '^[0-9]{12}$'
        OR payload_len_text !~ '^[0-9]{12}$' THEN
        RAISE EXCEPTION 'invalid ii42 native semantic bundle header';
    END IF;
    metadata_len := metadata_len_text::int4;
    payload_len := payload_len_text::int4;
    IF octet_length(native_bytes) <> 32 + metadata_len + payload_len THEN
        RAISE EXCEPTION 'invalid ii42 native semantic bundle length';
    END IF;

    RETURN substring(native_bytes FROM 33 + metadata_len FOR payload_len);
END;
$$;

COMMENT ON FUNCTION ii42_native_semantic_delta_bundle(bytea, jsonb) IS
'Pack native semantic delta payload bytes with currentness metadata.';

COMMENT ON FUNCTION ii42_native_semantic_delta_metadata(bytea) IS
'Return metadata from an A210 native semantic delta bundle, or empty JSON for raw payload bytes.';

COMMENT ON FUNCTION ii42_native_semantic_delta_payload(bytea) IS
'Return query payload bytes from a native semantic delta bundle or raw payload.';

CREATE FUNCTION ii42_native_semantic_tail_delta_payload(native_tail bytea)
RETURNS bytea
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    delta_len_text text;
    tombstone_len_text text;
    delta_len int4;
    tombstone_len int4;
BEGIN
    IF native_tail IS NULL THEN
        RETURN ''::bytea;
    END IF;
    IF octet_length(native_tail) < 32
        OR substring(native_tail FROM 1 FOR 8)
            <> convert_to('II42NST1', 'UTF8') THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle header';
    END IF;

    delta_len_text :=
        convert_from(substring(native_tail FROM 9 FOR 12), 'UTF8');
    tombstone_len_text :=
        convert_from(substring(native_tail FROM 21 FOR 12), 'UTF8');
    IF delta_len_text !~ '^[0-9]{12}$'
        OR tombstone_len_text !~ '^[0-9]{12}$' THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle header';
    END IF;
    delta_len := delta_len_text::int4;
    tombstone_len := tombstone_len_text::int4;
    IF octet_length(native_tail) <> 32 + delta_len + tombstone_len THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle length';
    END IF;

    RETURN substring(native_tail FROM 33 FOR delta_len);
END;
$$;

CREATE FUNCTION ii42_native_semantic_tail_tombstone_payload(native_tail bytea)
RETURNS bytea
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    delta_len_text text;
    tombstone_len_text text;
    delta_len int4;
    tombstone_len int4;
BEGIN
    IF native_tail IS NULL THEN
        RETURN ''::bytea;
    END IF;
    IF octet_length(native_tail) < 32
        OR substring(native_tail FROM 1 FOR 8)
            <> convert_to('II42NST1', 'UTF8') THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle header';
    END IF;

    delta_len_text :=
        convert_from(substring(native_tail FROM 9 FOR 12), 'UTF8');
    tombstone_len_text :=
        convert_from(substring(native_tail FROM 21 FOR 12), 'UTF8');
    IF delta_len_text !~ '^[0-9]{12}$'
        OR tombstone_len_text !~ '^[0-9]{12}$' THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle header';
    END IF;
    delta_len := delta_len_text::int4;
    tombstone_len := tombstone_len_text::int4;
    IF octet_length(native_tail) <> 32 + delta_len + tombstone_len THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle length';
    END IF;

    RETURN substring(native_tail FROM 33 + delta_len FOR tombstone_len);
END;
$$;

CREATE FUNCTION ii42_native_semantic_tail_metadata(native_tail bytea)
RETURNS jsonb
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    delta_len_text text;
    tombstone_len_text text;
    delta_len int4;
    tombstone_len int4;
    delta_payload bytea;
    tombstone_payload bytea;
BEGIN
    IF native_tail IS NULL THEN
        RETURN jsonb_build_object(
            'format', 'II42NST1',
            'native_tail_bundle_bytes', 0,
            'delta_payload_bytes', 0,
            'tombstone_payload_bytes', 0,
            'native_tail_bundle_sha256', NULL,
            'delta_payload_sha256', NULL,
            'tombstone_payload_sha256', NULL
        );
    END IF;
    IF octet_length(native_tail) < 32
        OR substring(native_tail FROM 1 FOR 8)
            <> convert_to('II42NST1', 'UTF8') THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle header';
    END IF;

    delta_len_text :=
        convert_from(substring(native_tail FROM 9 FOR 12), 'UTF8');
    tombstone_len_text :=
        convert_from(substring(native_tail FROM 21 FOR 12), 'UTF8');
    IF delta_len_text !~ '^[0-9]{12}$'
        OR tombstone_len_text !~ '^[0-9]{12}$' THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle header';
    END IF;
    delta_len := delta_len_text::int4;
    tombstone_len := tombstone_len_text::int4;
    IF octet_length(native_tail) <> 32 + delta_len + tombstone_len THEN
        RAISE EXCEPTION 'invalid ii42 native semantic tail bundle length';
    END IF;

    delta_payload := substring(native_tail FROM 33 FOR delta_len);
    tombstone_payload := substring(
        native_tail FROM 33 + delta_len FOR tombstone_len
    );

    RETURN jsonb_build_object(
        'format', 'II42NST1',
        'native_tail_bundle_bytes', octet_length(native_tail),
        'delta_payload_bytes', delta_len,
        'tombstone_payload_bytes', tombstone_len,
        'native_tail_bundle_sha256', ii42_bytea_sha256(native_tail),
        'delta_payload_sha256', CASE
            WHEN delta_len = 0 THEN NULL
            ELSE ii42_bytea_sha256(delta_payload)
        END,
        'tombstone_payload_sha256', CASE
            WHEN tombstone_len = 0 THEN NULL
            ELSE ii42_bytea_sha256(tombstone_payload)
        END
    );
END;
$$;

COMMENT ON FUNCTION ii42_native_semantic_tail_delta_payload(bytea) IS
'Return the native semantic delta bundle bytes from an A210 tail payload bundle.';

COMMENT ON FUNCTION ii42_native_semantic_tail_tombstone_payload(bytea) IS
'Return native semantic tombstone bytes from an A210 tail payload bundle.';

COMMENT ON FUNCTION ii42_native_semantic_tail_metadata(bytea) IS
'Return checksums and byte counts from an A210 native semantic tail payload bundle.';

CREATE FUNCTION ii42_generation_cache_state_json(index_name regclass)
RETURNS jsonb
LANGUAGE sql STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH state AS (
        SELECT ii42_generation_cache_state(index_name) AS raw_state
    ),
    details AS (
        SELECT *
        FROM ii42_index_details(index_name)
    )
    SELECT jsonb_build_object(
        'raw_state', raw_state,
        'cache_epoch',
            (regexp_match(raw_state, 'cache_epoch=([0-9]+)'))[1]::int8,
        'generation', jsonb_build_object(
            'share_eligible',
                (regexp_match(raw_state, 'share_eligible=(true|false)'))[1]
                    ::boolean,
            'share_required',
                (regexp_match(raw_state, 'share_required=(true|false)'))[1]
                    ::boolean,
            'descriptor_present',
                (
                    regexp_match(
                        raw_state,
                        'descriptor_present=(true|false)'
                    )
                )[1]::boolean,
            'descriptor_valid',
                (
                    regexp_match(
                        raw_state,
                        'descriptor_valid=(true|false)'
                    )
                )[1]::boolean,
            'mapped_size',
                (regexp_match(raw_state, 'mapped_size=([0-9]+)'))[1]::int8,
            'payload_health',
                (regexp_match(raw_state, 'payload_health=([^,]+)'))[1],
            'payload_health_reason',
                (
                    regexp_match(
                        raw_state,
                        'payload_health_reason=([^,]+)'
                    )
                )[1],
            'payload_expected_bytes',
                (
                    regexp_match(
                        raw_state,
                        'payload_expected_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'payload_capacity_bytes',
                (
                    regexp_match(
                        raw_state,
                        'payload_capacity_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'rebuild_required',
                (
                    regexp_match(raw_state, 'rebuild_required=(true|false)')
                )[1]::boolean,
            'rebuild_admitted',
                (
                    regexp_match(raw_state, 'rebuild_admitted=(true|false)')
                )[1]::boolean,
            'rebuild_builder',
                (regexp_match(raw_state, 'rebuild_builder=([^,]+)'))[1],
            'index_bytes',
                (regexp_match(raw_state, 'index_bytes=([0-9]+)'))[1]::int8,
            'docs',
                (regexp_match(raw_state, 'docs=([0-9]+)'))[1]::int8,
            'locator',
                (regexp_match(raw_state, 'locator=([^,)]+)'))[1]
        ),
        'shared_preload', jsonb_build_object(
            'configured_mb',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_configured_mb=([0-9]+)'
                    )
                )[1]::int4,
            'available',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_available=(true|false)'
                    )
                )[1]::boolean,
            'arena_size',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_arena_size=([0-9]+)'
                    )
                )[1]::int8,
            'used',
                (
                    regexp_match(raw_state, 'shared_preload_used=([0-9]+)')
                )[1]::int8,
            'entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_entries=([0-9]+)'
                    )
                )[1]::int4,
            'ready_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_ready_entries=([0-9]+)'
                    )
                )[1]::int4,
            'obsolete_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_obsolete_entries=([0-9]+)'
                    )
                )[1]::int4,
            'reusable_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_reusable_entries=([0-9]+)'
                    )
                )[1]::int4,
            'reusable_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_reusable_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'refcounted_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_refcounted_entries=([0-9]+)'
                    )
                )[1]::int4,
            'generic_blob_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_generic_blob_entries=([0-9]+)'
                    )
                )[1]::int4,
            'generic_blob_ready_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_generic_blob_ready_entries=([0-9]+)'
                    )
                )[1]::int4,
            'generic_blob_refcounted_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_generic_blob_refcounted_entries=([0-9]+)'
                    )
                )[1]::int4,
            'generic_blob_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_generic_blob_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'generic_blob_unref_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_generic_blob_unref_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'base_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_base_entries=([0-9]+)'
                    )
                )[1]::int4,
            'text_delta_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_text_delta_entries=([0-9]+)'
                    )
                )[1]::int4,
            'semantic_delta_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_semantic_delta_entries=([0-9]+)'
                    )
                )[1]::int4,
            'tombstone_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_tombstone_entries=([0-9]+)'
                    )
                )[1]::int4,
            'text_delta_current',
                (
                    regexp_match(
                        raw_state,
                        'shared_text_delta_current=(true|false)'
                    )
                )[1]::boolean,
            'text_delta_loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_text_delta_loading=(true|false)'
                    )
                )[1]::boolean,
            'tombstone_current',
                (
                    regexp_match(
                        raw_state,
                        'shared_tombstone_current=(true|false)'
                    )
                )[1]::boolean,
            'tombstone_loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_tombstone_loading=(true|false)'
                    )
                )[1]::boolean,
            'resident',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_resident=(true|false)'
                    )
                )[1]::boolean,
            'loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_loading=(true|false)'
                    )
                )[1]::boolean
        ),
        'maintenance', jsonb_build_object(
            'active_background_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_background_workers=([0-9]+)'
                    )
                )[1]::int4,
            'active_preload_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_preload_workers=([0-9]+)'
                    )
                )[1]::int4,
            'active_index_maintenance_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_index_maintenance_workers=([0-9]+)'
                    )
                )[1]::int4,
            'active_maintenance_workers',
                (
                    regexp_match(
                        raw_state,
                        'active_maintenance_workers=([0-9]+)'
                    )
                )[1]::int4,
            'pending_maintenance_worker_launches',
                (
                    regexp_match(
                        raw_state,
                        'pending_maintenance_worker_launches=([0-9]+)'
                    )
                )[1]::int4,
            'foreground_delta_offload_wakeups',
                (
                    regexp_match(
                        raw_state,
                        'foreground_delta_offload_wakeups=([0-9]+)'
                    )
                )[1]::int8,
            'foreground_delta_local_builds',
                (
                    regexp_match(
                        raw_state,
                        'foreground_delta_local_builds=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_cycle_age_ms',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_cycle_age_ms=(-?[0-9]+)'
                    )
                )[1]::int8
        ),
        'debt', jsonb_build_object(
            'pending_writes',
                (regexp_match(raw_state, 'pending_writes=([0-9]+)'))[1]
                    ::int8,
            'pending_deletes',
                (regexp_match(raw_state, 'pending_deletes=([0-9]+)'))[1]
                    ::int8,
            'pending_total',
                (
                    (regexp_match(raw_state, 'pending_writes=([0-9]+)'))[1]
                        ::int8
                    + (
                        regexp_match(
                            raw_state,
                            'pending_deletes=([0-9]+)'
                        )
                    )[1]::int8
                ),
            'delta_records',
                (regexp_match(raw_state, 'delta_records=([0-9]+)'))[1]
                    ::int8,
            'delta_bytes',
                (regexp_match(raw_state, 'delta_bytes=([0-9]+)'))[1]::int8,
            'counter_only',
                (
                    (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8
                        + (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8
                    ) > 0
                    AND (
                        regexp_match(raw_state, 'delta_records=([0-9]+)')
                    )[1]::int8 = 0
                )
        ),
        'native_semantic_delta', jsonb_build_object(
            'present',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_present=(true|false)'
                    )
                )[1]::boolean,
            'valid',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_valid=(true|false)'
                    )
                )[1]::boolean,
            'validation_reason',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_validation_reason=([^,]+)'
                    )
                )[1],
            'validation_checked_pages',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_validation_checked_pages=([0-9]+)'
                    )
                )[1]::int4,
            'validation_failed_ordinal',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_validation_failed_ordinal=([0-9]+)'
                    )
                )[1]::int8,
            'start_blkno',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_start_blkno=([0-9]+)'
                    )
                )[1]::int8,
            'data_pages',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_pages=([0-9]+)'
                    )
                )[1]::int4,
            'generation',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_generation=([0-9]+)'
                    )
                )[1]::int8,
            'record_count',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_records=([0-9]+)'
                    )
                )[1]::int8,
            'bytes',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_delta_bytes=([0-9]+)'
                    )
                )[1]::int8
        ),
        'native_semantic_debt', jsonb_build_object(
            'counter_mirror_attached', true,
            'pending_encode_tuples',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_pending_encode=([0-9]+)'
                    )
                )[1]::int8,
            'pending_replace_tuples',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_pending_replace=([0-9]+)'
                    )
                )[1]::int8,
            'pending_delete_tuples',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_pending_delete=([0-9]+)'
                    )
                )[1]::int8,
            'pending_total_tuples',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_pending_total=([0-9]+)'
                    )
                )[1]::int8,
            'failed_tuples',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_failed=([0-9]+)'
                    )
                )[1]::int8,
            'pending_encode_bytes_estimate',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_pending_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'counter_generation',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_counter_generation=([0-9]+)'
                    )
                )[1]::int8,
            'log_pages_attached', true,
            'log_present',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_present=(true|false)'
                    )
                )[1]::boolean,
            'log_valid',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_valid=(true|false)'
                    )
                )[1]::boolean,
            'log_validation_reason',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_validation_reason=([^,]+)'
                    )
                )[1],
            'log_validation_checked_pages',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_validation_checked_pages=([0-9]+)'
                    )
                )[1]::int4,
            'log_validation_failed_ordinal',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_validation_failed_ordinal=([0-9]+)'
                    )
                )[1]::int8,
            'log_start_blkno',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_start_blkno=([0-9]+)'
                    )
                )[1]::int8,
            'log_data_pages',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_pages=([0-9]+)'
                    )
                )[1]::int4,
            'log_generation',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_generation=([0-9]+)'
                    )
                )[1]::int8,
            'log_record_count',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_records=([0-9]+)'
                    )
                )[1]::int8,
            'log_bytes',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_debt_log_bytes=([0-9]+)'
                    )
                )[1]::int8
        ),
        'native_semantic_tombstone', jsonb_build_object(
            'pages_attached', true,
            'present',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_present=(true|false)'
                    )
                )[1]::boolean,
            'valid',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_valid=(true|false)'
                    )
                )[1]::boolean,
            'validation_reason',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_validation_reason=([^,]+)'
                    )
                )[1],
            'validation_checked_pages',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_validation_checked_pages=([0-9]+)'
                    )
                )[1]::int4,
            'validation_failed_ordinal',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_validation_failed_ordinal=([0-9]+)'
                    )
                )[1]::int8,
            'start_blkno',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_start_blkno=([0-9]+)'
                    )
                )[1]::int8,
            'data_pages',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_pages=([0-9]+)'
                    )
                )[1]::int4,
            'generation',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_generation=([0-9]+)'
                    )
                )[1]::int8,
            'record_count',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_records=([0-9]+)'
                    )
                )[1]::int8,
            'bytes',
                (
                    regexp_match(
                        raw_state,
                        'native_semantic_tombstone_bytes=([0-9]+)'
                    )
                )[1]::int8
        ),
        'shared_holder_effective', jsonb_build_object(
            'base_resident',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_resident=(true|false)'
                    )
                )[1]::boolean,
            'lexical_delta_covered',
                (
                    (regexp_match(raw_state, 'pending_writes=([0-9]+)'))[1]
                        ::int8 = 0
                    OR (
                        regexp_match(
                            raw_state,
                            'shared_text_delta_current=(true|false)'
                        )
                    )[1]::boolean
                ),
            'tombstone_delta_covered',
                (
                    (
                        regexp_match(raw_state, 'pending_deletes=([0-9]+)')
                    )[1]::int8 = 0
                    OR (
                        regexp_match(
                            raw_state,
                            'shared_tombstone_current=(true|false)'
                        )
                    )[1]::boolean
                ),
            'lexical_delta_publish_due',
                (
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_resident=(true|false)'
                        )
                    )[1]::boolean
                    AND (
                        regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        )
                    )[1]::int8 > 0
                    AND NOT (
                        regexp_match(
                            raw_state,
                            'shared_text_delta_current=(true|false)'
                        )
                    )[1]::boolean
                ),
            'tombstone_delta_publish_due',
                (
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_resident=(true|false)'
                        )
                    )[1]::boolean
                    AND
                    (
                        regexp_match(raw_state, 'pending_deletes=([0-9]+)')
                    )[1]::int8 > 0
                    AND NOT (
                        regexp_match(
                            raw_state,
                            'shared_tombstone_current=(true|false)'
                        )
                    )[1]::boolean
                ),
            'covered_delta_query_complete',
                (
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_resident=(true|false)'
                        )
                    )[1]::boolean
                    AND (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8 = 0
                        OR (
                            regexp_match(
                                raw_state,
                                'shared_text_delta_current=(true|false)'
                            )
                        )[1]::boolean
                    )
                    AND (
                        (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8 = 0
                        OR (
                            regexp_match(
                                raw_state,
                                'shared_tombstone_current=(true|false)'
                            )
                        )[1]::boolean
                    )
                ),
            'covered_delta_fold_due',
                (
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_resident=(true|false)'
                        )
                    )[1]::boolean
                    AND (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8
                        + (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8
                    ) > 0
                    AND (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8 = 0
                        OR (
                            regexp_match(
                                raw_state,
                                'shared_text_delta_current=(true|false)'
                            )
                        )[1]::boolean
                    )
                    AND (
                        (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8 = 0
                        OR (
                            regexp_match(
                                raw_state,
                                'shared_tombstone_current=(true|false)'
                            )
                        )[1]::boolean
                    )
                    AND (
                        COALESCE(details.stale, false)
                        OR (
                            regexp_match(
                                raw_state,
                                'rebuild_required=(true|false)'
                            )
                        )[1]::boolean
                        OR (
                            COALESCE(
                                details.auto_rebuild_threshold,
                                0
                            ) > 0
                            AND (
                                (regexp_match(
                                    raw_state,
                                    'pending_writes=([0-9]+)'
                                ))[1]::int8
                                + (
                                    regexp_match(
                                        raw_state,
                                        'pending_deletes=([0-9]+)'
                                    )
                                )[1]::int8
                            ) >= COALESCE(
                                details.auto_rebuild_threshold,
                                0
                            )
                        )
                        OR (
                            COALESCE(
                                details.auto_rebuild_delta_bytes,
                                0
                            ) > 0
                            AND (
                                regexp_match(
                                    raw_state,
                                    'delta_bytes=([0-9]+)'
                                )
                            )[1]::int8 >= COALESCE(
                                details.auto_rebuild_delta_bytes,
                                0
                            )
                        )
                    )
                ),
            'has_shared_delta',
                COALESCE(
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_text_delta_entries=([0-9]+)'
                        )
                    )[1]::int4,
                    0
                ) > 0
                OR COALESCE(
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_semantic_delta_entries=([0-9]+)'
                        )
                    )[1]::int4,
                    0
                ) > 0
                OR COALESCE(
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_tombstone_entries=([0-9]+)'
                        )
                    )[1]::int4,
                    0
                ) > 0,
            'foreground_offload_observed',
                COALESCE(
                    (
                        regexp_match(
                            raw_state,
                            'foreground_delta_offload_wakeups=([0-9]+)'
                        )
                    )[1]::int8,
                    0
                ) > 0,
            'counter_only_debt',
                (
                    (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8
                        + (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8
                    ) > 0
                    AND (
                        regexp_match(raw_state, 'delta_records=([0-9]+)')
                    )[1]::int8 = 0
                ),
            'needs_background_convergence',
                (
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_available=(true|false)'
                        )
                    )[1]::boolean
                    AND (
                        regexp_match(
                            raw_state,
                            'shared_preload_resident=(true|false)'
                        )
                    )[1]::boolean
                    AND (
                        (
                            (regexp_match(
                                raw_state,
                                'pending_writes=([0-9]+)'
                            ))[1]::int8 > 0
                            AND NOT (
                                regexp_match(
                                    raw_state,
                                    'shared_text_delta_current=(true|false)'
                                )
                            )[1]::boolean
                        )
                        OR (
                            (regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            ))[1]::int8 > 0
                            AND NOT (
                                regexp_match(
                                    raw_state,
                                    'shared_tombstone_current=(true|false)'
                                )
                            )[1]::boolean
                        )
                    )
                    AND (
                        (regexp_match(
                            raw_state,
                            'pending_writes=([0-9]+)'
                        ))[1]::int8
                        + (
                            regexp_match(
                                raw_state,
                                'pending_deletes=([0-9]+)'
                            )
                        )[1]::int8
                    ) > 0
                )
        )
    )
    FROM state, details;
$$;

COMMENT ON FUNCTION ii42_generation_cache_state_json(regclass) IS
'Return structured generation/shared-preload/native-semantic state for operator checks and schedulers. The legacy text state remains available for compatibility.';

CREATE FUNCTION ii42_index_shared_preload_resident(index_name regclass)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_index_shared_preload_resident'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_index_shared_preload_resident(regclass) IS
'Return true when the ii42 index currently has a shared-preload resident holder.';

CREATE FUNCTION ii42_generation_cache_preload(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_generation_cache_preload'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_policy_recommend(
    index_name regclass,
    profile text DEFAULT 'balanced'
)
RETURNS TABLE(
    index_name regclass,
    profile text,
    confidence text,
    recommended_options text,
    recommended_consistency text,
    recommended_auto_rebuild_threshold int4,
    recommended_auto_rebuild_delta_bytes int4,
    recommended_auto_rebuild_churn_ratio float8,
    matches_current bool,
    refresh_now bool,
    docs int8,
    pending_total int8,
    reason text
)
AS 'MODULE_PATHNAME', 'ii42_index_policy_recommend'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_fast_path_advice(index_name regclass)
RETURNS jsonb
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH idx AS (
        SELECT
            am.amname AS access_method,
            i.indnatts AS indnatts,
            a.atttypid::regtype::text AS doc_type,
            EXISTS (
                SELECT 1
                FROM unnest(coalesce(idx.reloptions, ARRAY[]::text[])) AS opt
                WHERE opt = 'field_aware=true'
            ) AS field_aware
        FROM pg_class idx
        JOIN pg_index i
            ON i.indexrelid = idx.oid
        JOIN pg_am am
            ON am.oid = idx.relam
        LEFT JOIN pg_attribute a
            ON a.attrelid = idx.oid
           AND a.attnum = 1
           AND NOT a.attisdropped
        WHERE idx.oid = $1
    )
    SELECT CASE
        WHEN access_method <> 'ii42' THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api', NULL,
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Index does not use the ii42 access method.'
                ]::text[])
            )
        WHEN indnatts > 1
            AND field_aware
            AND doc_type IN (
                'text[]',
                'character varying[]',
                'varchar[]',
                'text',
                'character varying',
                'varchar'
            ) THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'ii42_field_aware_query_tokens(index_name, query_tokens, field_names, weights, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Field-aware indexes use field-scoped internal tokens.',
                    'Generic token and simple raw-query APIs search all fields with equal weight.',
                    'Use ii42_field_aware_query_tokens(...) or ii42_field_aware_query(...) for custom field weights.'
                ]::text[])
            )
        WHEN indnatts > 1
            AND doc_type IN ('text[]', 'character varying[]', 'varchar[]') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'ii42_query_tokens(index_name, query_tokens, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Multicolumn fusion indexes use direct regclass retrieval APIs.',
                    '@@, @@@, and <=> are not exposed for multicolumn fusion indexes.',
                    'Use ii42_query_tokens(...) or ii42_query(...) for fused retrieval.'
                ]::text[])
            )
        WHEN indnatts > 1
            AND doc_type IN ('text', 'character varying', 'varchar') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'ii42_query(index_name, query_text, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Scalar multicolumn fusion indexes use direct regclass retrieval APIs.',
                    '@@, @@@, and <=> are not exposed for multicolumn fusion indexes.',
                    'Each indexed scalar column is tokenized with the index text options before fusion.'
                ]::text[])
            )
        WHEN doc_type IN ('text[]', 'character varying[]', 'varchar[]') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', true,
                'supports_prepared_match', true,
                'supports_ordering', true,
                'supports_filtered_ranked', true,
                'canonical_api',
                    'ii42_query(index_name, query_text, ...)',
                'recommended_filter',
                    'tokens @@@ ii42_prepared_query(index_name, query_text, ...)',
                'recommended_order',
                    'ORDER BY tokens <=> ii42_order_tokens(index_name, query_text, ...) ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    '@@ is a boolean text predicate.',
                    '@@@ is the structured prepared-query predicate.',
                    '<=> aligns to BM25 ordering only when PostgreSQL uses a real ii42 index scan.',
                    'For filtered ranked SQL, prefer @@@ plus ii42_order_tokens(index_name, query_text, ...).'
                ]::text[])
            )
        WHEN doc_type IN ('text', 'character varying', 'varchar') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', true,
                'supports_prepared_match', true,
                'supports_ordering', true,
                'supports_filtered_ranked', true,
                'canonical_api',
                    'ii42_query(index_name, query_text, ...)',
                'recommended_filter',
                    'column @@@ ii42_prepared_query(index_name, query_text, ...)',
                'recommended_order',
                    'ORDER BY column <=> ii42_order_tokens(index_name, query_text, ...) ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    '@@ is available for plain-text filtering on scalar text and varchar indexes.',
                    '@@@ is the structured prepared-query predicate and is preferred when text options matter.',
                    '<=> aligns to BM25 ordering only when PostgreSQL uses a real ii42 index scan.',
                    'Outside a real index scan, scalar text and varchar operators use explicit query options, not hidden index reloptions.',
                    'ii42_prepared_query(index_name, ...) resolves omitted scalar text options from the named index reloptions.',
                    'When text options matter outside index scans, prefer ii42_match_query(...), ii42_score_query(...), or explicit ii42_prepared_query(...) and ii42_order_tokens(...).',
                    'Phrase and verified retrieval retokenize heap values with the index text options.'
                ]::text[])
            )
        WHEN doc_type IN ('integer[]', 'int4[]') THEN
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', true,
                'supports_filtered_ranked', false,
                'canonical_api',
                    'ii42_query_ids(index_name, query_ids, ...)',
                'recommended_filter', NULL,
                'recommended_order',
                    'ORDER BY token_ids <=> query_ids ASC LIMIT k',
                'notes', to_jsonb(ARRAY[
                    'int4[] indexes only expose ordered retrieval through <=>.',
                    'No @@ or @@@ predicate operators are defined for int4[] indexes.',
                    'Use ii42_query_ids(...) for the clearest exact BM25 contract.'
                ]::text[])
            )
        ELSE
            jsonb_build_object(
                'index_name', $1::text,
                'access_method', access_method,
                'doc_type', doc_type,
                'supports_plain_match', false,
                'supports_prepared_match', false,
                'supports_ordering', false,
                'supports_filtered_ranked', false,
                'canonical_api', NULL,
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Unrecognized ii42 index key type.'
                ]::text[])
            )
    END
    FROM idx
$$;

CREATE FUNCTION ii42_fast_path_plan(
    index_name regclass,
    explain_plan jsonb
)
RETURNS jsonb
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH RECURSIVE target AS (
        SELECT relname
        FROM pg_class
        WHERE oid = $1
    ),
    root(plan_node) AS (
        SELECT CASE
            WHEN jsonb_typeof($2) = 'array' THEN ($2->0)->'Plan'
            WHEN $2 ? 'Plan' THEN $2->'Plan'
            ELSE $2
        END
    ),
    nodes(plan_node) AS (
        SELECT plan_node
        FROM root
        WHERE plan_node IS NOT NULL
        UNION ALL
        SELECT child
        FROM nodes n
        CROSS JOIN LATERAL jsonb_array_elements(
            COALESCE(n.plan_node->'Plans', '[]'::jsonb)
        ) child
    ),
    annotated AS (
        SELECT
            plan_node->>'Node Type' AS node_type,
            plan_node->>'Index Name' AS index_name,
            plan_node->>'Index Cond' AS index_cond,
            plan_node->>'Recheck Cond' AS recheck_cond,
            plan_node->>'Filter' AS filter_cond,
            plan_node->>'Order By' AS order_by_expr,
            plan_node->>'Sort Key' AS sort_key_expr
        FROM nodes
    )
    SELECT jsonb_build_object(
        'index_name', $1::text,
        'matched_index_nodes',
        COUNT(*) FILTER (
            WHERE annotated.index_name = target.relname
        ),
        'used_ii42_index',
        COALESCE(
            BOOL_OR(annotated.index_name = target.relname),
            false
        ),
        'used_index_scan',
        COALESCE(
            BOOL_OR(
                annotated.index_name = target.relname
                AND annotated.node_type = 'Index Scan'
            ),
            false
        ),
        'used_bitmap_index_scan',
        COALESCE(
            BOOL_OR(
                annotated.index_name = target.relname
                AND annotated.node_type = 'Bitmap Index Scan'
            ),
            false
        ),
        'used_ordered_index_scan',
        COALESCE(
            BOOL_OR(
                annotated.index_name = target.relname
                AND annotated.node_type = 'Index Scan'
                AND POSITION('<=>' IN
                    COALESCE(annotated.order_by_expr, '')
                ) > 0
            ),
            false
        ),
        'uses_plain_match',
        COALESCE(
            BOOL_OR(
                annotated.index_name = target.relname
                AND POSITION('@@@' IN
                    CONCAT_WS(
                        ' ',
                        COALESCE(annotated.index_cond, ''),
                        COALESCE(annotated.recheck_cond, ''),
                        COALESCE(annotated.filter_cond, '')
                    )
                ) = 0
                AND POSITION('@@' IN
                    CONCAT_WS(
                        ' ',
                        COALESCE(annotated.index_cond, ''),
                        COALESCE(annotated.recheck_cond, ''),
                        COALESCE(annotated.filter_cond, '')
                    )
                ) > 0
            ),
            false
        ),
        'uses_prepared_match',
        COALESCE(
            BOOL_OR(
                annotated.index_name = target.relname
                AND POSITION('@@@' IN
                    CONCAT_WS(
                        ' ',
                        COALESCE(annotated.index_cond, ''),
                        COALESCE(annotated.recheck_cond, ''),
                        COALESCE(annotated.filter_cond, '')
                    )
                ) > 0
            ),
            false
        ),
        'uses_ordering_operator',
        COALESCE(
            BOOL_OR(
                annotated.index_name = target.relname
                AND (
                    POSITION('<=>' IN
                        COALESCE(annotated.order_by_expr, '')
                    ) > 0
                    OR POSITION('<=>' IN
                        COALESCE(annotated.sort_key_expr, '')
                    ) > 0
                )
            ),
            false
        ),
        'matched_node_types',
        COALESCE(
            to_jsonb(
                ARRAY(
                    SELECT DISTINCT a.node_type
                    FROM annotated a, target
                    WHERE a.index_name = target.relname
                    ORDER BY 1
                )
            ),
            '[]'::jsonb
        )
    )
    FROM annotated, target
$$;

CREATE FUNCTION ii42_fast_path_explain(
    index_name regclass,
    sql_text text
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
AS $$
DECLARE
    explain_row text;
    extension_schema name;
    result jsonb;
BEGIN
    SELECT n.nspname
    INTO extension_schema
    FROM pg_extension e
    JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'ii42';

    IF extension_schema IS NULL THEN
        RAISE EXCEPTION 'ii42 extension schema not found';
    END IF;

    EXECUTE 'EXPLAIN (FORMAT JSON) ' || sql_text
        INTO explain_row;
    EXECUTE format(
        'SELECT %I.ii42_fast_path_plan($1, $2)',
        extension_schema
    )
    INTO result
    USING index_name, explain_row::jsonb;
    RETURN result;
END;
$$;

CREATE FUNCTION ii42_index_refresh(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_refresh_index'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_maintain(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_maintain_index'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_try_maintain(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_try_maintain_index'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_touch_maintenance()
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_touch_maintenance'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

CREATE FUNCTION ii42_index_maintain_due(max_indexes integer DEFAULT 1)
RETURNS TABLE(index_oid regclass, result text)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    candidate record;
    extension_schema name;
    attempt text;
    semantic_attempt jsonb;
    emitted integer := 0;
BEGIN
    IF max_indexes IS NULL OR max_indexes < 1 THEN
        RETURN;
    END IF;
    IF pg_catalog.pg_is_in_recovery() THEN
        RETURN;
    END IF;

    SELECT n.nspname
    INTO extension_schema
    FROM pg_extension e
    JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'ii42';

    IF extension_schema IS NULL THEN
        RAISE EXCEPTION 'ii42 extension schema not found';
    END IF;

    FOR candidate IN
        SELECT
            c.oid::regclass AS index_name,
            semantic_config.configured AS semantic_configured
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_am am ON am.oid = c.relam
        JOIN pg_catalog.pg_index i ON i.indexrelid = c.oid
        CROSS JOIN LATERAL ii42_index_details(c.oid) AS d
        CROSS JOIN LATERAL (
            SELECT
                EXISTS (
                    SELECT 1
                    FROM pg_catalog.unnest(
                        COALESCE(c.reloptions, ARRAY[]::text[])
                    ) AS opt
                    WHERE opt LIKE 'semantic_overlay_table=%'
                )
                AND EXISTS (
                    SELECT 1
                    FROM pg_catalog.unnest(
                        COALESCE(c.reloptions, ARRAY[]::text[])
                    ) AS opt
                    WHERE opt LIKE 'semantic_debt_table=%'
                ) AS configured
        ) semantic_config
        LEFT JOIN LATERAL (
            SELECT ii42_model_semantic_maintenance_plan(c.oid) AS plan
            WHERE semantic_config.configured
        ) semantic_plan ON true
        CROSS JOIN LATERAL ii42_generation_cache_state_json(
            c.oid
        ) AS cache_state(state_json)
        CROSS JOIN LATERAL (
            SELECT COALESCE((
                SELECT substring(opt FROM '^auto_preload=([0-9]+)$')::int4
                FROM pg_catalog.unnest(c.reloptions) AS opt
                WHERE opt LIKE 'auto_preload=%'
                LIMIT 1
            ), 0) AS priority
        ) preload
        WHERE c.relkind = 'i'
          AND am.amname = 'ii42'
          AND i.indisvalid
          AND i.indisready
          AND pg_catalog.pg_has_role(c.relowner, 'USAGE')
          AND coalesce(c.reloptions, ARRAY[]::text[])
              @> ARRAY['consistency=eventual']::text[]
          AND (
              COALESCE(d.stale, false)
              OR (
                  COALESCE(d.auto_rebuild_threshold, 0) > 0
                  AND (
                      COALESCE(d.pending_writes, 0)
                      + COALESCE(d.pending_deletes, 0)
                  ) >= COALESCE(d.auto_rebuild_threshold, 0)
              )
              OR (
                  COALESCE(d.auto_rebuild_delta_bytes, 0) > 0
                  AND COALESCE(d.delta_bytes, 0)
                      >= COALESCE(d.auto_rebuild_delta_bytes, 0)
              )
              OR COALESCE(
                  (
                      cache_state.state_json
                      #>>'{shared_holder_effective,lexical_delta_publish_due}'
                  )::boolean,
                  false
              )
              OR COALESCE(
                  (
                      cache_state.state_json
                      #>>'{shared_holder_effective,tombstone_delta_publish_due}'
                  )::boolean,
                  false
              )
              OR COALESCE(
                  (
                      cache_state.state_json
                      #>>'{shared_holder_effective,covered_delta_fold_due}'
                  )::boolean,
                  false
              )
              OR COALESCE(
                  (semantic_plan.plan->>'maintenance_due')::boolean,
                  false
              )
          )
        ORDER BY
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{semantic_delta_generation,shared_resident_publish_due}'
              )::boolean,
              false
          ) DESC,
          (
              COALESCE(
                  (
                      semantic_plan.plan
                      #>>'{semantic_delta_generation,native_semantic_delta_repair_due}'
                  )::boolean,
                  false
              )
              OR COALESCE(
                  (
                      semantic_plan.plan
                      #>>'{semantic_delta_generation,native_semantic_delta_clear_due}'
                  )::boolean,
                  false
              )
              OR COALESCE(
                  (
                      semantic_plan.plan
                      #>>'{maintenance_priority,native_semantic_debt_log_repair}'
                  )::boolean,
                  false
              )
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{maintenance_priority,native_semantic_direct_apply}'
              )::boolean,
              false
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{maintenance_priority,native_semantic_tail_fold}'
              )::boolean,
              false
          ) DESC,
          COALESCE(
              (
                  cache_state.state_json
                  #>>'{shared_holder_effective,lexical_delta_publish_due}'
              )::boolean,
              false
          ) DESC,
          COALESCE(
              (
                  cache_state.state_json
                  #>>'{shared_holder_effective,tombstone_delta_publish_due}'
              )::boolean,
              false
          ) DESC,
          COALESCE(
              (
                  cache_state.state_json
                  #>>'{shared_holder_effective,covered_delta_fold_due}'
              )::boolean,
              false
          ) DESC,
          COALESCE(
              (semantic_plan.plan->>'urgent_due')::boolean,
              false
          ) DESC,
          d.stale DESC,
          COALESCE(
              (
                  cache_state.state_json
                  #>>'{shared_holder_effective,base_resident}'
              )::boolean,
              false
          ) DESC,
          (preload.priority > 0) DESC,
          COALESCE(
              (semantic_plan.plan->>'maintenance_due')::boolean,
              false
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{semantic_delta_generation,needs_publish}'
              )
                  ::boolean,
              false
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{semantic_delta_generation,safe_to_delete_materialized_delta}'
              )::boolean,
              false
          ) DESC,
          GREATEST(
              COALESCE(d.pending_writes, 0) + COALESCE(d.pending_deletes, 0),
              COALESCE(d.delta_records, 0),
              COALESCE(
                  (
                      semantic_plan.plan
                      #>>'{native_semantic_tail_fold,native_doc_map_records}'
                  )::int8,
                  0
              ),
              COALESCE(
                  (
                      semantic_plan.plan
                      #>>'{native_semantic_tail_fold,native_tombstone_records}'
                  )::int8,
                  0
              )
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{semantic_debt,pending_total_tuples}'
              )::int8,
              0
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{semantic_overlay,semantic_delta_bytes}'
              )
                  ::int8,
              0
          ) DESC,
          COALESCE(
              (
                  semantic_plan.plan
                  #>>'{native_semantic_tail_fold,native_generation_bytes}'
              )::int8,
              0
          ) DESC,
          COALESCE(d.delta_bytes, 0) DESC,
          preload.priority DESC,
          pg_catalog.pg_relation_size(c.oid) DESC,
          c.oid
    LOOP
        EXECUTE format(
            'SELECT %I.ii42_index_try_maintain($1)',
            extension_schema
        )
        INTO attempt
        USING candidate.index_name;
        IF attempt NOT LIKE '%reason=no_pending%'
           AND attempt NOT LIKE '%reason=lock_busy%'
           AND attempt NOT LIKE '%reason=not_due%'
           AND attempt NOT LIKE '%reason=recovery%'
           AND attempt NOT LIKE '%reason=concurrent_change%'
           AND attempt NOT LIKE '%reason=meta_changed%'
           AND attempt NOT LIKE '%reason=native_semantic_meta_changed%'
           AND attempt NOT LIKE '%reason=memory_budget%' THEN
            index_oid := candidate.index_name;
            result := attempt;
            RETURN NEXT;
            emitted := emitted + 1;
            IF emitted >= max_indexes THEN
                RETURN;
            END IF;
        END IF;

        IF NOT candidate.semantic_configured THEN
            CONTINUE;
        END IF;

        EXECUTE format(
            'SELECT %I.ii42_model_semantic_debt_maintain($1, NULL::int4)',
            extension_schema
        )
        INTO semantic_attempt
        USING candidate.index_name;
        IF COALESCE((semantic_attempt->>'maintained')::boolean, false)
           OR COALESCE((semantic_attempt->>'failed_rows')::int4, 0) > 0 THEN
            index_oid := candidate.index_name;
            result := semantic_attempt::text;
            RETURN NEXT;
            emitted := emitted + 1;
            IF emitted >= max_indexes THEN
                RETURN;
            END IF;
        END IF;
    END LOOP;
END;
$$;

CREATE FUNCTION ii42_op_score_ids(doc_ids int4[], query_ids int4[])
RETURNS float8
AS 'MODULE_PATHNAME', 'ii42_score_ids_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_score_tokens(doc_tokens text[], query_tokens text[])
RETURNS float8
AS 'MODULE_PATHNAME', 'ii42_score_tokens_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_score_tokens(
    doc_tokens text[],
    query_tokens varchar[]
)
RETURNS float8
AS 'MODULE_PATHNAME', 'ii42_score_tokens_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_score_tokens(
    doc_tokens varchar[],
    query_tokens text[]
)
RETURNS float8
AS 'MODULE_PATHNAME', 'ii42_score_tokens_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_score_tokens(
    doc_tokens varchar[],
    query_tokens varchar[]
)
RETURNS float8
AS 'MODULE_PATHNAME', 'ii42_score_tokens_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_match_query_tokens(doc_tokens text[], query_text text)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_match_query_tokens_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_match_query_tokens(
    doc_tokens varchar[],
    query_text text
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_match_query_tokens_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_score_scalar_text(
    doc_text text,
    query_tokens text[]
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT CASE
        WHEN COALESCE(array_ndims($2), 0) <> 1 THEN 0::float8
        ELSE -ii42_op_score_tokens(
            ii42_tokenize_text($1, true, NULL, false, false),
            $2
        )
    END
$$;

CREATE FUNCTION ii42_op_score_scalar_text(
    doc_text text,
    query_tokens varchar[]
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT CASE
        WHEN COALESCE(array_ndims($2), 0) <> 1 THEN 0::float8
        ELSE -ii42_op_score_tokens(
            ii42_tokenize_text($1, true, NULL, false, false),
            $2
        )
    END
$$;

CREATE FUNCTION ii42_op_score_scalar_text(
    doc_text varchar,
    query_tokens text[]
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT CASE
        WHEN COALESCE(array_ndims($2), 0) <> 1 THEN 0::float8
        ELSE -ii42_op_score_tokens(
            ii42_tokenize_text($1::text, true, NULL, false, false),
            $2
        )
    END
$$;

CREATE FUNCTION ii42_op_score_scalar_text(
    doc_text varchar,
    query_tokens varchar[]
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT CASE
        WHEN COALESCE(array_ndims($2), 0) <> 1 THEN 0::float8
        ELSE -ii42_op_score_tokens(
            ii42_tokenize_text($1::text, true, NULL, false, false),
            $2
        )
    END
$$;

CREATE FUNCTION ii42_op_match_query_scalar(
    doc_text text,
    query_text text
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_op_match_query_tokens(
        ii42_tokenize_text($1, true, NULL, false, false),
        $2
    )
$$;

CREATE FUNCTION ii42_op_match_query_scalar(
    doc_text varchar,
    query_text text
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_op_match_query_tokens(
        ii42_tokenize_text($1::text, true, NULL, false, false),
        $2
    )
$$;

CREATE OPERATOR <=> (
    LEFTARG = int4[],
    RIGHTARG = int4[],
    PROCEDURE = ii42_op_score_ids
);

CREATE OPERATOR <=> (
    LEFTARG = text[],
    RIGHTARG = text[],
    PROCEDURE = ii42_op_score_tokens
);

CREATE OPERATOR <=> (
    LEFTARG = text[],
    RIGHTARG = varchar[],
    PROCEDURE = ii42_op_score_tokens
);

CREATE OPERATOR <=> (
    LEFTARG = varchar[],
    RIGHTARG = text[],
    PROCEDURE = ii42_op_score_tokens
);

CREATE OPERATOR <=> (
    LEFTARG = varchar[],
    RIGHTARG = varchar[],
    PROCEDURE = ii42_op_score_tokens
);

CREATE OPERATOR <=> (
    LEFTARG = text,
    RIGHTARG = text[],
    PROCEDURE = ii42_op_score_scalar_text
);

CREATE OPERATOR <=> (
    LEFTARG = text,
    RIGHTARG = varchar[],
    PROCEDURE = ii42_op_score_scalar_text
);

CREATE OPERATOR <=> (
    LEFTARG = varchar,
    RIGHTARG = text[],
    PROCEDURE = ii42_op_score_scalar_text
);

CREATE OPERATOR <=> (
    LEFTARG = varchar,
    RIGHTARG = varchar[],
    PROCEDURE = ii42_op_score_scalar_text
);

CREATE OPERATOR @@ (
    LEFTARG = text[],
    RIGHTARG = text,
    PROCEDURE = ii42_op_match_query_tokens
);

CREATE OPERATOR @@ (
    LEFTARG = varchar[],
    RIGHTARG = text,
    PROCEDURE = ii42_op_match_query_tokens
);

CREATE OPERATOR @@ (
    LEFTARG = text,
    RIGHTARG = text,
    PROCEDURE = ii42_op_match_query_scalar
);

CREATE OPERATOR @@ (
    LEFTARG = varchar,
    RIGHTARG = text,
    PROCEDURE = ii42_op_match_query_scalar
);

CREATE OPERATOR CLASS ii42_text_array_ops
DEFAULT FOR TYPE text[] USING ii42 AS
    OPERATOR 1 @@ (text[], text),
    OPERATOR 1 <=> (text[], text[]) FOR ORDER BY pg_catalog.float_ops,
    STORAGE text[];

CREATE OPERATOR CLASS ii42_varchar_array_ops
DEFAULT FOR TYPE varchar[] USING ii42 AS
    OPERATOR 1 @@ (varchar[], text),
    OPERATOR 1 <=> (varchar[], text[]) FOR ORDER BY pg_catalog.float_ops,
    STORAGE varchar[];

CREATE OPERATOR CLASS ii42_text_ops
DEFAULT FOR TYPE text USING ii42 AS
    OPERATOR 1 @@ (text, text),
    OPERATOR 1 <=> (text, text[]) FOR ORDER BY pg_catalog.float_ops,
    STORAGE text;

CREATE OPERATOR CLASS ii42_varchar_ops
DEFAULT FOR TYPE varchar USING ii42 AS
    OPERATOR 1 @@ (varchar, text),
    OPERATOR 1 <=> (varchar, text[]) FOR ORDER BY pg_catalog.float_ops,
    STORAGE varchar;

CREATE OPERATOR CLASS ii42_int4_array_ops
DEFAULT FOR TYPE int4[] USING ii42 AS
    OPERATOR 1 <=> (int4[], int4[]) FOR ORDER BY pg_catalog.float_ops,
    STORAGE int4[];

CREATE FUNCTION ii42_query_ids(
    index_name regclass,
    query_ids int4[],
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
AS 'MODULE_PATHNAME', 'ii42_search_ids'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_query_tokens(
    index_name regclass,
    query_tokens text[],
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
AS 'MODULE_PATHNAME', 'ii42_search_tokens'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_field_aware_query_tokens(
    index_name regclass,
    query_tokens text[],
    field_names text[],
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
)
RETURNS SETOF ii42_result_hit
AS 'MODULE_PATHNAME', 'ii42_field_aware_query_tokens'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_field_aware_query(
    index_name regclass,
    query_text text,
    field_names text[],
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_field_aware_query_tokens(
        $1,
        ii42_order_tokens($1, $2),
        $3,
        $4,
        $5
    )
$$;

CREATE FUNCTION ii42_query(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
AS 'MODULE_PATHNAME', 'ii42_search_query_cfg'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_search(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_query($1, $2, $3, $4, $5, $6, $7, $8)
$$;

COMMENT ON FUNCTION ii42_search(
    regclass,
    text,
    int4,
    real[],
    boolean,
    text[],
    boolean,
    boolean
) IS
'Search an ii42 index with a string query.';



CREATE FUNCTION ii42_prepared_query(
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS ii42_result_prepared_query
AS 'MODULE_PATHNAME', 'ii42_prepare_query_resolved'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_ranked_query(
    prepared_query ii42_result_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS ii42_result_ranked_query
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ROW(
        $1,
        ii42_order_tokens($1),
        $2,
        $3
    )::ii42_result_ranked_query
$$;

CREATE FUNCTION ii42_ranked_query(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS ii42_result_ranked_query
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_ranked_query(
        ii42_prepared_query($1, $2, $5, $6, $7, $8),
        $3,
        $4
    )
$$;

CREATE FUNCTION ii42_fusion_weighted_query(
    prepared_query ii42_result_prepared_query,
    weight real DEFAULT 1.0
)
RETURNS ii42_result_fusion_weighted_query
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ROW($1, COALESCE($2, 1.0))::ii42_result_fusion_weighted_query
$$;

CREATE FUNCTION ii42_fusion_weighted_query(
    index_name regclass,
    query_text text,
    weight real DEFAULT 1.0,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS ii42_result_fusion_weighted_query
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_fusion_weighted_query(
        ii42_prepared_query($1, $2, $4, $5, $6, $7),
        $3
    )
$$;

CREATE FUNCTION ii42_fusion_weighted_queries(
    index_names regclass[],
    query_text text,
    weights real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS ii42_result_fusion_weighted_query[]
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT COALESCE(
        array_agg(
            ii42_fusion_weighted_query(
                index_names[i],
                query_text,
                COALESCE(weights[i], 1.0),
                lowercase,
                stopwords,
                stem_english,
                fold_diacritics
            )
            ORDER BY i
        ),
        ARRAY[]::ii42_result_fusion_weighted_query[]
    )
    FROM generate_subscripts(COALESCE(index_names, ARRAY[]::regclass[]), 1) AS i
$$;

CREATE FUNCTION ii42_fusion_field_query(
    field_name text,
    weighted_query ii42_result_fusion_weighted_query
)
RETURNS ii42_result_fusion_field_query
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ROW($1, $2)::ii42_result_fusion_field_query
$$;

CREATE FUNCTION ii42_fusion_field_query(
    field_name text,
    prepared_query ii42_result_prepared_query,
    weight real DEFAULT 1.0
)
RETURNS ii42_result_fusion_field_query
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_fusion_field_query(
        $1,
        ii42_fusion_weighted_query($2, $3)
    )
$$;

CREATE FUNCTION ii42_fusion_field_query(
    field_name text,
    index_name regclass,
    query_text text,
    weight real DEFAULT 1.0,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS ii42_result_fusion_field_query
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_fusion_field_query(
        $1,
        ii42_fusion_weighted_query(
            $2,
            $3,
            $4,
            $5,
            $6,
            $7,
            $8
        )
    )
$$;

CREATE FUNCTION ii42_fusion_field_queries(
    field_names text[],
    index_names regclass[],
    query_text text,
    weights real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS ii42_result_fusion_field_query[]
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT COALESCE(
        array_agg(
            ii42_fusion_field_query(
                COALESCE(field_names[i], format('field_%s', i)),
                index_names[i],
                query_text,
                COALESCE(weights[i], 1.0),
                lowercase,
                stopwords,
                stem_english,
                fold_diacritics
            )
            ORDER BY i
        ),
        ARRAY[]::ii42_result_fusion_field_query[]
    )
    FROM generate_subscripts(COALESCE(index_names, ARRAY[]::regclass[]), 1) AS i
$$;

CREATE FUNCTION ii42_query_prepared(
    prepared_query ii42_result_prepared_query,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_query(
        ($1).index_name,
        ($1).query_text,
        $2,
        $3,
        ($1).lowercase,
        ($1).stopwords,
        ($1).stem_english,
        ($1).fold_diacritics
    )
$$;



CREATE FUNCTION ii42_filter_query(
    ranked_query ii42_result_ranked_query
)
RETURNS ii42_result_prepared_query
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ($1).prepared_query
$$;

CREATE FUNCTION ii42_order_tokens(
    prepared_query ii42_result_prepared_query
)
RETURNS text[]
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_tokenize_text(
        ($1).query_text,
        ($1).lowercase,
        ($1).stopwords,
        ($1).stem_english,
        ($1).fold_diacritics
    )
$$;

CREATE FUNCTION ii42_order_tokens(
    ranked_query ii42_result_ranked_query
)
RETURNS text[]
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ($1).order_tokens
$$;

CREATE FUNCTION ii42_order_tokens(
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS text[]
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_order_tokens(
        ii42_prepared_query($1, $2, $3, $4, $5, $6)
    )
$$;
CREATE FUNCTION ii42_fusion(
    left_hits ii42_result_hit[],
    left_weight real,
    right_hits ii42_result_hit[],
    right_weight real,
    k int4 DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH left_hits AS (
        SELECT
            (h).ctid AS ctid,
            (h).doc_id AS doc_id,
            (h).score::float8 * COALESCE($2, 1.0)::float8 AS score
        FROM unnest(COALESCE($1, ARRAY[]::ii42_result_hit[])) AS h
    ),
    right_hits AS (
        SELECT
            (h).ctid AS ctid,
            (h).doc_id AS doc_id,
            (h).score::float8 * COALESCE($4, 1.0)::float8 AS score
        FROM unnest(COALESCE($3, ARRAY[]::ii42_result_hit[])) AS h
    ),
    fused AS (
        SELECT
            ctid,
            MIN(doc_id) AS doc_id,
            SUM(score) AS score
        FROM (
            SELECT * FROM left_hits
            UNION ALL
            SELECT * FROM right_hits
        ) s
        GROUP BY ctid
    )
    SELECT ctid, doc_id, score::real
    FROM fused
    ORDER BY score DESC, ctid::text
    LIMIT COALESCE(
        $5,
        GREATEST(
            COALESCE(cardinality($1), 0),
            COALESCE(cardinality($3), 0)
        )
    )
$$;

CREATE FUNCTION ii42_fusion(
    hits ii42_result_hit[],
    k int4 DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT (h).ctid, (h).doc_id, (h).score
    FROM unnest(COALESCE($1, ARRAY[]::ii42_result_hit[])) AS h
    ORDER BY (h).score DESC, (h).ctid::text
    LIMIT COALESCE($2, COALESCE(cardinality($1), 0))
$$;

CREATE FUNCTION ii42_fusion_query(
    field_names text[],
    index_names regclass[],
    query_text text,
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_fusion_query_fields(
        ii42_fusion_field_queries(
            $1,
            $2,
            $3,
            $4,
            $8,
            $9,
            $10,
            $11
        ),
        $5,
        $6,
        $7
    )
$$;

CREATE FUNCTION ii42_fusion_query(
    index_names regclass[],
    query_text text,
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_fusion_query_weighted(
        ii42_fusion_weighted_queries(
            $1,
            $2,
            $3,
            $7,
            $8,
            $9,
            $10
        ),
        $4,
        $5,
        $6
    )
$$;

CREATE FUNCTION ii42_fusion_query_fields(
    field_queries ii42_result_fusion_field_query[],
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_fusion_query_weighted(
        COALESCE(
            ARRAY(
                SELECT (q).weighted_query
                FROM unnest(
                    COALESCE($1, ARRAY[]::ii42_result_fusion_field_query[])
                ) AS q
            ),
            ARRAY[]::ii42_result_fusion_weighted_query[]
        ),
        $2,
        $3,
        $4
    )
$$;

CREATE FUNCTION ii42_fusion_query_weighted(
    weighted_queries ii42_result_fusion_weighted_query[],
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH queries AS (
        SELECT
            (q).prepared_query AS prepared_query,
            COALESCE((q).weight, 1.0)::float8 AS weight
        FROM unnest(COALESCE($1, ARRAY[]::ii42_result_fusion_weighted_query[])) AS q
    ),
    hits AS (
        SELECT
            h.ctid,
            h.doc_id,
            h.score::float8 * q.weight AS score
        FROM queries q
        CROSS JOIN LATERAL ii42_query_prepared(
            q.prepared_query,
            COALESCE($3, $2),
            $4
        ) AS h
    ),
    fused AS (
        SELECT
            ctid,
            MIN(doc_id) AS doc_id,
            SUM(score) AS score
        FROM hits
        GROUP BY ctid
    )
    SELECT ctid, doc_id, score::real
    FROM fused
    ORDER BY score DESC, ctid::text
    LIMIT $2
$$;

CREATE FUNCTION ii42_fusion_query_weighted(
    weighted_queries ii42_result_fusion_weighted_query[],
    query_text text,
    k int4 DEFAULT 10,
    candidate_k int4 DEFAULT NULL,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_fusion_query_weighted(
        ARRAY(
            SELECT ii42_fusion_weighted_query(
                ((q).prepared_query).index_name,
                $2,
                (q).weight,
                ((q).prepared_query).lowercase,
                ((q).prepared_query).stopwords,
                ((q).prepared_query).stem_english,
                ((q).prepared_query).fold_diacritics
            )
            FROM unnest(
                COALESCE($1, ARRAY[]::ii42_result_fusion_weighted_query[])
            ) AS q
        ),
        $3,
        $4,
        $5
    )
$$;

CREATE FUNCTION ii42_hybrid_candidate(
    source_name text,
    ctid tid,
    raw_value real,
    source_rank int4,
    weight real DEFAULT 1.0,
    normalizer text DEFAULT 'identity',
    direction text DEFAULT 'higher_is_better'
)
RETURNS ii42_result_hybrid_candidate
LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    normalized_normalizer text := lower(COALESCE($6, 'identity'));
    normalized_direction text := lower(COALESCE($7, 'higher_is_better'));
BEGIN
    IF normalized_normalizer NOT IN (
        'identity',
        'negative_distance',
        'inverse_distance',
        'minmax',
        'zscore',
        'rank'
    ) THEN
        RAISE EXCEPTION 'unsupported ii42 hybrid normalizer: %',
            $6
            USING HINT = 'Use identity, negative_distance, inverse_distance, minmax, zscore, or rank.';
    END IF;
    IF normalized_direction NOT IN ('higher_is_better', 'lower_is_better') THEN
        RAISE EXCEPTION 'unsupported ii42 hybrid direction: %',
            $7
            USING HINT = 'Use higher_is_better or lower_is_better.';
    END IF;
    RETURN ROW(
        COALESCE(NULLIF($1, ''), 'source'),
        $2,
        $3,
        $4,
        COALESCE($5, 1.0),
        normalized_normalizer,
        normalized_direction
    )::ii42_result_hybrid_candidate;
END;
$$;

CREATE FUNCTION ii42_hybrid_bm25_candidate(
    source_name text,
    ctid tid,
    score real,
    source_rank int4,
    weight real DEFAULT 1.0,
    normalizer text DEFAULT 'identity'
)
RETURNS ii42_result_hybrid_candidate
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_hybrid_candidate(
        $1,
        $2,
        $3,
        $4,
        $5,
        COALESCE($6, 'identity'),
        'higher_is_better'
    )
$$;

CREATE FUNCTION ii42_hybrid_vector_candidate(
    source_name text,
    ctid tid,
    distance real,
    source_rank int4,
    weight real DEFAULT 1.0,
    normalizer text DEFAULT 'negative_distance'
)
RETURNS ii42_result_hybrid_candidate
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_hybrid_candidate(
        $1,
        $2,
        $3,
        $4,
        $5,
        COALESCE($6, 'negative_distance'),
        'lower_is_better'
    )
$$;

CREATE FUNCTION ii42_hybrid_bm25_candidates(
    source_name text,
    index_name regclass,
    query_text text,
    weight real DEFAULT 1.0,
    candidate_k int4 DEFAULT 100,
    normalizer text DEFAULT 'identity',
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hybrid_candidate
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_hybrid_bm25_candidate(
        $1,
        h.ctid,
        h.score,
        row_number() OVER (ORDER BY h.score DESC, h.ctid::text)::int4,
        $4,
        $6
    )
    FROM ii42_query_prepared(
        ii42_prepared_query($2, $3, $7, $8, $9, $10),
        GREATEST(COALESCE($5, 100), 0),
        NULL
    ) AS h
    ORDER BY h.score DESC, h.ctid::text
$$;

CREATE FUNCTION ii42_hybrid_fuse_candidates(
    candidates ii42_result_hybrid_candidate[],
    k int4 DEFAULT 10,
    fusion text DEFAULT 'rrf',
    rrf_k real DEFAULT 60.0,
    epsilon real DEFAULT 0.000001
)
RETURNS SETOF ii42_result_hybrid_hit
AS 'MODULE_PATHNAME', 'ii42_hybrid_fuse_candidates'
LANGUAGE C STABLE PARALLEL SAFE;

CREATE FUNCTION ii42_sae_block_max_query(
    payload bytea,
    query_filter text DEFAULT NULL,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    query_id text,
    rank int4,
    ctid tid,
    doc_ord int4,
    document_id text,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_block_max_query'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_block_max_query(bytea, text, tid[]) IS
'Experimental read-only SAE block-max payload traversal for native-index research.';

CREATE FUNCTION ii42_sae_block_max_query_generation(
    generation bytea,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_block_max_query_generation'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_block_max_query_generation(
    bytea,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Experimental compact read-only SAE generation traversal with runtime query dimensions.';

CREATE FUNCTION ii42_sae_candidate_rerank_generation(
    generation bytea,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    active_dims int4 DEFAULT 12,
    postings_per_dim int4 DEFAULT 32,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_candidate_rerank_generation'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_candidate_rerank_generation(
    bytea,
    int4[],
    real[],
    int4,
    int4,
    int4,
    tid[]
) IS
'Experimental read-only SAE v4 impact-head candidate generation with exact doc-vector rerank.';

CREATE FUNCTION ii42_evidence_atom_query(
    generation bytea,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_query'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_query(
    bytea,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Experimental read-only EATMH001 evidence-atom payload query with impact-head candidate generation and exact doc-row rerank.';

CREATE FUNCTION ii42_evidence_atom_validate(generation bytea)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_validate'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_validate(bytea) IS
'Validate that an EATMH001/EATMH002 evidence-atom payload can be parsed.';

CREATE FUNCTION ii42_evidence_atom_profile(generation bytea)
RETURNS TABLE(
    payload_format text,
    compact boolean,
    doc_count int4,
    atom_count int4,
    doc_vector_pairs int4,
    impact_head_pairs int4,
    impact_head_size int4,
    doc_ids_available boolean,
    missing_doc_id_rows int4,
    duplicate_doc_id_rows int4,
    present_doc_id_rows int4
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_profile'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_profile(bytea) IS
'Return a C-parser profile for an EATMH001/EATMH002 evidence-atom payload. Tail-fold planning uses this to validate fold input identity before SQL merge remains involved.';

CREATE FUNCTION ii42_evidence_atom_dump_docs(generation bytea)
RETURNS TABLE(
    doc_ord int4,
    atom_ids int4[],
    atom_weights real[]
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_dump_docs'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_dump_docs(bytea) IS
'Dump EATMH001/EATMH002 document vectors as SQL arrays. This is a read-only bridge used by native semantic append/merge and fold planning.';

CREATE FUNCTION ii42_evidence_atom_dump_docs_with_ids(generation bytea)
RETURNS TABLE(
    doc_ord int4,
    doc_id text,
    atom_ids int4[],
    atom_weights real[]
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_dump_docs_with_ids'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_dump_docs_with_ids(bytea) IS
'Dump EATMH001 document ids and vectors as SQL arrays. EATMH002 compact payloads return NULL doc ids because compact tails carry ids in native metadata.';

CREATE FUNCTION ii42_unified_payload_query(
    payload bytea,
    query_filter text DEFAULT NULL,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    query_id text,
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_sae_terms int4,
    bm25_terms int4,
    sae_candidate_docs int4,
    bm25_candidate_docs int4,
    candidate_overlap_docs int4,
    candidate_docs int4,
    scored_docs int4,
    sae_postings int8,
    bm25_postings int8,
    bm25_docs_touched int8,
    rerank_doc_terms int8,
    rerank_score_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_unified_payload_query'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_unified_payload_query(bytea, text, tid[]) IS
'Experimental read-only unified BM25+SAE payload query with shared candidate generation and doc-vector rerank.';

CREATE FUNCTION ii42_sae_generation_create_table(
    schema_name text,
    table_name text
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_sae_generation_create_table'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION ii42_sae_generation_create_table(text, text) IS
'Create the experimental read-only SAE resident generation table contract.';

CREATE FUNCTION ii42_sae_generation_upsert(
    generation_table regclass,
    generation_id text,
    generation bytea,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_sae_generation_upsert'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION ii42_sae_generation_upsert(
    regclass,
    text,
    bytea,
    jsonb
) IS
'Insert or replace an experimental SAE resident generation payload.';

CREATE FUNCTION ii42_sae_generation_publish_shared(
    generation_table regclass,
    generation_id text,
    payload_kind text DEFAULT 'evidence_atom'
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_sae_generation_publish_shared'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_sae_generation_publish_shared(
    regclass,
    text,
    text
) IS
'Publish a SAE/evidence generation table row into the shared resident holder when shared memory is available. EATMH001 keeps document ids available for folded active bases; EATMH002 remains the compact hot-delta shape.';

CREATE FUNCTION ii42_sae_shared_resident_available()
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_sae_shared_resident_available'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_sae_shared_resident_available() IS
'Return whether the shared resident holder is available in this PostgreSQL process.';

CREATE FUNCTION ii42_sae_generation_shared_resident(
    generation_table regclass,
    generation_id text,
    payload_kind text DEFAULT 'evidence_atom'
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_sae_generation_shared_resident'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_sae_generation_shared_resident(
    regclass,
    text,
    text
) IS
'Return whether a generation table row is currently attachable from the shared resident holder.';

CREATE FUNCTION ii42_sae_generation_delete(
    generation_table regclass,
    generation_id text
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_sae_generation_delete'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION ii42_sae_generation_delete(regclass, text) IS
'Delete an experimental SAE resident generation payload by id.';

CREATE FUNCTION ii42_sae_generation_list(
    generation_table regclass
)
RETURNS TABLE(
    generation_id text,
    generation_bytes int8,
    metadata jsonb,
    created_at timestamptz
)
AS 'MODULE_PATHNAME', 'ii42_sae_generation_list'
LANGUAGE C STABLE;

COMMENT ON FUNCTION ii42_sae_generation_list(regclass) IS
'List experimental SAE resident generations and metadata.';

CREATE FUNCTION ii42_sae_generation_cache_clear()
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_sae_generation_cache_clear'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION ii42_sae_generation_cache_clear() IS
'Clear the backend-local parsed SAE/evidence generation cache.';

CREATE FUNCTION ii42_sae_generation_cache_state()
RETURNS TABLE(
    relation_oid oid,
    generation_id text,
    payload_kind text,
    revision text,
    memory_bytes int8,
    hits int8,
    doc_count int4,
    loads int8,
    revision_checks int8,
    stale_reloads int8,
    shared_resident boolean,
    serialized_bytes int8,
    query_resident_bytes int8,
    metadata_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_generation_cache_state'
LANGUAGE C STABLE;

COMMENT ON FUNCTION ii42_sae_generation_cache_state() IS
'Inspect the parsed SAE/evidence generation cache. shared_resident means serialized generation bytes were attached from or published to the shared arena. Compact EATMH002 by-id queries can bypass this parsed cache with a direct resident byte view.';

CREATE FUNCTION ii42_onnxruntime_probe()
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_probe'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_onnxruntime_probe() IS
'Probe whether this backend can dynamically load the ONNX Runtime C API.';

CREATE FUNCTION ii42_onnxruntime_build_info()
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_build_info'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_onnxruntime_build_info() IS
'Report whether ii42 was compiled with ONNX Runtime C API build support.';

CREATE FUNCTION ii42_onnxruntime_query_atoms(
    model_path text,
    query_text text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_query_atoms'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_onnxruntime_query_atoms(text, text) IS
'Run an A172 ONNX text-to-atoms fixture and return atom ids and weights.';

CREATE FUNCTION ii42_onnxruntime_cache_clear()
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_cache_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_onnxruntime_cache_clear() IS
'Clear the current backend ONNX Runtime session cache when runtime support is enabled.';

CREATE FUNCTION ii42_onnxruntime_cache_state()
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_cache_state'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_onnxruntime_cache_state() IS
'Inspect current backend ONNX Runtime session cache diagnostics.';

CREATE FUNCTION ii42_runtime_service_status()
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_status'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_status() IS
'Inspect the shared ii42 SAE runtime worker that owns model sessions.';

CREATE FUNCTION ii42_runtime_service_query_atoms(
    model_path text,
    query_text text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_query_atoms'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_query_atoms(text, text) IS
'Encode text through the shared ii42 SAE runtime service instead of loading model sessions in the caller backend.';

CREATE FUNCTION ii42_runtime_loader_status()
RETURNS jsonb
LANGUAGE SQL VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    WITH probe AS (
        SELECT ii42_onnxruntime_probe() AS result
    ),
    build AS (
        SELECT ii42_onnxruntime_build_info() AS result
    )
    SELECT jsonb_build_object(
        'onnxruntime_probe', probe.result,
        'onnxruntime_available', probe.result LIKE 'available:%',
        'onnxruntime_build', build.result,
        'onnxruntime_build_enabled', build.result LIKE 'enabled:%',
        'onnxruntime_api_version',
            CASE
                WHEN build.result LIKE 'enabled:%'
                    THEN substring(build.result FROM 'api=([0-9]+)')
                ELSE NULL
            END,
        'onnxruntime_library',
            CASE
                WHEN probe.result LIKE 'available:%:version=%'
                    THEN substring(probe.result FROM '^available:(.*):version=')
                ELSE NULL
            END,
        'onnxruntime_version',
            CASE
                WHEN probe.result LIKE 'available:%:version=%'
                    THEN substring(probe.result FROM ':version=(.*)$')
                ELSE NULL
            END,
        'onnxruntime_error',
            CASE
                WHEN probe.result LIKE 'missing:%'
                    THEN substring(probe.result FROM '^missing:(.*)$')
                ELSE NULL
            END,
        'runtime_execution_linked', build.result LIKE 'enabled:%',
        'runtime_execution_error',
            CASE
                WHEN build.result LIKE 'enabled:%' THEN NULL
                ELSE 'ONNX Runtime query execution is not linked in this ii42 build'
            END,
        'onnxruntime_cache', ii42_onnxruntime_cache_state(),
        'runtime_service', ii42_runtime_service_status()
    )
    FROM probe, build
$$;

COMMENT ON FUNCTION ii42_runtime_loader_status() IS
'Inspect optional runtime loader availability for model-backed query execution.';

CREATE FUNCTION ii42_runtime_contract()
RETURNS jsonb
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT jsonb_build_object(
        'api_version', 'A172b',
        'runtime_execution_linked', false,
        'supported_runtimes', jsonb_build_array(
            jsonb_build_object(
                'runtime', 'mock',
                'runtime_abi', 'ii42_mock_text_atoms_v1',
                'model_format', 'json_fixture',
                'execution_linked', true,
                'purpose', 'deterministic parity fixtures'
            ),
            jsonb_build_object(
                'runtime', 'onnxruntime',
                'runtime_abi', 'ii42_onnx_text_atoms_v1',
                'model_format', 'onnx',
                'execution_linked', false,
                'required_artifacts', jsonb_build_array(
                    'encoder',
                    'tokenizer',
                    'scoring_profile'
                ),
                'query_output', jsonb_build_object(
                    'atoms', 'int4[]',
                    'weights', 'real[]',
                    'requirements', jsonb_build_array(
                        'non-empty',
                        'same length',
                        'finite non-negative weights'
                    )
                ),
                'decode_contract', jsonb_build_object(
                    'tokenizer_artifact', 'checkout-local JSON',
                    'runtime_output', 'manifest-declared atom tensors',
                    'output_decoder', 'atom_ids/atom_weights arrays',
                    'batch_control', 'runtime_parameters.max_batch_size'
                )
            )
        ),
        'supported_scoring_profiles', jsonb_build_array('bm25sae_v1')
    )
$$;

COMMENT ON FUNCTION ii42_runtime_contract() IS
'Describe supported II-42 model runtime ABI contracts for deployable checkouts.';

CREATE FUNCTION ii42_scoring_profile_contract(
    scoring_profile text DEFAULT 'bm25sae_v1'
)
RETURNS jsonb
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
AS $$
    SELECT CASE
        WHEN scoring_profile = 'bm25sae_v1' THEN jsonb_build_object(
            'profile', scoring_profile,
            'is_supported', true,
            'artifact_schema', jsonb_build_object(
                'required_fields', jsonb_build_array(
                    'profile',
                    'version',
                    'score_inputs',
                    'dense_runtime_dependency',
                    'normalization',
                    'weights',
                    'admission_policy',
                    'fanout_policy'
                ),
                'score_inputs', jsonb_build_array('bm25', 'sae')
            ),
            'score_inputs', jsonb_build_array('bm25', 'sae'),
            'bm25', jsonb_build_object(
                'source', 'ii42 BM25 score',
                'normalization', 'profile-defined',
                'role', 'lexical evidence and exact-term coverage'
            ),
            'sae', jsonb_build_object(
                'source', 'evidence atom sparse score',
                'normalization', 'profile-defined',
                'role', 'semantic expansion without query-time dense search'
            ),
            'tie_break', jsonb_build_array('score desc', 'doc id asc'),
            'weights', jsonb_build_object(
                'bm25', 'artifact-defined',
                'sae', 'artifact-defined',
                'query_scale', 'optional artifact-defined calibration'
            ),
            'admission_policy', jsonb_build_object(
                'bm25_candidates', 'artifact-defined',
                'sae_candidates', 'artifact-defined',
                'candidate_union', true
            ),
            'fanout_policy', jsonb_build_object(
                'max_atom_df', 'artifact-defined',
                'high_df_action', 'artifact-defined'
            ),
            'dense_runtime_dependency', false,
            'diagnostics', jsonb_build_array(
                'candidate_docs',
                'candidate_postings',
                'rerank_doc_terms',
                'rerank_score_terms',
                'source contribution'
            )
        )
        ELSE jsonb_build_object(
            'profile', scoring_profile,
            'is_supported', false,
            'error', 'unsupported ii42 scoring profile'
        )
    END
$$;

COMMENT ON FUNCTION ii42_scoring_profile_contract(text) IS
'Describe the product scoring contract for a model-backed II-42 index.';

CREATE FUNCTION ii42_sae_block_max_query_generation_by_id(
    generation_table regclass,
    generation_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_block_max_query_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_block_max_query_generation_by_id(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Query an experimental SAE generation payload by id. When the generation is resident in the shared holder, the backend parses resident bytes before falling back to the durable generation table row.';

CREATE FUNCTION ii42_sae_candidate_rerank_generation_by_id(
    generation_table regclass,
    generation_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    active_dims int4 DEFAULT 12,
    postings_per_dim int4 DEFAULT 32,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_candidate_rerank_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_candidate_rerank_generation_by_id(
    regclass,
    text,
    int4[],
    real[],
    int4,
    int4,
    int4,
    tid[]
) IS
'Query an experimental SAE v4 candidate-rerank resident payload by id.';

CREATE FUNCTION ii42_evidence_atom_query_by_id(
    generation_table regclass,
    generation_id text,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_query_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_query_by_id(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
$ii42_comment$
Query an EATMH evidence-atom generation by id. Compact EATMH002 generations
use the shared-resident direct traversal path when available and fall back to
the parsed backend cache only when necessary.
$ii42_comment$;

CREATE FUNCTION ii42_evidence_atom_query_by_id_with_ids(
    generation_table regclass,
    generation_id text,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    doc_id text,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_query_by_id_with_ids'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_query_by_id_with_ids(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
$ii42_comment$
Query an EATMH evidence-atom generation by id and return document ids when the
payload carries them. This path is used by mutable native-tail folds where
doc_ord can change after active-generation compaction. Shared-resident EATMH001
payloads return ids directly from the resident byte view; compact EATMH002
payloads return NULL ids because their native doc map lives outside the payload.
$ii42_comment$;

CREATE FUNCTION ii42_evidence_atom_build_generation(
    impact_head_size int4,
    doc_ids text[],
    atom_names text[],
    atom_sources int2[],
    doc_starts int4[],
    doc_atom_ids int4[],
    doc_impacts real[],
    head_starts int4[],
    head_doc_ords int4[],
    head_impacts real[]
)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_build_generation'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_build_generation(
    int4,
    text[],
    text[],
    int2[],
    int4[],
    int4[],
    real[],
    int4[],
    int4[],
    real[]
) IS
'Build an EATMH001 evidence-atom generation payload from flat document-vector and impact-head arrays.';

CREATE FUNCTION ii42_evidence_atom_build_compact_generation(
    impact_head_size int4,
    doc_count int4,
    atom_count int4,
    doc_starts int4[],
    doc_atom_ids int4[],
    doc_impacts real[],
    head_starts int4[],
    head_doc_ords int4[],
    head_impacts real[]
)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_build_compact_generation'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_build_compact_generation(
    int4,
    int4,
    int4,
    int4[],
    int4[],
    real[],
    int4[],
    int4[],
    real[]
) IS
'Build an EATMH002 compact evidence-atom generation payload without doc or atom metadata. This is the preferred hot query payload shape for shared-resident BM25+SAE generations.';

CREATE FUNCTION ii42_evidence_atom_build_compact_generation_from_docs(
    impact_head_size int4,
    doc_keys text[],
    heap_tids text[],
    base_doc_ords int4[],
    source_row_ordinals int4[],
    source_operations text[],
    doc_starts int4[],
    doc_atom_ids int4[],
    doc_impacts real[]
)
RETURNS TABLE(
    generation bytea,
    payload_rows int4,
    native_doc_map jsonb,
    native_doc_map_records int4,
    duplicate_doc_keys int4
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_build_compact_generation_from_docs'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_evidence_atom_build_compact_generation_from_docs(
    int4,
    text[],
    text[],
    int4[],
    int4[],
    text[],
    int4[],
    int4[],
    real[]
) IS
$ii42_comment$
Build an EATMH002 compact evidence-atom generation and native doc map in C from
encoded native-ingestion rows. This is the direct A210 empty-tail payload
builder bridge: SQL still invokes the encoder, but C owns doc-key deduplication,
stable ordering, impact-head construction, and compact payload serialization.
$ii42_comment$;

CREATE FUNCTION ii42_evidence_atom_merge_compact_generation(
    impact_head_size int4,
    source_native_payload bytea,
    existing_doc_ords int4[],
    existing_doc_keys text[],
    existing_heap_tids text[],
    existing_base_doc_ords int4[],
    tombstone_doc_keys text[],
    tombstone_heap_tids text[],
    tombstone_base_doc_ords int4[],
    tombstone_source_kinds text[],
    tombstone_row_ordinals int4[],
    tombstone_operations text[],
    mutation_doc_keys text[],
    mutation_heap_tids text[],
    mutation_base_doc_ords int4[],
    mutation_row_ordinals int4[],
    mutation_operations text[],
    encoded_doc_keys text[],
    encoded_heap_tids text[],
    encoded_base_doc_ords int4[],
    encoded_row_ordinals int4[],
    encoded_source_kinds text[],
    encoded_doc_starts int4[],
    encoded_atom_ids int4[],
    encoded_impacts real[]
)
RETURNS TABLE(
    generation bytea,
    existing_rows int4,
    payload_rows int4,
    merged_doc_map jsonb,
    merged_doc_map_records int4,
    merged_tombstones jsonb,
    merged_tombstone_records int4
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_merge_compact_generation'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_evidence_atom_merge_compact_generation(
    int4,
    bytea,
    int4[],
    text[],
    text[],
    int4[],
    text[],
    text[],
    int4[],
    text[],
    int4[],
    text[],
    text[],
    text[],
    int4[],
    int4[],
    text[],
    text[],
    text[],
    int4[],
    int4[],
    text[],
    int4[],
    int4[],
    real[]
) IS
$ii42_comment$
Merge an existing native EATMH002 semantic tail with append/delete/replace
records in C. SQL still invokes the encoder and projects JSONB state into typed
arrays, but C owns tombstone precedence, native-tail visibility suppression,
new-row precedence, doc-key deduplication, impact-head construction, compact
payload serialization, and native doc/tombstone map emission.
$ii42_comment$;

CREATE FUNCTION ii42_evidence_atom_fold_generation(
    impact_head_size int4,
    base_generation bytea,
    native_generation bytea,
    native_doc_ords int4[],
    native_doc_keys text[],
    native_base_doc_ords int4[],
    tombstone_doc_keys text[],
    tombstone_base_doc_ords int4[]
)
RETURNS TABLE(
    generation bytea,
    base_rows int4,
    base_rows_kept int4,
    base_doc_id_missing_rows int4,
    base_duplicate_doc_ids int4,
    native_rows int4,
    tombstone_rows int4,
    payload_rows int4
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_fold_generation'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_evidence_atom_fold_generation(
    int4,
    bytea,
    bytea,
    int4[],
    text[],
    int4[],
    text[],
    int4[]
) IS
'Build a folded EATMH001 generation in C from base EATMH001 docs, compact native-tail EATMH002 docs, native doc-map arrays, and tombstone arrays. This is the C merge/build bridge for A210 native tail fold.';

CREATE FUNCTION ii42_evidence_atom_build_generation_from_table(
    source_table regclass,
    doc_id_column name,
    atom_ids_column name,
    atom_impacts_column name,
    impact_head_size int4 DEFAULT 128,
    atom_sources_column name DEFAULT NULL
)
RETURNS bytea
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    table_status jsonb;
    rows_sql text;
    doc_sql text;
    postings_sql text;
    source_sql text;
    head_sql text;
    doc_ids text[];
    atom_names text[];
    atom_sources int2[];
    doc_starts int4[];
    doc_atom_ids int4[];
    doc_impacts real[];
    head_starts int4[];
    head_doc_ords int4[];
    head_impacts real[];
    max_atom_id int4;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION 'impact_head_size must be positive';
    END IF;

    table_status := ii42_evidence_atom_table_status(
        source_table,
        doc_id_column,
        atom_ids_column,
        atom_impacts_column,
        atom_sources_column
    );
    IF (
        table_status->>'is_valid'
    )::boolean IS DISTINCT FROM true THEN
        RAISE EXCEPTION 'invalid ii42 document atom table: %',
            table_status;
    END IF;

    IF atom_sources_column IS NULL THEN
        rows_sql := format(
            'SELECT %1$I::text AS doc_id, '
            || '%2$I::int4[] AS atom_ids, '
            || '%3$I::real[] AS atom_impacts, '
            || 'NULL::int2[] AS atom_sources '
            || 'FROM %4$s',
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            source_table
        );
    ELSE
        rows_sql := format(
            'SELECT %1$I::text AS doc_id, '
            || '%2$I::int4[] AS atom_ids, '
            || '%3$I::real[] AS atom_impacts, '
            || '%4$I::int2[] AS atom_sources '
            || 'FROM %5$s',
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            atom_sources_column,
            source_table
        );
    END IF;

    doc_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, '
        || '        doc_id, cardinality(atom_ids)::int4 AS atom_count '
        || ' FROM rows'
        || '), doc_bounds AS ('
        || ' SELECT doc_ord, doc_id, '
        || '        sum(atom_count) OVER (ORDER BY doc_ord)::int4 AS end_pos '
        || ' FROM ordered_rows'
        || ') '
        || 'SELECT array_agg(doc_id ORDER BY doc_ord), '
        || '       ARRAY[0]::int4[] || array_agg(end_pos ORDER BY doc_ord) '
        || 'FROM doc_bounds';
    EXECUTE doc_sql INTO doc_ids, doc_starts;

    postings_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, * '
        || ' FROM rows'
        || '), postings AS ('
        || ' SELECT r.doc_ord::int4, p.ord::int4, '
        || '        p.atom_id::int4, i.impact::real, '
        || '        COALESCE(s.atom_source, 0)::int2 AS atom_source '
        || ' FROM ordered_rows r '
        || ' JOIN LATERAL unnest(r.atom_ids) WITH ORDINALITY '
        || '      AS p(atom_id, ord) ON true '
        || ' JOIN LATERAL unnest(r.atom_impacts) WITH ORDINALITY '
        || '      AS i(impact, ord) ON i.ord = p.ord '
        || ' LEFT JOIN LATERAL unnest(r.atom_sources) WITH ORDINALITY '
        || '      AS s(atom_source, ord) ON s.ord = p.ord'
        || ') '
        || 'SELECT array_agg(atom_id ORDER BY doc_ord, ord), '
        || '       array_agg(impact ORDER BY doc_ord, ord), '
        || '       max(atom_id)::int4 '
        || 'FROM postings';
    EXECUTE postings_sql INTO doc_atom_ids, doc_impacts, max_atom_id;

    source_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, * '
        || ' FROM rows'
        || '), postings AS ('
        || ' SELECT p.atom_id::int4, '
        || '        COALESCE(s.atom_source, 0)::int2 AS atom_source '
        || ' FROM ordered_rows r '
        || ' JOIN LATERAL unnest(r.atom_ids) WITH ORDINALITY '
        || '      AS p(atom_id, ord) ON true '
        || ' LEFT JOIN LATERAL unnest(r.atom_sources) WITH ORDINALITY '
        || '      AS s(atom_source, ord) ON s.ord = p.ord'
        || '), per_atom AS ('
        || ' SELECT atom_id, min(atom_source)::int2 AS atom_source '
        || ' FROM postings GROUP BY atom_id'
        || ') '
        || 'SELECT array_agg(format(''atom:%s'', g.atom_id) '
        || '                 ORDER BY g.atom_id), '
        || '       array_agg(COALESCE(p.atom_source, 0)::int2 '
        || '                 ORDER BY g.atom_id) '
        || 'FROM generate_series(0, $1) AS g(atom_id) '
        || 'LEFT JOIN per_atom p USING (atom_id)';
    EXECUTE source_sql USING max_atom_id INTO atom_names, atom_sources;

    head_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, * '
        || ' FROM rows'
        || '), postings AS ('
        || ' SELECT r.doc_ord::int4, p.atom_id::int4, i.impact::real '
        || ' FROM ordered_rows r '
        || ' JOIN LATERAL unnest(r.atom_ids) WITH ORDINALITY '
        || '      AS p(atom_id, ord) ON true '
        || ' JOIN LATERAL unnest(r.atom_impacts) WITH ORDINALITY '
        || '      AS i(impact, ord) ON i.ord = p.ord'
        || '), ranked AS ('
        || ' SELECT atom_id, doc_ord, impact, '
        || '        row_number() OVER ('
        || '            PARTITION BY atom_id '
        || '            ORDER BY impact DESC, doc_ord'
        || '        ) AS rank '
        || ' FROM postings'
        || '), heads AS ('
        || ' SELECT atom_id, doc_ord, impact '
        || ' FROM ranked WHERE rank <= $2'
        || '), counts AS ('
        || ' SELECT g.atom_id, COALESCE(count(h.doc_ord), 0)::int4 AS count '
        || ' FROM generate_series(0, $1) AS g(atom_id) '
        || ' LEFT JOIN heads h USING (atom_id) '
        || ' GROUP BY g.atom_id'
        || '), starts AS ('
        || ' SELECT atom_id, sum(count) OVER (ORDER BY atom_id)::int4 AS end_pos '
        || ' FROM counts'
        || ') '
        || 'SELECT ARRAY[0]::int4[] || array_agg(end_pos ORDER BY atom_id), '
        || '       COALESCE((SELECT array_agg('
        || '           doc_ord ORDER BY atom_id, impact DESC, doc_ord'
        || '       ) FROM heads), ARRAY[]::int4[]), '
        || '       COALESCE((SELECT array_agg('
        || '           impact ORDER BY atom_id, impact DESC, doc_ord'
        || '       ) FROM heads), ARRAY[]::real[]) '
        || 'FROM starts';
    EXECUTE head_sql
    USING max_atom_id, impact_head_size
    INTO head_starts, head_doc_ords, head_impacts;

    RETURN ii42_evidence_atom_build_generation(
        impact_head_size,
        doc_ids,
        atom_names,
        atom_sources,
        doc_starts,
        doc_atom_ids,
        doc_impacts,
        head_starts,
        head_doc_ords,
        head_impacts
    );
END;
$$;

COMMENT ON FUNCTION ii42_evidence_atom_build_generation_from_table(
    regclass,
    name,
    name,
    name,
    int4,
    name
) IS
'Build an EATMH001 evidence-atom generation payload from a table of document atom arrays.';

CREATE FUNCTION ii42_evidence_atom_build_compact_generation_from_table(
    source_table regclass,
    doc_id_column name,
    atom_ids_column name,
    atom_impacts_column name,
    impact_head_size int4 DEFAULT 128,
    atom_sources_column name DEFAULT NULL
)
RETURNS bytea
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    table_status jsonb;
    rows_sql text;
    doc_sql text;
    postings_sql text;
    head_sql text;
    doc_count int4;
    atom_count int4;
    doc_starts int4[];
    doc_atom_ids int4[];
    doc_impacts real[];
    head_starts int4[];
    head_doc_ords int4[];
    head_impacts real[];
    max_atom_id int4;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION 'impact_head_size must be positive';
    END IF;

    table_status := ii42_evidence_atom_table_status(
        source_table,
        doc_id_column,
        atom_ids_column,
        atom_impacts_column,
        atom_sources_column
    );
    IF (
        table_status->>'is_valid'
    )::boolean IS DISTINCT FROM true THEN
        RAISE EXCEPTION 'invalid ii42 document atom table: %',
            table_status;
    END IF;

    IF atom_sources_column IS NULL THEN
        rows_sql := format(
            'SELECT %1$I::text AS doc_id, '
            || '%2$I::int4[] AS atom_ids, '
            || '%3$I::real[] AS atom_impacts, '
            || 'NULL::int2[] AS atom_sources '
            || 'FROM %4$s',
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            source_table
        );
    ELSE
        rows_sql := format(
            'SELECT %1$I::text AS doc_id, '
            || '%2$I::int4[] AS atom_ids, '
            || '%3$I::real[] AS atom_impacts, '
            || '%4$I::int2[] AS atom_sources '
            || 'FROM %5$s',
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            atom_sources_column,
            source_table
        );
    END IF;

    doc_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, '
        || '        cardinality(atom_ids)::int4 AS atom_count '
        || ' FROM rows'
        || '), doc_bounds AS ('
        || ' SELECT doc_ord, '
        || '        sum(atom_count) OVER (ORDER BY doc_ord)::int4 AS end_pos '
        || ' FROM ordered_rows'
        || ') '
        || 'SELECT count(*)::int4, '
        || '       ARRAY[0]::int4[] || array_agg(end_pos ORDER BY doc_ord) '
        || 'FROM doc_bounds';
    EXECUTE doc_sql INTO doc_count, doc_starts;

    postings_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, * '
        || ' FROM rows'
        || '), postings AS ('
        || ' SELECT r.doc_ord::int4, p.ord::int4, '
        || '        p.atom_id::int4, i.impact::real '
        || ' FROM ordered_rows r '
        || ' JOIN LATERAL unnest(r.atom_ids) WITH ORDINALITY '
        || '      AS p(atom_id, ord) ON true '
        || ' JOIN LATERAL unnest(r.atom_impacts) WITH ORDINALITY '
        || '      AS i(impact, ord) ON i.ord = p.ord'
        || ') '
        || 'SELECT array_agg(atom_id ORDER BY doc_ord, ord), '
        || '       array_agg(impact ORDER BY doc_ord, ord), '
        || '       max(atom_id)::int4 '
        || 'FROM postings';
    EXECUTE postings_sql INTO doc_atom_ids, doc_impacts, max_atom_id;
    atom_count := max_atom_id + 1;

    head_sql := 'WITH rows AS ('
        || rows_sql
        || '), ordered_rows AS ('
        || ' SELECT row_number() OVER (ORDER BY doc_id) - 1 AS doc_ord, * '
        || ' FROM rows'
        || '), postings AS ('
        || ' SELECT r.doc_ord::int4, p.atom_id::int4, i.impact::real '
        || ' FROM ordered_rows r '
        || ' JOIN LATERAL unnest(r.atom_ids) WITH ORDINALITY '
        || '      AS p(atom_id, ord) ON true '
        || ' JOIN LATERAL unnest(r.atom_impacts) WITH ORDINALITY '
        || '      AS i(impact, ord) ON i.ord = p.ord'
        || '), ranked AS ('
        || ' SELECT atom_id, doc_ord, impact, '
        || '        row_number() OVER ('
        || '            PARTITION BY atom_id '
        || '            ORDER BY impact DESC, doc_ord'
        || '        ) AS rank '
        || ' FROM postings'
        || '), heads AS ('
        || ' SELECT atom_id, doc_ord, impact '
        || ' FROM ranked WHERE rank <= $2'
        || '), counts AS ('
        || ' SELECT g.atom_id, COALESCE(count(h.doc_ord), 0)::int4 AS count '
        || ' FROM generate_series(0, $1) AS g(atom_id) '
        || ' LEFT JOIN heads h USING (atom_id) '
        || ' GROUP BY g.atom_id'
        || '), starts AS ('
        || ' SELECT atom_id, sum(count) OVER (ORDER BY atom_id)::int4 AS end_pos '
        || ' FROM counts'
        || ') '
        || 'SELECT ARRAY[0]::int4[] || array_agg(end_pos ORDER BY atom_id), '
        || '       COALESCE((SELECT array_agg('
        || '           doc_ord ORDER BY atom_id, impact DESC, doc_ord'
        || '       ) FROM heads), ARRAY[]::int4[]), '
        || '       COALESCE((SELECT array_agg('
        || '           impact ORDER BY atom_id, impact DESC, doc_ord'
        || '       ) FROM heads), ARRAY[]::real[]) '
        || 'FROM starts';
    EXECUTE head_sql
    USING max_atom_id, impact_head_size
    INTO head_starts, head_doc_ords, head_impacts;

    RETURN ii42_evidence_atom_build_compact_generation(
        impact_head_size,
        doc_count,
        atom_count,
        doc_starts,
        doc_atom_ids,
        doc_impacts,
        head_starts,
        head_doc_ords,
        head_impacts
    );
END;
$$;

COMMENT ON FUNCTION ii42_evidence_atom_build_compact_generation_from_table(
    regclass,
    name,
    name,
    name,
    int4,
    name
) IS
'Build an EATMH002 compact evidence-atom payload from a table of document atom arrays. Compact generations omit doc and atom metadata so pooled backends and future shared holders only parse query-hot arrays.';

CREATE FUNCTION ii42_evidence_atom_table_status(
    source_table regclass,
    doc_id_column name,
    atom_ids_column name,
    atom_impacts_column name,
    atom_sources_column name DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    status_sql text;
    status jsonb;
BEGIN
    IF atom_sources_column IS NULL THEN
        status_sql := format(
            'WITH rows AS ('
            || ' SELECT %1$I::text AS doc_id, '
            || '        %2$I::int4[] AS atom_ids, '
            || '        %3$I::real[] AS atom_impacts, '
            || '        NULL::int2[] AS atom_sources '
            || ' FROM %4$s'
            || '), checked AS ('
            || ' SELECT *, cardinality(atom_ids) AS atom_count, '
            || '        cardinality(atom_impacts) AS impact_count, '
            || '        0 AS source_count '
            || ' FROM rows'
            || '), postings AS ('
            || ' SELECT c.doc_id, p.ord, p.atom_id, i.impact, '
            || '        NULL::int2 AS atom_source '
            || ' FROM checked c '
            || ' LEFT JOIN LATERAL unnest(c.atom_ids) WITH ORDINALITY '
            || '      AS p(atom_id, ord) ON true '
            || ' LEFT JOIN LATERAL unnest(c.atom_impacts) WITH ORDINALITY '
            || '      AS i(impact, ord) ON i.ord = p.ord'
            || '), source_conflicts AS ('
            || ' SELECT 0::int8 AS count'
            || '), duplicate_docs AS ('
            || ' SELECT count(*)::int8 AS count FROM ('
            || '     SELECT doc_id FROM checked WHERE doc_id IS NOT NULL '
            || '     GROUP BY doc_id HAVING count(*) > 1'
            || ' ) d'
            || '), duplicate_atoms AS ('
            || ' SELECT count(*)::int8 AS count FROM ('
            || '     SELECT doc_id, atom_id FROM postings '
            || '     WHERE doc_id IS NOT NULL AND atom_id IS NOT NULL '
            || '     GROUP BY doc_id, atom_id HAVING count(*) > 1'
            || ' ) d'
            || '), summary AS ('
            || ' SELECT count(*)::int8 AS document_count, '
            || '        COALESCE(sum(atom_count), 0)::int8 AS posting_count, '
            || '        count(*) FILTER (WHERE doc_id IS NULL)::int8 '
            || '            AS null_doc_id_rows, '
            || '        count(*) FILTER ('
            || '            WHERE atom_ids IS NULL OR atom_impacts IS NULL'
            || '        )::int8 AS null_array_rows, '
            || '        count(*) FILTER ('
            || '            WHERE atom_count IS DISTINCT FROM impact_count'
            || '        )::int8 AS length_mismatch_rows, '
            || '        0::int8 AS source_length_mismatch_rows '
            || ' FROM checked'
            || '), posting_summary AS ('
            || ' SELECT max(atom_id)::int4 AS max_atom_id, '
            || '        count(*) FILTER (WHERE atom_id IS NULL)::int8 '
            || '            AS null_atom_postings, '
            || '        count(*) FILTER (WHERE atom_id < 0)::int8 '
            || '            AS negative_atom_postings, '
            || '        count(*) FILTER ('
            || '            WHERE impact IS NULL OR impact < 0 '
            || '               OR impact::text IN (''NaN'', ''Infinity'', '
            || '                   ''-Infinity'')'
            || '        )::int8 AS bad_impact_postings, '
            || '        0::int8 AS source_out_of_range_postings '
            || ' FROM postings'
            || ') '
            || 'SELECT jsonb_build_object('
            || '    ''source_table'', %5$L, '
            || '    ''document_count'', summary.document_count, '
            || '    ''posting_count'', summary.posting_count, '
            || '    ''max_atom_id'', posting_summary.max_atom_id, '
            || '    ''has_atom_sources'', false, '
            || '    ''null_doc_id_rows'', summary.null_doc_id_rows, '
            || '    ''duplicate_doc_id_rows'', duplicate_docs.count, '
            || '    ''null_array_rows'', summary.null_array_rows, '
            || '    ''length_mismatch_rows'', '
            || '        summary.length_mismatch_rows, '
            || '    ''source_length_mismatch_rows'', '
            || '        summary.source_length_mismatch_rows, '
            || '    ''duplicate_atom_document_rows'', duplicate_atoms.count, '
            || '    ''null_atom_postings'', '
            || '        posting_summary.null_atom_postings, '
            || '    ''negative_atom_postings'', '
            || '        posting_summary.negative_atom_postings, '
            || '    ''bad_impact_postings'', '
            || '        posting_summary.bad_impact_postings, '
            || '    ''source_out_of_range_postings'', '
            || '        posting_summary.source_out_of_range_postings, '
            || '    ''conflicting_source_atom_count'', '
            || '        source_conflicts.count, '
            || '    ''is_valid'', '
            || '        summary.document_count > 0 '
            || '        AND summary.posting_count > 0 '
            || '        AND summary.null_doc_id_rows = 0 '
            || '        AND duplicate_docs.count = 0 '
            || '        AND summary.null_array_rows = 0 '
            || '        AND summary.length_mismatch_rows = 0 '
            || '        AND duplicate_atoms.count = 0 '
            || '        AND posting_summary.null_atom_postings = 0 '
            || '        AND posting_summary.negative_atom_postings = 0 '
            || '        AND posting_summary.bad_impact_postings = 0'
            || ') '
            || 'FROM summary, posting_summary, duplicate_docs, '
            || '     duplicate_atoms, source_conflicts',
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            source_table,
            source_table::text
        );
    ELSE
        status_sql := format(
            'WITH rows AS ('
            || ' SELECT %1$I::text AS doc_id, '
            || '        %2$I::int4[] AS atom_ids, '
            || '        %3$I::real[] AS atom_impacts, '
            || '        %4$I::int2[] AS atom_sources '
            || ' FROM %5$s'
            || '), checked AS ('
            || ' SELECT *, cardinality(atom_ids) AS atom_count, '
            || '        cardinality(atom_impacts) AS impact_count, '
            || '        cardinality(atom_sources) AS source_count '
            || ' FROM rows'
            || '), postings AS ('
            || ' SELECT c.doc_id, p.ord, p.atom_id, i.impact, '
            || '        s.atom_source '
            || ' FROM checked c '
            || ' LEFT JOIN LATERAL unnest(c.atom_ids) WITH ORDINALITY '
            || '      AS p(atom_id, ord) ON true '
            || ' LEFT JOIN LATERAL unnest(c.atom_impacts) WITH ORDINALITY '
            || '      AS i(impact, ord) ON i.ord = p.ord '
            || ' LEFT JOIN LATERAL unnest(c.atom_sources) WITH ORDINALITY '
            || '      AS s(atom_source, ord) ON s.ord = p.ord'
            || '), source_conflicts AS ('
            || ' SELECT count(*)::int8 AS count FROM ('
            || '     SELECT atom_id FROM postings '
            || '     WHERE atom_id IS NOT NULL AND atom_source IS NOT NULL '
            || '     GROUP BY atom_id HAVING count(DISTINCT atom_source) > 1'
            || ' ) d'
            || '), duplicate_docs AS ('
            || ' SELECT count(*)::int8 AS count FROM ('
            || '     SELECT doc_id FROM checked WHERE doc_id IS NOT NULL '
            || '     GROUP BY doc_id HAVING count(*) > 1'
            || ' ) d'
            || '), duplicate_atoms AS ('
            || ' SELECT count(*)::int8 AS count FROM ('
            || '     SELECT doc_id, atom_id FROM postings '
            || '     WHERE doc_id IS NOT NULL AND atom_id IS NOT NULL '
            || '     GROUP BY doc_id, atom_id HAVING count(*) > 1'
            || ' ) d'
            || '), summary AS ('
            || ' SELECT count(*)::int8 AS document_count, '
            || '        COALESCE(sum(atom_count), 0)::int8 AS posting_count, '
            || '        count(*) FILTER (WHERE doc_id IS NULL)::int8 '
            || '            AS null_doc_id_rows, '
            || '        count(*) FILTER ('
            || '            WHERE atom_ids IS NULL OR atom_impacts IS NULL '
            || '               OR atom_sources IS NULL'
            || '        )::int8 AS null_array_rows, '
            || '        count(*) FILTER ('
            || '            WHERE atom_count IS DISTINCT FROM impact_count'
            || '        )::int8 AS length_mismatch_rows, '
            || '        count(*) FILTER ('
            || '            WHERE atom_count IS DISTINCT FROM source_count'
            || '        )::int8 AS source_length_mismatch_rows '
            || ' FROM checked'
            || '), posting_summary AS ('
            || ' SELECT max(atom_id)::int4 AS max_atom_id, '
            || '        count(*) FILTER (WHERE atom_id IS NULL)::int8 '
            || '            AS null_atom_postings, '
            || '        count(*) FILTER (WHERE atom_id < 0)::int8 '
            || '            AS negative_atom_postings, '
            || '        count(*) FILTER ('
            || '            WHERE impact IS NULL OR impact < 0 '
            || '               OR impact::text IN (''NaN'', ''Infinity'', '
            || '                   ''-Infinity'')'
            || '        )::int8 AS bad_impact_postings, '
            || '        count(*) FILTER ('
            || '            WHERE atom_source IS NULL OR atom_source < 0 '
            || '               OR atom_source > 255'
            || '        )::int8 AS source_out_of_range_postings '
            || ' FROM postings'
            || ') '
            || 'SELECT jsonb_build_object('
            || '    ''source_table'', %6$L, '
            || '    ''document_count'', summary.document_count, '
            || '    ''posting_count'', summary.posting_count, '
            || '    ''max_atom_id'', posting_summary.max_atom_id, '
            || '    ''has_atom_sources'', true, '
            || '    ''null_doc_id_rows'', summary.null_doc_id_rows, '
            || '    ''duplicate_doc_id_rows'', duplicate_docs.count, '
            || '    ''null_array_rows'', summary.null_array_rows, '
            || '    ''length_mismatch_rows'', '
            || '        summary.length_mismatch_rows, '
            || '    ''source_length_mismatch_rows'', '
            || '        summary.source_length_mismatch_rows, '
            || '    ''duplicate_atom_document_rows'', duplicate_atoms.count, '
            || '    ''null_atom_postings'', '
            || '        posting_summary.null_atom_postings, '
            || '    ''negative_atom_postings'', '
            || '        posting_summary.negative_atom_postings, '
            || '    ''bad_impact_postings'', '
            || '        posting_summary.bad_impact_postings, '
            || '    ''source_out_of_range_postings'', '
            || '        posting_summary.source_out_of_range_postings, '
            || '    ''conflicting_source_atom_count'', '
            || '        source_conflicts.count, '
            || '    ''is_valid'', '
            || '        summary.document_count > 0 '
            || '        AND summary.posting_count > 0 '
            || '        AND summary.null_doc_id_rows = 0 '
            || '        AND duplicate_docs.count = 0 '
            || '        AND summary.null_array_rows = 0 '
            || '        AND summary.length_mismatch_rows = 0 '
            || '        AND summary.source_length_mismatch_rows = 0 '
            || '        AND duplicate_atoms.count = 0 '
            || '        AND posting_summary.null_atom_postings = 0 '
            || '        AND posting_summary.negative_atom_postings = 0 '
            || '        AND posting_summary.bad_impact_postings = 0 '
            || '        AND posting_summary.source_out_of_range_postings = 0 '
            || '        AND source_conflicts.count = 0'
            || ') '
            || 'FROM summary, posting_summary, duplicate_docs, '
            || '     duplicate_atoms, source_conflicts',
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            atom_sources_column,
            source_table,
            source_table::text
        );
    END IF;

    EXECUTE status_sql INTO status;
    RETURN status;
END;
$$;

COMMENT ON FUNCTION ii42_evidence_atom_table_status(
    regclass,
    name,
    name,
    name,
    name
) IS
'Inspect a table of precomputed document atom arrays before building an EATMH001 generation payload.';

CREATE FUNCTION ii42_unified_payload_query_by_id(
    generation_table regclass,
    generation_id text,
    query_filter text DEFAULT NULL,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    query_id text,
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_sae_terms int4,
    bm25_terms int4,
    sae_candidate_docs int4,
    bm25_candidate_docs int4,
    candidate_overlap_docs int4,
    candidate_docs int4,
    scored_docs int4,
    sae_postings int8,
    bm25_postings int8,
    bm25_docs_touched int8,
    rerank_doc_terms int8,
    rerank_score_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_unified_payload_query_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_unified_payload_query_by_id(
    regclass,
    text,
    text,
    tid[]
) IS
'Query an experimental unified BM25+SAE resident payload by id. When the
generation is published into the shared resident holder, the function reads the
payload bytes from the holder before falling back to the generation table.';

CREATE FUNCTION ii42_sae_readonly_index_query(
    generation_table regclass,
    index_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    opened_blocks int4,
    opened_docs int4,
    scored_docs int4,
    block_entry_visits int8,
    block_entry_binary_steps int8,
    posting_slice_hits int8,
    decoded_postings int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_block_max_query_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_readonly_index_query(
    regclass,
    text,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Read-only native-index facade over an experimental SAE resident generation.';

CREATE FUNCTION ii42_sae_readonly_index_candidate_query(
    generation_table regclass,
    index_id text,
    query_dims int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    active_dims int4 DEFAULT 12,
    postings_per_dim int4 DEFAULT 32,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
AS 'MODULE_PATHNAME', 'ii42_sae_candidate_rerank_generation_by_id'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_sae_readonly_index_candidate_query(
    regclass,
    text,
    int4[],
    real[],
    int4,
    int4,
    int4,
    tid[]
) IS
'Read-only native-index facade over an experimental SAE v4 candidate-rerank generation.';

CREATE FUNCTION ii42_op_match_prepared_query(
    doc_tokens text[],
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_match_prepared_query_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_op_match_prepared_query(
    doc_tokens varchar[],
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_match_prepared_query_op'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION ii42_match_prepared_query(
    doc_tokens text[],
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_op_match_prepared_query(
        $1,
        $2
    )
$$;

CREATE FUNCTION ii42_match_prepared_query(
    doc_tokens varchar[],
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_op_match_prepared_query(
        $1,
        $2
    )
$$;

CREATE FUNCTION ii42_match_prepared_query(
    doc_text text,
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        ii42_tokenize_text(
            $1,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ),
        $2
    )
$$;

CREATE FUNCTION ii42_match_prepared_query(
    doc_text varchar,
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        ii42_tokenize_text(
            $1::text,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ),
        $2
    )
$$;

CREATE FUNCTION ii42_match_query(
    doc_tokens text[],
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS boolean
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_match_query(
    doc_tokens varchar[],
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS boolean
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_match_query(
    doc_text text,
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS boolean
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_match_query(
    doc_text varchar,
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS boolean
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_op_match_prepared_query_scalar(
    doc_text text,
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        ii42_tokenize_text(
            $1,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ),
        $2
    )
$$;

CREATE FUNCTION ii42_op_match_prepared_query_scalar(
    doc_text varchar,
    prepared_query ii42_result_prepared_query
)
RETURNS boolean
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_match_prepared_query(
        ii42_tokenize_text(
            $1::text,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ),
        $2
    )
$$;

CREATE OPERATOR @@@ (
    LEFTARG = text[],
    RIGHTARG = ii42_result_prepared_query,
    PROCEDURE = ii42_op_match_prepared_query
);

CREATE OPERATOR @@@ (
    LEFTARG = varchar[],
    RIGHTARG = ii42_result_prepared_query,
    PROCEDURE = ii42_op_match_prepared_query
);

CREATE OPERATOR @@@ (
    LEFTARG = text,
    RIGHTARG = ii42_result_prepared_query,
    PROCEDURE = ii42_op_match_prepared_query_scalar
);

CREATE OPERATOR @@@ (
    LEFTARG = varchar,
    RIGHTARG = ii42_result_prepared_query,
    PROCEDURE = ii42_op_match_prepared_query_scalar
);

ALTER OPERATOR FAMILY ii42_text_array_ops USING ii42
    ADD OPERATOR 1 @@@ (text[], ii42_result_prepared_query);

ALTER OPERATOR FAMILY ii42_varchar_array_ops USING ii42
    ADD OPERATOR 1 @@@ (varchar[], ii42_result_prepared_query);

ALTER OPERATOR FAMILY ii42_text_ops USING ii42
    ADD OPERATOR 1 @@@ (text, ii42_result_prepared_query);

ALTER OPERATOR FAMILY ii42_varchar_ops USING ii42
    ADD OPERATOR 1 @@@ (varchar, ii42_result_prepared_query);

CREATE FUNCTION ii42_score_prepared_query(
    doc_tokens text[],
    prepared_query ii42_result_prepared_query
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH query_tokens AS (
        SELECT ii42_tokenize_text(
            ($2).query_text,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ) AS tokens
    )
    SELECT CASE
        WHEN COALESCE(array_ndims($1), 0) <> 1 THEN 0::float8
        WHEN COALESCE(array_ndims(tokens), 0) <> 1 THEN 0::float8
        ELSE -ii42_op_score_tokens($1, tokens)
    END
    FROM query_tokens
$$;

CREATE FUNCTION ii42_score_prepared_query(
    doc_tokens varchar[],
    prepared_query ii42_result_prepared_query
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH query_tokens AS (
        SELECT ii42_tokenize_text(
            ($2).query_text,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ) AS tokens
    )
    SELECT CASE
        WHEN COALESCE(array_ndims($1), 0) <> 1 THEN 0::float8
        WHEN COALESCE(array_ndims(tokens), 0) <> 1 THEN 0::float8
        ELSE -ii42_op_score_tokens($1, tokens)
    END
    FROM query_tokens
$$;

CREATE FUNCTION ii42_score_prepared_query(
    doc_text text,
    prepared_query ii42_result_prepared_query
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_score_prepared_query(
        ii42_tokenize_text(
            $1,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ),
        $2
    )
$$;

CREATE FUNCTION ii42_score_prepared_query(
    doc_text varchar,
    prepared_query ii42_result_prepared_query
)
RETURNS float8
LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_score_prepared_query(
        ii42_tokenize_text(
            $1::text,
            ($2).lowercase,
            ($2).stopwords,
            ($2).stem_english,
            ($2).fold_diacritics
        ),
        $2
    )
$$;

CREATE FUNCTION ii42_score_query(
    doc_tokens text[],
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS float8
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_score_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_score_query(
    doc_tokens varchar[],
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS float8
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_score_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_score_query(
    doc_text text,
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS float8
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_score_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_score_query(
    doc_text varchar,
    index_name regclass,
    query_text text,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS float8
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_score_prepared_query(
        $1,
        ii42_prepared_query($2, $3, $4, $5, $6, $7)
    )
$$;

CREATE FUNCTION ii42_normalize_tokens(
    tokens text[],
    lowercase boolean DEFAULT true,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text[]
AS 'MODULE_PATHNAME', 'ii42_normalize_tokens_sql'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_normalize_tokens(
    tokens varchar[],
    lowercase boolean DEFAULT true,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text[]
AS 'MODULE_PATHNAME', 'ii42_normalize_tokens_sql'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_tokenize_text(
    input_text text,
    lowercase boolean DEFAULT true,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text[]
AS 'MODULE_PATHNAME', 'ii42_tokenize_text_sql'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_highlight(
    doc_tokens text[],
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_highlight_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_highlight(
    doc_tokens varchar[],
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_highlight_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_highlight(
    doc_text text,
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_highlight(
        ii42_tokenize_text($1, $5, $6, $7, $8),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8
    )
$$;

CREATE FUNCTION ii42_highlight(
    doc_text varchar,
    query_text text,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_highlight(
        ii42_tokenize_text($1::text, $5, $6, $7, $8),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8
    )
$$;


CREATE FUNCTION ii42_snippet(
    doc_tokens text[],
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_snippet_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_snippet(
    doc_tokens varchar[],
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_snippet_tokens_cfg'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

CREATE FUNCTION ii42_snippet(
    doc_text text,
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_snippet(
        ii42_tokenize_text($1, $6, $7, $8, $9),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8,
        $9
    )
$$;

CREATE FUNCTION ii42_snippet(
    doc_text varchar,
    query_text text,
    max_tokens int4 DEFAULT 24,
    start_tag text DEFAULT '<b>',
    end_tag text DEFAULT '</b>',
    lowercase boolean DEFAULT false,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT false,
    fold_diacritics boolean DEFAULT false
)
RETURNS text
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_snippet(
        ii42_tokenize_text($1::text, $6, $7, $8, $9),
        $2,
        $3,
        $4,
        $5,
        $6,
        $7,
        $8,
        $9
    )
$$;

CREATE FUNCTION ii42_a150_model_manifest(
    model_path text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_a150_model_manifest'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_a150_model_manifest(text) IS
'Read and validate an A150 server-local model checkout manifest.json.';

CREATE FUNCTION ii42_a150_model_create_table(
    schema_name text,
    table_name text
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_a150_model_create_table'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_a150_model_create_table(text, text) IS
'Create the A150 model checkout registry table contract.';

CREATE FUNCTION ii42_model_create_table(
    schema_name text,
    table_name text
)
RETURNS void
LANGUAGE SQL VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_a150_model_create_table($1, $2)
$$;

COMMENT ON FUNCTION ii42_model_create_table(text, text) IS
'Create the ii42 model checkout registry table contract.';

CREATE FUNCTION ii42_a150_model_register(
    model_table regclass,
    model_id text,
    model_path text,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_a150_model_register'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_a150_model_register(
    regclass,
    text,
    text,
    jsonb
) IS
'Register or replace an A150 server-local model checkout by manifest.';

CREATE FUNCTION ii42_model_register(
    model_table regclass,
    model_id text,
    model_path text,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
LANGUAGE SQL VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_a150_model_register($1, $2, $3, $4)
$$;

COMMENT ON FUNCTION ii42_model_register(regclass, text, text, jsonb) IS
'Register or replace an ii42 server-local model checkout by manifest.';

CREATE FUNCTION ii42_model_import(
    model_table regclass,
    model_path text,
    metadata jsonb DEFAULT '{}'::jsonb,
    runtime_overrides jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    import_plan jsonb;
BEGIN
    import_plan := ii42_model_import_plan(model_path, runtime_overrides);
    PERFORM ii42_model_register(
        model_table,
        import_plan->>'model_id',
        model_path,
        COALESCE(metadata, '{}'::jsonb) || jsonb_build_object(
            'imported_by', 'ii42_model_import',
            'runtime_provider', import_plan->>'runtime_provider',
            'runtime_address_type', import_plan->>'runtime_address_type',
            'runtime_parameters', import_plan->'runtime_parameters'
        )
    );

    RETURN import_plan || jsonb_build_object(
        'registered', true,
        'model_table', model_table::text
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_import(regclass, text, jsonb, jsonb) IS
'Import and register a server-local ii42 model checkout using model_id and runtime configuration from the manifest.';

CREATE FUNCTION ii42_a150_model_list(
    model_table regclass
)
RETURNS TABLE(
    model_id text,
    model_path text,
    manifest jsonb,
    metadata jsonb,
    manifest_fingerprint text,
    created_at timestamptz
)
AS 'MODULE_PATHNAME', 'ii42_a150_model_list'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_a150_model_list(regclass) IS
'List registered A150 model checkouts.';

CREATE FUNCTION ii42_model_manifest(
    model_path text
)
RETURNS jsonb
LANGUAGE SQL VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_a150_model_manifest($1)
$$;

COMMENT ON FUNCTION ii42_model_manifest(text) IS
'Read and validate an ii42 server-local model checkout manifest.json.';

CREATE FUNCTION ii42_model_import_plan(
    model_path text,
    runtime_overrides jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    manifest jsonb;
    runtime text;
    encoder_relpath text;
    declared_address text;
    runtime_address text;
    runtime_address_type text;
    runtime_parameters jsonb;
    runtime_error text;
    runtime_service jsonb;
BEGIN
    IF NULLIF(model_path, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model path must not be empty';
    END IF;
    IF runtime_overrides IS NULL THEN
        runtime_overrides := '{}'::jsonb;
    END IF;
    IF jsonb_typeof(runtime_overrides) <> 'object' THEN
        RAISE EXCEPTION 'ii42 runtime overrides must be a JSON object';
    END IF;

    manifest := ii42_model_manifest(model_path);
    IF manifest ? 'runtime_parameters'
        AND jsonb_typeof(manifest->'runtime_parameters') <> 'object' THEN
        RAISE EXCEPTION 'ii42 runtime_parameters must be a JSON object';
    END IF;

    runtime := manifest->>'runtime';
    encoder_relpath := manifest#>>'{artifacts,encoder,path}';
    declared_address := COALESCE(
        manifest->>'runtime_address',
        manifest#>>'{runtime_endpoint,url}',
        manifest#>>'{runtime_connection,address}'
    );
    runtime_address := COALESCE(
        declared_address,
        CASE
            WHEN NULLIF(encoder_relpath, '') IS NOT NULL
                THEN model_path || '/' || encoder_relpath
            ELSE model_path
        END
    );
    runtime_address_type := CASE
        WHEN declared_address LIKE 'http://%'
            OR declared_address LIKE 'https://%' THEN 'remote_endpoint'
        WHEN NULLIF(encoder_relpath, '') IS NOT NULL THEN 'server_local_artifact'
        ELSE 'model_checkout'
    END;
    runtime_parameters := COALESCE(
        manifest->'runtime_parameters',
        '{}'::jsonb
    ) || runtime_overrides;
    runtime_service := CASE
        WHEN runtime = 'onnxruntime' THEN ii42_runtime_service_status()
        ELSE NULL
    END;
    runtime_error := CASE
        WHEN runtime = 'mock' THEN NULL
        WHEN runtime = 'onnxruntime'
             AND runtime_address_type <> 'server_local_artifact' THEN
            'ONNX Runtime requires a server-local encoder artifact'
        WHEN runtime = 'onnxruntime'
             AND ii42_onnxruntime_build_info() NOT LIKE 'enabled:%' THEN
            'ONNX Runtime execution is not linked in this ii42 build'
        WHEN runtime = 'onnxruntime' THEN
            CASE
                WHEN COALESCE(
                    (runtime_service->>'ready_for_text_encoding')::boolean,
                    false
                ) THEN NULL
                ELSE
                    'II-42 SAE runtime service requires shared_preload_libraries and a ready runtime worker'
            END
        ELSE format('unsupported ii42 model runtime: %s', runtime)
    END;

    RETURN jsonb_build_object(
        'model_id', manifest->>'model_id',
        'model_path', model_path,
        'manifest', manifest,
        'runtime', runtime,
        'runtime_abi', manifest->>'runtime_abi',
        'model_format', manifest->>'model_format',
        'runtime_provider', CASE
            WHEN runtime = 'onnxruntime' THEN 'ii42_runtime_service'
            WHEN runtime = 'mock' THEN 'manifest_fixture'
            ELSE runtime
        END,
        'runtime_service', runtime_service,
        'runtime_address', runtime_address,
        'runtime_address_type', runtime_address_type,
        'runtime_parameters', runtime_parameters,
        'runtime_io', manifest->'runtime_io',
        'runtime_output', manifest->'runtime_output',
        'atom_space', manifest#>>'{index_compatibility,atom_space}',
        'scoring_profile', COALESCE(
            manifest#>>'{index_compatibility,scoring}',
            manifest#>>'{index_compatibility,scoring_profile}'
        ),
        'can_import', true,
        'can_execute_in_this_build', runtime_error IS NULL,
        'runtime_error', runtime_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_import_plan(text, jsonb) IS
'Validate a model checkout and describe its runtime provider, address, and parameters before registration.';

CREATE FUNCTION ii42_model_artifact_json(
    model_path text,
    artifact_key text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_model_artifact_json'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_artifact_json(text, text) IS
'Read and validate a JSON artifact declared in an ii42 model checkout manifest.';

CREATE FUNCTION ii42_model_list(
    model_table regclass
)
RETURNS TABLE(
    model_id text,
    model_path text,
    manifest jsonb,
    metadata jsonb,
    manifest_fingerprint text,
    created_at timestamptz
)
LANGUAGE SQL STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT *
    FROM ii42_a150_model_list($1)
$$;

COMMENT ON FUNCTION ii42_model_list(regclass) IS
'List registered ii42 model checkouts.';

CREATE FUNCTION ii42_a150_index_options(
    index_name regclass
)
RETURNS jsonb
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    WITH idx AS (
        SELECT
            c.oid,
            c.reloptions,
            am.amname AS access_method
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_am am
            ON am.oid = c.relam
        WHERE c.oid = $1
    ),
    kv AS (
        SELECT
            split_part(opt, '=', 1) AS key,
            substring(opt FROM position('=' IN opt) + 1) AS value
        FROM idx
        CROSS JOIN LATERAL unnest(
            COALESCE(idx.reloptions, ARRAY[]::text[])
        ) AS opt
        WHERE position('=' IN opt) > 0
    ),
    resolved AS (
        SELECT
            COALESCE(
                (SELECT value FROM kv WHERE key = 'model' LIMIT 1),
                (SELECT value FROM kv WHERE key = 'a150_model' LIMIT 1)
            ) AS model,
            COALESCE(
                (SELECT value FROM kv WHERE key = 'model_path' LIMIT 1),
                (SELECT value FROM kv WHERE key = 'a150_model_path' LIMIT 1)
            ) AS model_path,
            COALESCE(
                (SELECT value FROM kv
                 WHERE key = 'generation_table' LIMIT 1),
                (SELECT value FROM kv
                 WHERE key = 'a150_generation_table' LIMIT 1)
            ) AS generation_table,
            COALESCE(
                (SELECT value FROM kv
                 WHERE key = 'generation_id' LIMIT 1),
                (SELECT value FROM kv
                 WHERE key = 'a150_generation_id' LIMIT 1)
            ) AS generation_id,
            (SELECT value FROM kv WHERE key = 'atom_space' LIMIT 1)
                AS atom_space,
            (SELECT value FROM kv WHERE key = 'scoring_profile' LIMIT 1)
                AS scoring_profile,
            (SELECT value FROM kv
             WHERE key = 'semantic_overlay_table' LIMIT 1)
                AS semantic_overlay_table,
            (SELECT value FROM kv
             WHERE key = 'semantic_debt_table' LIMIT 1)
                AS semantic_debt_table,
            (SELECT value::int4 FROM kv
             WHERE key = 'semantic_maintenance_max_rows' LIMIT 1)
                AS semantic_maintenance_max_rows,
            (SELECT value::int4 FROM kv
             WHERE key = 'auto_rebuild_semantic_pending_docs' LIMIT 1)
                AS auto_rebuild_semantic_pending_docs,
            (SELECT value::int4 FROM kv
             WHERE key = 'auto_rebuild_semantic_delta_bytes' LIMIT 1)
                AS auto_rebuild_semantic_delta_bytes,
            COALESCE(
                (SELECT value::boolean FROM kv
                 WHERE key = 'allow_native_semantic_hot_fallback' LIMIT 1),
                false
            ) AS allow_native_semantic_hot_fallback,
            COALESCE(
                (SELECT value::boolean FROM kv
                 WHERE key = 'native_semantic_delta_maintenance' LIMIT 1),
                false
            ) AS native_semantic_delta_maintenance,
            COALESCE(
                (SELECT value FROM kv WHERE key = 'consistency' LIMIT 1),
                'realtime'
            ) AS consistency
    )
    SELECT jsonb_build_object(
        'index_name', $1::text,
        'access_method', (SELECT access_method FROM idx),
        'consistency', (SELECT consistency FROM resolved),
        'model', (SELECT model FROM resolved),
        'model_path', (SELECT model_path FROM resolved),
        'generation_table', (SELECT generation_table FROM resolved),
        'generation_id', (SELECT generation_id FROM resolved),
        'atom_space', (SELECT atom_space FROM resolved),
        'scoring_profile', (SELECT scoring_profile FROM resolved),
        'semantic_overlay_table',
            (SELECT semantic_overlay_table FROM resolved),
        'semantic_debt_table',
            (SELECT semantic_debt_table FROM resolved),
        'semantic_maintenance_max_rows',
            (SELECT semantic_maintenance_max_rows FROM resolved),
        'auto_rebuild_semantic_pending_docs',
            (SELECT auto_rebuild_semantic_pending_docs FROM resolved),
        'auto_rebuild_semantic_delta_bytes',
            (SELECT auto_rebuild_semantic_delta_bytes FROM resolved),
        'allow_native_semantic_hot_fallback',
            (SELECT allow_native_semantic_hot_fallback FROM resolved),
        'native_semantic_delta_maintenance',
            (SELECT native_semantic_delta_maintenance FROM resolved),
        'a150_model', (SELECT model FROM resolved),
        'a150_model_path', (SELECT model_path FROM resolved),
        'a150_generation_table', (SELECT generation_table FROM resolved),
        'a150_generation_id', (SELECT generation_id FROM resolved),
        'is_model_configured',
            (SELECT model IS NOT NULL FROM resolved),
        'is_generation_configured',
            (SELECT generation_table IS NOT NULL
                    AND generation_id IS NOT NULL
             FROM resolved),
        'is_generation_compatibility_configured',
            (SELECT atom_space IS NOT NULL
                    AND scoring_profile IS NOT NULL
             FROM resolved),
        'is_a150_configured',
            EXISTS (
                SELECT 1
                FROM kv
                WHERE key IN (
                    'model',
                    'model_path',
                    'generation_table',
                    'generation_id',
                    'a150_model',
                    'a150_model_path',
                    'a150_generation_table',
                    'a150_generation_id',
                    'atom_space',
                    'scoring_profile',
                    'semantic_overlay_table',
                    'semantic_debt_table',
                    'semantic_maintenance_max_rows',
                    'auto_rebuild_semantic_pending_docs',
                    'auto_rebuild_semantic_delta_bytes',
                    'allow_native_semantic_hot_fallback',
                    'native_semantic_delta_maintenance'
                )
            )
    )
$$;

COMMENT ON FUNCTION ii42_a150_index_options(regclass) IS
'Describe A150 model/generation reloptions attached to a ii42 index.';

CREATE FUNCTION ii42_index_model_options(
    index_name regclass
)
RETURNS jsonb
LANGUAGE SQL STABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_a150_index_options($1)
$$;

COMMENT ON FUNCTION ii42_index_model_options(regclass) IS
'Describe model/generation reloptions attached to an ii42 index.';

CREATE FUNCTION ii42_model_generation_options(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_table regclass;
    target_generation_id text;
    generation_metadata jsonb;
    generation_model text;
    generation_atom_space text;
    generation_scoring_profile text;
    generation_rows int8;
BEGIN
    options := ii42_index_model_options(index_name);

    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            options->>'access_method';
    END IF;
    IF NULLIF(options->>'model', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing model option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_table option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_id', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF NULLIF(options->>'atom_space', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing atom_space option',
            index_name;
    END IF;
    IF NULLIF(options->>'scoring_profile', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing scoring_profile option',
            index_name;
    END IF;

    generation_table := (options->>'generation_table')::regclass;
    target_generation_id := options->>'generation_id';
    EXECUTE format(
        'SELECT metadata FROM %s WHERE generation_id = $1',
        generation_table
    )
    INTO generation_metadata
    USING target_generation_id;
    GET DIAGNOSTICS generation_rows = ROW_COUNT;

    IF generation_rows <> 1 THEN
        RAISE EXCEPTION
            'expected exactly one ii42 generation row for %.%, found %',
            generation_table,
            target_generation_id,
            generation_rows;
    END IF;

    generation_model := COALESCE(
        generation_metadata->>'model',
        generation_metadata->>'model_id'
    );
    generation_atom_space := COALESCE(
        generation_metadata->>'atom_space',
        generation_metadata#>>'{index_compatibility,atom_space}'
    );
    generation_scoring_profile := COALESCE(
        generation_metadata->>'scoring_profile',
        generation_metadata->>'scoring',
        generation_metadata#>>'{index_compatibility,scoring}'
    );

    IF NULLIF(generation_model, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 generation %.% is missing model_id metadata',
            generation_table,
            target_generation_id;
    END IF;
    IF generation_model <> options->>'model' THEN
        RAISE EXCEPTION
            'ii42 generation model_id mismatch: index expects %, generation has %',
            options->>'model',
            generation_model;
    END IF;
    IF NULLIF(generation_atom_space, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 generation %.% is missing atom_space metadata',
            generation_table,
            target_generation_id;
    END IF;
    IF generation_atom_space <> options->>'atom_space' THEN
        RAISE EXCEPTION
            'ii42 generation atom_space mismatch: index expects %, generation has %',
            options->>'atom_space',
            generation_atom_space;
    END IF;
    IF NULLIF(generation_scoring_profile, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 generation %.% is missing scoring_profile metadata',
            generation_table,
            target_generation_id;
    END IF;
    IF generation_scoring_profile <> options->>'scoring_profile' THEN
        RAISE EXCEPTION
            'ii42 generation scoring_profile mismatch: index expects %, generation has %',
            options->>'scoring_profile',
            generation_scoring_profile;
    END IF;

    RETURN jsonb_build_object(
        'index', options,
        'generation_metadata', generation_metadata,
        'generation_table', generation_table::text,
        'generation_id', target_generation_id,
        'is_compatible', true
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_options(regclass) IS
'Validate and describe model/generation compatibility for an ii42 model-backed index.';

CREATE FUNCTION ii42_model_generation_upsert(
    index_name regclass,
    generation bytea,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_table regclass;
    target_generation_id text;
    semantic_delta_generation_id text;
    publish_metadata jsonb;
BEGIN
    options := ii42_index_model_options(index_name);

    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            options->>'access_method';
    END IF;
    IF NULLIF(options->>'model', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing model option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_table option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_id', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF NULLIF(options->>'atom_space', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing atom_space option',
            index_name;
    END IF;
    IF NULLIF(options->>'scoring_profile', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing scoring_profile option',
            index_name;
    END IF;

    generation_table := (options->>'generation_table')::regclass;
    target_generation_id := options->>'generation_id';
    publish_metadata := COALESCE(metadata, '{}'::jsonb) || jsonb_build_object(
        'model_id', options->>'model',
        'atom_space', options->>'atom_space',
        'scoring_profile', options->>'scoring_profile',
        'index_name', index_name::text
    );

    PERFORM ii42_sae_generation_upsert(
        generation_table,
        target_generation_id,
        generation,
        publish_metadata
    );

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(index_name);
        PERFORM ii42_sae_generation_delete(
            generation_table,
            semantic_delta_generation_id
        );
        PERFORM ii42_index_native_semantic_tail_clear(index_name);
    END IF;
    PERFORM ii42_model_semantic_debt_sync_configured_native_counters(
        index_name
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_upsert(
    regclass,
    bytea,
    jsonb
) IS
$ii42_comment$
Publish a model-backed generation payload using compatibility metadata from
an ii42 index. Replacing the base generation invalidates any materialized
semantic delta generation and clears the previous native semantic tail,
including native semantic delta, debt-log, and tombstone segments, then
resynchronizes native semantic debt counters from the configured SQL ledger.
$ii42_comment$;

CREATE FUNCTION ii42_model_generation_upsert_file(
    index_name regclass,
    generation_path text,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    generation bytea;
BEGIN
    IF NULLIF(generation_path, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 generation file path must not be empty';
    END IF;

    generation := pg_catalog.pg_read_binary_file(generation_path);
    PERFORM ii42_model_generation_upsert(index_name, generation, metadata);
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_upsert_file(
    regclass,
    text,
    jsonb
) IS
'Publish a model-backed generation payload from a server-local binary file.';

CREATE FUNCTION ii42_model_generation_upsert_from_table(
    index_name regclass,
    source_table regclass,
    doc_id_column name,
    atom_ids_column name,
    atom_impacts_column name,
    impact_head_size int4 DEFAULT 128,
    atom_sources_column name DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    table_status jsonb;
    generation bytea;
    publish_metadata jsonb;
BEGIN
    table_status := ii42_evidence_atom_table_status(
        source_table,
        doc_id_column,
        atom_ids_column,
        atom_impacts_column,
        atom_sources_column
    );
    IF (
        table_status->>'is_valid'
    )::boolean IS DISTINCT FROM true THEN
        RAISE EXCEPTION 'invalid ii42 document atom table: %',
            table_status;
    END IF;

    generation := ii42_evidence_atom_build_generation_from_table(
        source_table,
        doc_id_column,
        atom_ids_column,
        atom_impacts_column,
        impact_head_size,
        atom_sources_column
    );
    publish_metadata := COALESCE(metadata, '{}'::jsonb) || jsonb_build_object(
        'builder', 'ii42_evidence_atom_build_generation_from_table',
        'source_table', source_table::text,
        'atom_table_status', table_status
    );

    PERFORM ii42_model_generation_upsert(
        index_name,
        generation,
        publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_upsert_from_table(
    regclass,
    regclass,
    name,
    name,
    name,
    int4,
    name,
    jsonb
) IS
'Build and publish a model-backed generation from a table of document atom arrays.';

CREATE FUNCTION ii42_model_generation_build_from_text_table(
    index_name regclass,
    source_table regclass,
    doc_id_column name,
    text_column name,
    impact_head_size int4 DEFAULT 128,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    source_row record;
    encoded jsonb;
    atom_ids int4[];
    atom_impacts real[];
    rows_done int8 := 0;
    rows_total int8 := 0;
    started_at timestamptz := clock_timestamp();
    source_sql text;
    publish_metadata jsonb;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION 'ii42 impact_head_size must be positive';
    END IF;

    EXECUTE format(
        'SELECT count(*) FROM %s WHERE %I IS NOT NULL',
        source_table,
        text_column
    )
    INTO rows_total;

    IF to_regclass('pg_temp.ii42_runtime_doc_atoms') IS NOT NULL THEN
        DROP TABLE pg_temp.ii42_runtime_doc_atoms;
    END IF;
    CREATE TEMP TABLE ii42_runtime_doc_atoms (
        doc_id text PRIMARY KEY,
        atom_ids int4[] NOT NULL,
        atom_impacts real[] NOT NULL
    ) ON COMMIT DROP;

    source_sql := format(
        'SELECT %1$I::text AS doc_id, %2$I::text AS doc_text '
        'FROM %3$s WHERE %2$I IS NOT NULL ORDER BY %1$I::text',
        doc_id_column,
        text_column,
        source_table
    );

    FOR source_row IN EXECUTE source_sql LOOP
        IF NULLIF(source_row.doc_id, '') IS NULL THEN
            RAISE EXCEPTION 'ii42 source document id must not be empty';
        END IF;

        encoded := ii42_model_encode_text(index_name, source_row.doc_text);

        SELECT array_agg(value::int4 ORDER BY ordinality)
        INTO atom_ids
        FROM jsonb_array_elements_text(encoded->'atoms')
            WITH ORDINALITY AS atom(value, ordinality);

        SELECT array_agg(value::real ORDER BY ordinality)
        INTO atom_impacts
        FROM jsonb_array_elements_text(encoded->'weights')
            WITH ORDINALITY AS weight(value, ordinality);

        INSERT INTO pg_temp.ii42_runtime_doc_atoms (
            doc_id,
            atom_ids,
            atom_impacts
        )
        VALUES (source_row.doc_id, atom_ids, atom_impacts);

        rows_done := rows_done + 1;
    END LOOP;

    IF rows_done = 0 THEN
        RAISE EXCEPTION 'ii42 source table produced no encodable text rows';
    END IF;

    publish_metadata := COALESCE(metadata, '{}'::jsonb) || jsonb_build_object(
        'builder', 'ii42_model_generation_build_from_text_table',
        'build_mode', 'runtime_text_table',
        'source_table', source_table::text,
        'doc_id_column', doc_id_column::text,
        'text_column', text_column::text,
        'rows_encoded', rows_done,
        'rows_total', rows_total,
        'started_at', started_at,
        'finished_at', clock_timestamp()
    );

    PERFORM ii42_model_generation_upsert_from_table(
        index_name,
        'pg_temp.ii42_runtime_doc_atoms'::regclass,
        'doc_id'::name,
        'atom_ids'::name,
        'atom_impacts'::name,
        impact_head_size,
        NULL::name,
        publish_metadata
    );

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'source_table', source_table::text,
        'build_mode', 'runtime_text_table',
        'rows_encoded', rows_done,
        'rows_total', rows_total,
        'impact_head_size', impact_head_size,
        'duration_ms',
            extract(epoch FROM clock_timestamp() - started_at) * 1000.0,
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_from_text_table(
    regclass,
    regclass,
    name,
    name,
    int4,
    jsonb
) IS
'Encode a text table through the configured model runtime and publish a model-backed generation.';

CREATE FUNCTION ii42_model_generation_delete(
    index_name regclass
)
RETURNS boolean
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_table regclass;
    generation_id text;
    semantic_delta_generation_id text;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_table option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_id', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    generation_table := (options->>'generation_table')::regclass;
    generation_id := options->>'generation_id';

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(index_name);
        PERFORM ii42_sae_generation_delete(
            generation_table,
            semantic_delta_generation_id
        );
        PERFORM ii42_index_native_semantic_delta_clear(index_name);
    END IF;
    PERFORM ii42_model_semantic_debt_sync_configured_native_counters(
        index_name
    );

    RETURN ii42_sae_generation_delete(generation_table, generation_id);
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_delete(regclass) IS
$ii42_comment$
Delete the resident generation payload attached to an ii42 model-backed index.
When the index also has a mutable semantic bridge, the deterministic semantic
delta generation and native semantic tail are cleared in the same lifecycle
operation so stale semantic materialization cannot survive base generation
deletion. Native semantic debt counters are also synchronized back to the SQL
ledger mirror for the current configured generation id.
$ii42_comment$;

CREATE FUNCTION ii42_model_index_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_table regclass;
    target_generation_id text;
    generation_rows int8 := 0;
    generation_bytes int8;
    generation_metadata jsonb;
    compatibility jsonb;
    compatibility_error text;
    cache_state jsonb := '[]'::jsonb;
BEGIN
    options := ii42_index_model_options(index_name);

    IF NULLIF(options->>'generation_table', '') IS NOT NULL
       AND NULLIF(options->>'generation_id', '') IS NOT NULL THEN
        BEGIN
            generation_table := (options->>'generation_table')::regclass;
            target_generation_id := options->>'generation_id';
            EXECUTE format(
                'SELECT metadata, '
                || 'CASE '
                || 'WHEN metadata->>''generation_bytes'' ~ ''^[0-9]+$'' '
                || 'THEN (metadata->>''generation_bytes'')::int8 '
                || 'ELSE 0::int8 '
                || 'END '
                || 'FROM %s WHERE generation_id = $1',
                generation_table
            )
            INTO generation_metadata, generation_bytes
            USING target_generation_id;
            GET DIAGNOSTICS generation_rows = ROW_COUNT;

            SELECT COALESCE(jsonb_agg(to_jsonb(cache_row)), '[]'::jsonb)
            INTO cache_state
            FROM ii42_sae_generation_cache_state() AS cache_row
            WHERE cache_row.relation_oid = generation_table::oid
              AND cache_row.generation_id = target_generation_id;
        EXCEPTION WHEN others THEN
            compatibility_error := SQLERRM;
        END;
    END IF;

    BEGIN
        compatibility := ii42_model_generation_options(index_name);
    EXCEPTION WHEN others THEN
        compatibility_error := COALESCE(compatibility_error, SQLERRM);
    END;

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'options', options,
        'generation_table', COALESCE(generation_table::text, NULL),
        'generation_id', target_generation_id,
        'generation_exists', generation_rows = 1,
        'generation_bytes', generation_bytes,
        'generation_metadata', generation_metadata,
        'is_compatible', compatibility IS NOT NULL,
        'compatibility_error', compatibility_error,
        'cache_state', cache_state
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_index_status(regclass) IS
'Inspect model-backed ii42 index, generation metadata, compatibility, and cache state.';

CREATE FUNCTION ii42_model_scoring_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    manifest jsonb;
    manifest_scoring_profile text;
    scoring_artifact jsonb;
    scoring_artifact_error text;
    scoring_config jsonb;
    scoring_profile text;
    contract jsonb;
    status_error text;
BEGIN
    BEGIN
        options := ii42_index_model_options(index_name);
        scoring_profile := options->>'scoring_profile';
        contract := ii42_scoring_profile_contract(scoring_profile);

        IF NULLIF(options->>'model_path', '') IS NOT NULL THEN
            manifest := ii42_model_manifest(options->>'model_path');
            manifest_scoring_profile := COALESCE(
                manifest#>>'{index_compatibility,scoring}',
                manifest#>>'{index_compatibility,scoring_profile}'
            );

            BEGIN
                scoring_artifact := ii42_model_artifact_json(
                    options->>'model_path',
                    'scoring_profile'
                );
            EXCEPTION WHEN others THEN
                scoring_artifact_error := SQLERRM;
            END;
        END IF;

        IF scoring_artifact IS NOT NULL THEN
            scoring_config := jsonb_build_object(
                'api_version', 'A180b',
                'profile', scoring_artifact->>'profile',
                'version', scoring_artifact->'version',
                'score_inputs', scoring_artifact->'score_inputs',
                'weights', COALESCE(
                    scoring_artifact->'weights',
                    jsonb_build_object('bm25', 1.0, 'sae', 1.0)
                ),
                'query_scale', COALESCE(
                    scoring_artifact->'query_scale',
                    jsonb_build_object('default', 1.0)
                ),
                'normalization', scoring_artifact->'normalization',
                'admission_policy', COALESCE(
                    scoring_artifact->'admission_policy',
                    '{}'::jsonb
                ),
                'fanout_policy', COALESCE(
                    scoring_artifact->'fanout_policy',
                    '{}'::jsonb
                ),
                'tie_break', COALESCE(
                    scoring_artifact->'tie_break',
                    jsonb_build_array('score desc', 'doc id asc')
                ),
                'diagnostics', COALESCE(
                    scoring_artifact->'diagnostics',
                    '[]'::jsonb
                ),
                'dense_runtime_dependency',
                    scoring_artifact->'dense_runtime_dependency'
            );
        END IF;
    EXCEPTION WHEN others THEN
        status_error := SQLERRM;
    END;

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'options', options,
        'scoring_profile', scoring_profile,
        'manifest_scoring_profile', manifest_scoring_profile,
        'scoring_artifact', scoring_artifact,
        'scoring_artifact_error', scoring_artifact_error,
        'scoring_config', scoring_config,
        'contract', contract,
        'is_supported',
            COALESCE((contract->>'is_supported')::boolean, false),
        'is_manifest_compatible',
            manifest_scoring_profile IS NULL
            OR manifest_scoring_profile = scoring_profile,
        'is_artifact_compatible',
            scoring_artifact IS NOT NULL
            AND scoring_artifact->>'profile' = scoring_profile
            AND jsonb_typeof(scoring_artifact->'version') = 'number'
            AND jsonb_typeof(scoring_artifact->'score_inputs') = 'array'
            AND scoring_artifact->'score_inputs' ? 'bm25'
            AND scoring_artifact->'score_inputs' ? 'sae'
            AND scoring_artifact->>'dense_runtime_dependency' = 'false'
            AND jsonb_typeof(scoring_artifact->'normalization') = 'object'
            AND jsonb_typeof(scoring_artifact->'weights') = 'object'
            AND jsonb_typeof(scoring_artifact->'admission_policy') = 'object'
            AND jsonb_typeof(scoring_artifact->'fanout_policy') = 'object',
        'has_query_calibration',
            jsonb_typeof(scoring_artifact->'query_scale') = 'object',
        'has_fanout_policy',
            jsonb_typeof(scoring_artifact->'fanout_policy') = 'object',
        'status_error', status_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_scoring_status(regclass) IS
'Inspect scoring-profile compatibility for an II-42 model-backed index.';

CREATE FUNCTION ii42_model_scoring_config(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    status jsonb;
BEGIN
    status := ii42_model_scoring_status(index_name);
    IF (status->>'is_artifact_compatible')::boolean IS DISTINCT FROM true THEN
        RAISE EXCEPTION 'ii42 scoring artifact is not production-compatible: %',
            status;
    END IF;

    RETURN COALESCE(status->'scoring_config', '{}'::jsonb)
        || jsonb_build_object(
            'index_name', index_name::text,
            'is_artifact_compatible', true
        );
END;
$$;

COMMENT ON FUNCTION ii42_model_scoring_config(regclass) IS
'Return the A180b deployable BM25+SAE scoring configuration for an II-42 model-backed index.';

CREATE FUNCTION ii42_model_generation_build_plan(
    index_name regclass,
    source_table regclass,
    doc_id_column name,
    atom_ids_column name,
    atom_impacts_column name,
    impact_head_size int4 DEFAULT 128,
    atom_sources_column name DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    index_status jsonb;
    runtime_status jsonb;
    scoring_status jsonb;
    table_status jsonb;
    status_error text;
BEGIN
    BEGIN
        index_status := ii42_model_index_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := SQLERRM;
    END;

    BEGIN
        runtime_status := ii42_model_runtime_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := COALESCE(status_error, SQLERRM);
    END;

    BEGIN
        scoring_status := ii42_model_scoring_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := COALESCE(status_error, SQLERRM);
    END;

    BEGIN
        table_status := ii42_evidence_atom_table_status(
            source_table,
            doc_id_column,
            atom_ids_column,
            atom_impacts_column,
            atom_sources_column
        );
    EXCEPTION WHEN others THEN
        status_error := COALESCE(status_error, SQLERRM);
    END;

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'source_table', source_table::text,
        'build_mode', 'precomputed_atom_table',
        'impact_head_size', impact_head_size,
        'index_status', index_status,
        'runtime_status', runtime_status,
        'scoring_status', scoring_status,
        'atom_table_status', table_status,
        'can_publish',
            COALESCE((table_status->>'is_valid')::boolean, false)
            AND COALESCE(
                (scoring_status->>'is_supported')::boolean,
                false
            )
            AND COALESCE(
                (scoring_status->>'is_manifest_compatible')::boolean,
                false
            )
            AND COALESCE(
                (scoring_status->>'is_artifact_compatible')::boolean,
                false
            ),
        'requires_document_encoder', false,
        'requires_query_runtime', false,
        'status_error', status_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_plan(
    regclass,
    regclass,
    name,
    name,
    name,
    int4,
    name
) IS
'Inspect whether a precomputed atom table can be published to an II-42 model-backed index.';

CREATE FUNCTION ii42_model_generation_build_job_create_table(
    schema_name text,
    table_name text
)
RETURNS void
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
BEGIN
    IF NULLIF(schema_name, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 build job schema name must not be empty';
    END IF;
    IF NULLIF(table_name, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 build job table name must not be empty';
    END IF;

    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS %I.%I ('
        'job_id text PRIMARY KEY, '
        'index_oid oid NOT NULL, '
        'index_name text NOT NULL, '
        'generation_table text, '
        'generation_id text, '
        'source_table text NOT NULL, '
        'build_mode text NOT NULL, '
        'state text NOT NULL DEFAULT ''planned'' CHECK (state IN ('
        '''planned'', ''running'', ''published'', ''failed'', '
        '''canceled'')), '
        'created_at timestamptz NOT NULL DEFAULT clock_timestamp(), '
        'updated_at timestamptz NOT NULL DEFAULT clock_timestamp(), '
        'finished_at timestamptz, '
        'plan jsonb NOT NULL, '
        'progress jsonb NOT NULL DEFAULT ''{}''::jsonb, '
        'metadata jsonb NOT NULL DEFAULT ''{}''::jsonb, '
        'error text)',
        schema_name,
        table_name
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_create_table(text, text) IS
'Create the A190 generation build job table used for resumable builder status.';

CREATE FUNCTION ii42_model_generation_build_job_start(
    job_table regclass,
    index_name regclass,
    source_table regclass,
    doc_id_column name,
    atom_ids_column name,
    atom_impacts_column name,
    impact_head_size int4 DEFAULT 128,
    atom_sources_column name DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS text
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    plan jsonb;
    options jsonb;
    job_id text;
BEGIN
    plan := ii42_model_generation_build_plan(
        index_name,
        source_table,
        doc_id_column,
        atom_ids_column,
        atom_impacts_column,
        impact_head_size,
        atom_sources_column
    );
    IF (plan->>'can_publish')::boolean IS DISTINCT FROM true THEN
        RAISE EXCEPTION 'ii42 generation build plan is not publishable: %',
            plan;
    END IF;

    options := ii42_index_model_options(index_name);
    job_id := format(
        'ii42_%s_%s_%s',
        index_name::oid,
        txid_current(),
        floor(extract(epoch FROM clock_timestamp()) * 1000)::int8
    );

    EXECUTE format(
        'INSERT INTO %s ('
        'job_id, index_oid, index_name, generation_table, generation_id, '
        'source_table, build_mode, state, plan, progress, metadata'
        ') VALUES ('
        '$1, $2, $3, $4, $5, $6, $7, ''planned'', $8, $9, $10'
        ')',
        job_table
    )
    USING
        job_id,
        index_name::oid,
        index_name::text,
        options->>'generation_table',
        options->>'generation_id',
        source_table::text,
        plan->>'build_mode',
        plan,
        jsonb_build_object(
            'phase', 'planned',
            'rows_done', 0,
            'rows_total', plan#>'{atom_table_status,rows}'
        ),
        COALESCE(metadata, '{}'::jsonb);

    RETURN job_id;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_start(
    regclass,
    regclass,
    regclass,
    name,
    name,
    name,
    int4,
    name,
    jsonb
) IS
'Record a validated A190 generation build job without publishing a payload.';

CREATE FUNCTION ii42_model_generation_build_job_update(
    job_table regclass,
    job_id text,
    state text,
    progress jsonb DEFAULT '{}'::jsonb,
    error text DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    row_json jsonb;
BEGIN
    IF NULLIF(job_id, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job id must not be empty';
    END IF;
    IF state NOT IN ('planned', 'running', 'published', 'failed', 'canceled') THEN
        RAISE EXCEPTION 'unsupported ii42 generation build job state: %',
            state;
    END IF;

    EXECUTE format(
        'UPDATE %s AS job SET '
        'state = $2, '
        'progress = COALESCE($3, ''{}''::jsonb), '
        'error = $4, '
        'metadata = job.metadata || COALESCE($5, ''{}''::jsonb), '
        'updated_at = clock_timestamp(), '
        'finished_at = CASE '
        'WHEN $2 IN (''published'', ''failed'', ''canceled'') '
        'THEN clock_timestamp() ELSE job.finished_at END '
        'WHERE job.job_id = $1 '
        'RETURNING to_jsonb(job)',
        job_table
    )
    INTO row_json
    USING job_id, state, progress, error, metadata;

    IF row_json IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job does not exist: %',
            job_id;
    END IF;

    RETURN row_json;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_update(
    regclass,
    text,
    text,
    jsonb,
    text,
    jsonb
) IS
'Update and return an A190 generation build job progress/status record.';

CREATE FUNCTION ii42_model_generation_build_job_status(
    job_table regclass,
    job_id text DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    status_json jsonb;
BEGIN
    IF job_id IS NULL THEN
        EXECUTE format(
            'SELECT COALESCE('
            'jsonb_agg(to_jsonb(job) ORDER BY updated_at DESC), '
            '''[]''::jsonb) FROM %s AS job',
            job_table
        )
        INTO status_json;
        RETURN status_json;
    END IF;

    EXECUTE format(
        'SELECT to_jsonb(job) FROM %s AS job WHERE job.job_id = $1',
        job_table
    )
    INTO status_json
    USING job_id;

    IF status_json IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job does not exist: %',
            job_id;
    END IF;

    RETURN status_json;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_status(regclass, text) IS
'Return one A190 generation build job record, or all records when job_id is NULL.';

CREATE FUNCTION ii42_model_generation_build_job_run_text_table(
    job_table regclass,
    index_name regclass,
    source_table regclass,
    doc_id_column name,
    text_column name,
    impact_head_size int4 DEFAULT 128,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    job_id text;
    rows_total int8 := 0;
    started_at timestamptz := clock_timestamp();
    plan jsonb;
    result jsonb;
    job_status jsonb;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION 'ii42 impact_head_size must be positive';
    END IF;

    EXECUTE format(
        'SELECT count(*) FROM %s WHERE %I IS NOT NULL',
        source_table,
        text_column
    )
    INTO rows_total;

    options := ii42_index_model_options(index_name);
    plan := jsonb_build_object(
        'index_name', index_name::text,
        'source_table', source_table::text,
        'build_mode', 'runtime_text_table',
        'doc_id_column', doc_id_column::text,
        'text_column', text_column::text,
        'impact_head_size', impact_head_size,
        'rows_total', rows_total,
        'runtime_status', ii42_model_runtime_status(index_name),
        'scoring_status', ii42_model_scoring_status(index_name),
        'started_at', started_at
    );

    job_id := format(
        'ii42_text_%s_%s_%s',
        index_name::oid,
        txid_current(),
        floor(extract(epoch FROM started_at) * 1000)::int8
    );

    EXECUTE format(
        'INSERT INTO %s ('
        'job_id, index_oid, index_name, generation_table, generation_id, '
        'source_table, build_mode, state, plan, progress, metadata'
        ') VALUES ('
        '$1, $2, $3, $4, $5, $6, $7, ''planned'', $8, $9, $10'
        ')',
        job_table
    )
    USING
        job_id,
        index_name::oid,
        index_name::text,
        options->>'generation_table',
        options->>'generation_id',
        source_table::text,
        'runtime_text_table',
        plan,
        jsonb_build_object(
            'phase', 'planned',
            'rows_done', 0,
            'rows_total', rows_total
        ),
        COALESCE(metadata, '{}'::jsonb);

    PERFORM ii42_model_generation_build_job_update(
        job_table,
        job_id,
        'running',
        jsonb_build_object(
            'phase', 'encoding',
            'rows_done', 0,
            'rows_total', rows_total
        ),
        NULL,
        '{}'::jsonb
    );

    BEGIN
        result := ii42_model_generation_build_from_text_table(
            index_name,
            source_table,
            doc_id_column,
            text_column,
            impact_head_size,
            COALESCE(metadata, '{}'::jsonb)
                || jsonb_build_object('job_id', job_id)
        );

        SELECT ii42_model_generation_build_job_update(
            job_table,
            job_id,
            'published',
            jsonb_build_object(
                'phase', 'published',
                'rows_done', (result->>'rows_encoded')::int8,
                'rows_total', rows_total,
                'duration_ms', result->'duration_ms'
            ),
            NULL,
            jsonb_build_object('build_result', result)
        )
        INTO job_status;
    EXCEPTION WHEN others THEN
        SELECT ii42_model_generation_build_job_update(
            job_table,
            job_id,
            'failed',
            jsonb_build_object(
                'phase', 'failed',
                'rows_done', 0,
                'rows_total', rows_total,
                'duration_ms',
                    extract(epoch FROM clock_timestamp() - started_at)
                    * 1000.0
            ),
            SQLERRM,
            '{}'::jsonb
        )
        INTO job_status;
        RAISE;
    END;

    RETURN job_status;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_run_text_table(
    regclass,
    regclass,
    regclass,
    name,
    name,
    int4,
    jsonb
) IS
$ii42_comment$
Run a job-visible runtime text-table generation build and publish its payload.
This A190 helper records lifecycle state but is not chunk-resumable yet.
$ii42_comment$;

CREATE FUNCTION ii42_model_generation_build_job_start_text_table(
    job_table regclass,
    index_name regclass,
    source_table regclass,
    doc_id_column name,
    text_column name,
    impact_head_size int4 DEFAULT 128,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS text
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    job_schema text;
    staging_relname text;
    staging_table_name text;
    job_id text;
    rows_total int8 := 0;
    plan jsonb;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION 'ii42 impact_head_size must be positive';
    END IF;

    SELECT n.nspname
    INTO job_schema
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.oid = job_table;

    IF job_schema IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job table does not exist: %',
            job_table;
    END IF;

    EXECUTE format(
        'SELECT count(*) FROM %1$s '
        'WHERE %2$I IS NOT NULL AND NULLIF(%3$I::text, '''') IS NOT NULL',
        source_table,
        text_column,
        doc_id_column
    )
    INTO rows_total;

    IF rows_total = 0 THEN
        RAISE EXCEPTION 'ii42 source table produced no encodable text rows';
    END IF;

    options := ii42_index_model_options(index_name);
    job_id := format(
        'ii42_text_chunk_%s_%s_%s',
        index_name::oid,
        txid_current(),
        floor(extract(epoch FROM clock_timestamp()) * 1000)::int8
    );
    staging_relname := format(
        'ii42_job_atoms_%s_%s',
        job_table::oid,
        txid_current()
    );
    staging_table_name := format('%I.%I', job_schema, staging_relname);

    EXECUTE format(
        'CREATE TABLE %s ('
        'doc_id text PRIMARY KEY, '
        'atom_ids int4[] NOT NULL, '
        'atom_impacts real[] NOT NULL)',
        staging_table_name
    );

    plan := jsonb_build_object(
        'index_name', index_name::text,
        'source_table', source_table::text,
        'build_mode', 'runtime_text_table_chunked',
        'doc_id_column', doc_id_column::text,
        'text_column', text_column::text,
        'impact_head_size', impact_head_size,
        'staging_table', staging_table_name,
        'rows_total', rows_total,
        'runtime_status', ii42_model_runtime_status(index_name),
        'scoring_status', ii42_model_scoring_status(index_name)
    );

    EXECUTE format(
        'INSERT INTO %s ('
        'job_id, index_oid, index_name, generation_table, generation_id, '
        'source_table, build_mode, state, plan, progress, metadata'
        ') VALUES ('
        '$1, $2, $3, $4, $5, $6, $7, ''planned'', $8, $9, $10'
        ')',
        job_table
    )
    USING
        job_id,
        index_name::oid,
        index_name::text,
        options->>'generation_table',
        options->>'generation_id',
        source_table::text,
        'runtime_text_table_chunked',
        plan,
        jsonb_build_object(
            'phase', 'planned',
            'rows_done', 0,
            'rows_total', rows_total,
            'last_doc_id', NULL
        ),
        COALESCE(metadata, '{}'::jsonb)
            || jsonb_build_object('staging_table', staging_table_name);

    RETURN job_id;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_start_text_table(
    regclass,
    regclass,
    regclass,
    name,
    name,
    int4,
    jsonb
) IS
$ii42_comment$
Start a chunk-resumable runtime text-table generation build. The function
creates a persistent staging atom table and records the A190d job plan.
$ii42_comment$;

CREATE FUNCTION ii42_model_generation_build_job_run_text_chunk(
    job_table regclass,
    job_id text,
    max_rows int4 DEFAULT 1000,
    publish_when_complete boolean DEFAULT true
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    job_row jsonb;
    plan jsonb;
    progress jsonb;
    state text;
    index_name regclass;
    source_table regclass;
    staging_table regclass;
    doc_id_column name;
    text_column name;
    impact_head_size int4;
    rows_total int8;
    rows_done int8;
    last_doc_id text;
    source_sql text;
    source_row record;
    encoded jsonb;
    atom_ids int4[];
    atom_impacts real[];
    processed int8 := 0;
    result jsonb;
    next_state text;
    next_phase text;
    created_at timestamptz;
    job_status jsonb;
    lock_key int8;
BEGIN
    IF NULLIF(job_id, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job id must not be empty';
    END IF;
    IF max_rows IS NULL OR max_rows <= 0 THEN
        RAISE EXCEPTION 'ii42 generation build max_rows must be positive';
    END IF;

    lock_key := hashtextextended(
        format('ii42_generation_job:%s:%s', job_table::text, job_id),
        0
    );
    IF pg_try_advisory_xact_lock(lock_key) IS DISTINCT FROM true THEN
        EXECUTE format(
            'SELECT to_jsonb(job) FROM %s AS job WHERE job.job_id = $1',
            job_table
        )
        INTO job_row
        USING job_id;
        IF job_row IS NULL THEN
            RAISE EXCEPTION 'ii42 generation build job does not exist: %',
                job_id;
        END IF;
        RETURN job_row || jsonb_build_object(
            'lock_not_acquired', true,
            'api_version', 'A190d',
            'reason', 'generation_build_job_already_running'
        );
    END IF;

    EXECUTE format(
        'SELECT to_jsonb(job) FROM %s AS job '
        'WHERE job.job_id = $1 FOR UPDATE',
        job_table
    )
    INTO job_row
    USING job_id;

    IF job_row IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job does not exist: %',
            job_id;
    END IF;

    state := job_row->>'state';
    IF state IN ('published', 'failed', 'canceled') THEN
        RETURN job_row;
    END IF;
    IF state NOT IN ('planned', 'running') THEN
        RAISE EXCEPTION 'unsupported ii42 generation build job state: %',
            state;
    END IF;

    plan := job_row->'plan';
    progress := COALESCE(job_row->'progress', '{}'::jsonb);
    index_name := (plan->>'index_name')::regclass;
    source_table := (plan->>'source_table')::regclass;
    staging_table := (plan->>'staging_table')::regclass;
    doc_id_column := (plan->>'doc_id_column')::name;
    text_column := (plan->>'text_column')::name;
    impact_head_size := (plan->>'impact_head_size')::int4;
    rows_total := COALESCE((plan->>'rows_total')::int8, 0);
    rows_done := COALESCE((progress->>'rows_done')::int8, 0);
    last_doc_id := COALESCE(progress->>'last_doc_id', '');
    created_at := (job_row->>'created_at')::timestamptz;

    source_sql := format(
        'SELECT %1$I::text AS doc_id, %2$I::text AS doc_text '
        'FROM %3$s '
        'WHERE %2$I IS NOT NULL '
        'AND NULLIF(%1$I::text, '''') IS NOT NULL '
        'AND %1$I::text > $1 '
        'ORDER BY %1$I::text LIMIT $2',
        doc_id_column,
        text_column,
        source_table
    );

    FOR source_row IN EXECUTE source_sql USING last_doc_id, max_rows LOOP
        encoded := ii42_model_encode_text(index_name, source_row.doc_text);

        SELECT array_agg(value::int4 ORDER BY ordinality)
        INTO atom_ids
        FROM jsonb_array_elements_text(encoded->'atoms')
            WITH ORDINALITY AS atom(value, ordinality);

        SELECT array_agg(value::real ORDER BY ordinality)
        INTO atom_impacts
        FROM jsonb_array_elements_text(encoded->'weights')
            WITH ORDINALITY AS weight(value, ordinality);

        EXECUTE format(
            'INSERT INTO %s (doc_id, atom_ids, atom_impacts) '
            'VALUES ($1, $2, $3) '
            'ON CONFLICT (doc_id) DO UPDATE SET '
            'atom_ids = EXCLUDED.atom_ids, '
            'atom_impacts = EXCLUDED.atom_impacts',
            staging_table
        )
        USING source_row.doc_id, atom_ids, atom_impacts;

        processed := processed + 1;
        rows_done := rows_done + 1;
        last_doc_id := source_row.doc_id;
    END LOOP;

    IF processed = 0 AND rows_done = 0 THEN
        SELECT ii42_model_generation_build_job_update(
            job_table,
            job_id,
            'failed',
            jsonb_build_object(
                'phase', 'failed',
                'rows_done', rows_done,
                'rows_total', rows_total,
                'last_doc_id', NULL
            ),
            'ii42 source table produced no encodable text rows',
            '{}'::jsonb
        )
        INTO job_status;
        RETURN job_status;
    END IF;

    IF rows_done >= rows_total THEN
        IF publish_when_complete THEN
            PERFORM ii42_model_generation_upsert_from_table(
                index_name,
                staging_table,
                'doc_id'::name,
                'atom_ids'::name,
                'atom_impacts'::name,
                impact_head_size,
                NULL::name,
                COALESCE(job_row->'metadata', '{}'::jsonb)
                    || jsonb_build_object(
                        'builder',
                        'ii42_model_generation_build_job_run_text_chunk',
                        'job_id',
                        job_id,
                        'build_mode',
                        'runtime_text_table_chunked',
                        'rows_encoded',
                        rows_done,
                        'rows_total',
                        rows_total,
                        'staging_table',
                        staging_table::text
                    )
            );
            next_state := 'published';
            next_phase := 'published';
        ELSE
            next_state := 'running';
            next_phase := 'encoded';
        END IF;
    ELSE
        next_state := 'running';
        next_phase := 'encoding';
    END IF;

    result := jsonb_build_object(
        'phase', next_phase,
        'rows_done', rows_done,
        'rows_total', rows_total,
        'last_doc_id', NULLIF(last_doc_id, ''),
        'processed_rows', processed,
        'duration_ms',
            extract(epoch FROM clock_timestamp() - created_at) * 1000.0
    );

    SELECT ii42_model_generation_build_job_update(
        job_table,
        job_id,
        next_state,
        result,
        NULL,
        jsonb_build_object(
            'last_chunk',
            jsonb_build_object(
                'processed_rows', processed,
                'published', next_state = 'published',
                'updated_at', clock_timestamp()
            )
        )
    )
    INTO job_status;

    RETURN job_status;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_run_text_chunk(
    regclass,
    text,
    int4,
    boolean
) IS
$ii42_comment$
Run one A190d runtime text-table generation chunk. Repeated calls resume from
the last document id, use a job-level advisory lock to avoid duplicate workers,
and optionally publish when all rows have been encoded.
$ii42_comment$;

CREATE FUNCTION ii42_model_generation_build_job_run_text_batch(
    job_table regclass,
    job_id text,
    max_rows int4 DEFAULT 1000,
    runtime_batch_size int4 DEFAULT 32,
    publish_when_complete boolean DEFAULT true,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    before_status jsonb;
    result jsonb;
    policy jsonb;
BEGIN
    IF runtime_batch_size IS NULL OR runtime_batch_size <= 0 THEN
        RAISE EXCEPTION 'ii42 runtime_batch_size must be positive';
    END IF;

    before_status := ii42_model_generation_build_job_status(job_table, job_id);
    IF before_status->>'state' NOT IN ('planned', 'running') THEN
        RETURN before_status || jsonb_build_object(
            'api_version', 'A190d',
            'batch_runner_skipped', true
        );
    END IF;

    policy := jsonb_build_object(
        'api_version', 'A190d',
        'worker', 'ii42_model_generation_build_job_run_text_batch',
        'runtime_batch_size', runtime_batch_size,
        'max_rows', max_rows,
        'publish_when_complete', publish_when_complete,
        'concurrency', jsonb_build_object(
            'job_advisory_lock', true,
            'duplicate_worker_policy', 'skip_and_report'
        ),
        'failure_policy', jsonb_build_object(
            'previous_generation_remains_active', true,
            'job_state_records_error', true
        ),
        'cleanup_policy', jsonb_build_object(
            'explicit_cleanup_function',
            'ii42_model_generation_build_job_cleanup'
        )
    );

    PERFORM ii42_model_generation_build_job_update(
        job_table,
        job_id,
        'running',
        COALESCE(before_status->'progress', '{}'::jsonb)
            || jsonb_build_object('phase', 'encoding'),
        NULL,
        jsonb_build_object('a190d_worker_policy', policy)
            || COALESCE(metadata, '{}'::jsonb)
    );

    result := ii42_model_generation_build_job_run_text_chunk(
        job_table,
        job_id,
        max_rows,
        publish_when_complete
    );

    RETURN result || jsonb_build_object(
        'api_version', 'A190d',
        'runtime_batch_size', runtime_batch_size,
        'worker_policy', policy
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_run_text_batch(
    regclass,
    text,
    int4,
    int4,
    boolean,
    jsonb
) IS
$ii42_comment$
Run one production-oriented A190d text generation worker batch. The SQL encoder
path still calls the model runtime row by row when the runtime lacks a native
batch ABI, but this wrapper records batch sizing, failure policy, cleanup policy,
and concurrency semantics in the job metadata.
$ii42_comment$;

CREATE FUNCTION ii42_model_generation_build_job_cleanup(
    job_table regclass,
    job_id text,
    drop_staging boolean DEFAULT true,
    force boolean DEFAULT false
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    job_row jsonb;
    state text;
    plan jsonb;
    metadata jsonb;
    staging_table text;
    cleanup_metadata jsonb;
    job_status jsonb;
BEGIN
    IF NULLIF(job_id, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job id must not be empty';
    END IF;

    EXECUTE format(
        'SELECT to_jsonb(job) FROM %s AS job WHERE job.job_id = $1',
        job_table
    )
    INTO job_row
    USING job_id;

    IF job_row IS NULL THEN
        RAISE EXCEPTION 'ii42 generation build job does not exist: %',
            job_id;
    END IF;

    state := job_row->>'state';
    IF state NOT IN ('published', 'failed', 'canceled')
        AND COALESCE(force, false) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 generation build job cleanup requires a finished job: %',
            state
            USING HINT = 'Pass force => true only for an intentionally abandoned job.';
    END IF;

    plan := COALESCE(job_row->'plan', '{}'::jsonb);
    metadata := COALESCE(job_row->'metadata', '{}'::jsonb);
    staging_table := NULLIF(
        COALESCE(plan->>'staging_table', metadata->>'staging_table'),
        ''
    );

    cleanup_metadata := jsonb_build_object(
        'cleanup',
        jsonb_build_object(
            'drop_staging_requested', COALESCE(drop_staging, true),
            'staging_table', staging_table,
            'cleaned_at', clock_timestamp()
        )
    );

    IF COALESCE(drop_staging, true) AND staging_table IS NOT NULL THEN
        EXECUTE format('DROP TABLE IF EXISTS %s', staging_table);
        cleanup_metadata := jsonb_set(
            cleanup_metadata,
            '{cleanup,staging_dropped}',
            'true'::jsonb,
            true
        );
    END IF;

    SELECT ii42_model_generation_build_job_update(
        job_table,
        job_id,
        state,
        COALESCE(job_row->'progress', '{}'::jsonb),
        job_row->>'error',
        cleanup_metadata
    )
    INTO job_status;

    RETURN job_status;
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_build_job_cleanup(
    regclass,
    text,
    boolean,
    boolean
) IS
$ii42_comment$
Clean up staging resources for a finished A190 generation build job. The helper
keeps cleanup explicit so operators can inspect staging tables before dropping
them.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_maintenance_contract()
RETURNS jsonb
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT jsonb_build_object(
        'api_version', 'A200f',
        'status', 'semantic_native_bridge_compaction_contract',
        'goal', 'mutable BM25+SAE index maintenance',
        'scheduler_model', jsonb_build_object(
            'uses_existing_ii42_maintenance_workers', true,
            'introduces_separate_sae_scheduler', false,
            'worker_limit_source', 'ii42.maintenance_worker_limit',
            'worker_limit_clamped_by', 'max_worker_processes',
            'timer_source', 'ii42.maintenance_timer_interval_ms'
        ),
        'consistency', jsonb_build_object(
            'single_policy_for_hybrid_index', true,
            'recommended_for_large_model_backed_indexes', 'eventual',
            'hidden_default', false,
            'manual', jsonb_build_object(
                'foreground_semantic_encode', false,
                'automatic_worker_required', false,
                'records_semantic_debt', false,
                'manual_convergence_required', true
            ),
            'eventual', jsonb_build_object(
                'foreground_semantic_encode', false,
                'automatic_worker_recommended', true,
                'records_semantic_debt', true
            ),
            'realtime', jsonb_build_object(
                'foreground_semantic_encode_required', true,
                'foreground_semantic_posting_attached', false,
                'dml_without_synchronous_posting', 'fail_fast',
                'must_not_degrade_to_bm25_only_freshness', true,
                'recommended', false
            )
        ),
        'posting_sources', jsonb_build_array(
            jsonb_build_object(
                'source_kind', 'lexical_bm25',
                'namespace_required', true
            ),
            jsonb_build_object(
                'source_kind', 'semantic_sae',
                'namespace_required', true
            )
        ),
        'segment_model', jsonb_build_object(
            'base_segment', 'immutable lexical and semantic postings',
            'delta_segment', 'append-only visible postings when available',
            'semantic_debt', 'documents pending model encoding',
            'tombstones', 'deleted or replaced document identities'
        ),
        'semantic_thresholds', jsonb_build_object(
            'semantic_maintenance_max_rows', 32,
            'auto_rebuild_semantic_pending_docs',
                'derived from lexical auto_rebuild_threshold when unset',
            'auto_rebuild_semantic_delta_bytes',
                'derived from lexical auto_rebuild_delta_bytes when unset',
            'maintenance_due_rule',
                'pending semantic debt is always eligible for convergence',
            'compaction_due_rule',
                'semantic delta pressure uses configured or derived thresholds'
        ),
        'hardening', jsonb_build_object(
            'wal_backed_overlay_and_debt_tables', true,
            'failed_encode_keeps_previous_generation_queryable', true,
            'delete_uses_tombstone_until_compaction', true,
            'vacuum_safe_overlay_contract', true,
            'base_generation_delete_clears_semantic_materialization', true,
            'base_generation_upsert_invalidates_semantic_materialization', true,
            'large_corpus_threshold_plan_available', true
        ),
        'a200_scope', jsonb_build_object(
            'adds_status_shape', true,
            'changes_write_path', true,
            'changes_query_path', true,
            'adds_sql_semantic_delta_overlay', true,
            'adds_semantic_debt_ledger', true,
            'adds_worker_facing_semantic_debt_processing', true,
            'adds_reusable_semantic_delta_generation_bridge', true,
            'adds_semantic_threshold_plan', true,
            'adds_wal_vacuum_failure_safety_checks', true,
            'adds_configured_foreground_debt_bridge', true,
            'index_am_foreground_semantic_debt_recording_attached', true,
            'index_am_foreground_semantic_debt_recording_scope',
                'eventual_insert_update_encode_debt_to_sql_ledger_deferred_native_log_mirror',
            'index_am_vacuum_semantic_delete_debt_recording_attached', true,
            'index_am_vacuum_semantic_delete_debt_recording_scope',
                'vacuum_exact_delete_debt_to_sql_ledger_deferred_native_log_mirror',
            'index_am_vacuum_semantic_delete_debt_batch_helper_attached', true,
            'index_am_vacuum_semantic_delete_debt_batch_helper',
                'ii42_model_semantic_debt_record_index_batch',
            'adds_compaction_finalizer', true,
            'adds_physical_semantic_delta', true,
            'adds_native_semantic_delta_pages', true,
            'adds_native_semantic_debt_log_pages', true,
            'native_semantic_delta_validation', true,
            'native_semantic_delta_query_path', true,
            'native_semantic_page_storage_role',
                'materialized_semantic_delta_mirror_and_debt_log',
            'native_semantic_index_am_ingestion_attached', false,
            'native_semantic_empty_tail_apply_attached', true,
            'native_semantic_append_merge_apply_attached', true,
            'native_semantic_encoded_worker_data_plane_attached', true,
            'native_semantic_encoded_worker_data_plane_scope',
                'encoded_empty_tail_and_append_merge_native_page_apply',
            'native_semantic_tail_fold_lifecycle_attached', true,
            'native_semantic_page_storage_lifecycle_complete', true,
            'lightweight_multi_delta_fold_lifecycle_complete', true,
            'native_semantic_lifecycle_execution_route',
                'sql_control_plane_to_c_spi_native_page_primitives',
            'native_semantic_debt_counter_mirror_attached', true,
            'native_semantic_debt_ingestion_attached', false
        ) || jsonb_build_object(
            'native_debt_log_batch_selection_bridge_attached', true,
            'c_spi_query_time_encoder_invocation_attached', true,
            'c_spi_query_time_encoder_failure_accounting_attached', true,
            'c_spi_native_posting_writer_bridge_attached', true,
            'embedded_index_am_query_encoder_attached', false,
            'embedded_index_am_query_encoder_blocker',
                'index_am_query_time_encoder_not_attached',
            'final_c_index_am_posting_writer_attached', false,
            'final_c_index_am_posting_writer_blocker',
                'single_call_c_index_am_posting_writer_not_attached',
            'single_call_c_index_am_tail_fold_attached', false,
            'single_call_c_index_am_tail_fold_blocker',
                'single_call_c_index_am_tail_fold_not_attached',
            'current_query_encoder_model_holder', 'shared_runtime_service',
            'backend_local_model_session_allowed_for_product_query', false,
            'remaining_native_semantic_index_am_work',
                'embedded index-AM semantic posting and encoder integration',
            'remaining_native_semantic_index_am_scope',
                jsonb_build_array(
                    'final index-AM semantic debt ownership',
                    'query-time encoder invocation inside index-AM',
                    'query-time encoder failure accounting inside index-AM',
                    'single-call C/index-AM semantic posting storage',
                    'single-call C/index-AM base/native/tombstone fold merge'
                ),
            'native_semantic_delta_default_hot_path',
                'native_only_or_explicit_reloption',
            'native_semantic_delta_hot_fallback_reloption',
                'allow_native_semantic_hot_fallback',
            'native_semantic_delta_maintenance_reloption',
                'native_semantic_delta_maintenance',
            'native_semantic_delta_maintenance_default', false,
            'native_semantic_delta_hot_default_exceptions',
                jsonb_build_array(
                    'generation_table_missing',
                    'generation_table_stale',
                    'generation_table_payload_invalid'
                )
        ),
        'next_steps', jsonb_build_array(
            'use the native debt-log batch selection surface as the worker '
                || 'input contract, then move semantic debt authority, '
                || 'encoder invocation, failure accounting, and final '
                || 'posting storage from PL/pgSQL orchestration into a '
                || 'C/index-AM ingestion path'
        )
    )
$$;

COMMENT ON FUNCTION ii42_model_mutable_maintenance_contract() IS
$ii42_comment$
Return the A200f mutable BM25+SAE maintenance contract. A200f hardens the
worker-facing SQL overlay/debt path and adds the configured foreground debt
bridge plus retired-generation compaction finalizer while preserving the single
ii42 maintenance lifecycle. A200g adds native semantic payload pages as a
validated fallback/native-only semantic source while the remaining native work
is embedded index-AM encoder invocation/failure accounting, final semantic
posting storage, and the final single-call base/native/tombstone fold.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_overlay_create_table(
    schema_name text,
    table_name text
)
RETURNS void
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    qualified_name text;
BEGIN
    IF NULLIF(schema_name, '') IS NULL
        OR NULLIF(table_name, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 mutable overlay schema and table names must not be empty';
    END IF;

    qualified_name := format('%I.%I', schema_name, table_name);

    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS %s ('
        || 'overlay_id bigserial PRIMARY KEY, '
        || 'index_oid oid NOT NULL, '
        || 'index_name text NOT NULL, '
        || 'generation_id text NOT NULL, '
        || 'doc_key text NOT NULL, '
        || 'heap_tid tid, '
        || 'base_doc_ord int4, '
        || 'operation text NOT NULL CHECK '
        || '(operation IN (''delta'', ''tombstone'')), '
        || 'atom_ids int4[], '
        || 'atom_weights real[], '
        || 'atom_sources int2[], '
        || 'metadata jsonb NOT NULL DEFAULT ''{}''::jsonb, '
        || 'created_at timestamptz NOT NULL DEFAULT now(), '
        || 'updated_at timestamptz NOT NULL DEFAULT now(), '
        || 'UNIQUE (index_oid, generation_id, doc_key))',
        qualified_name
    );
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON %s '
        || '(index_oid, generation_id, operation)',
        table_name || '_lookup_idx',
        qualified_name
    );
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON %s '
        || '(index_oid, generation_id, base_doc_ord) '
        || 'WHERE base_doc_ord IS NOT NULL',
        table_name || '_base_doc_ord_idx',
        qualified_name
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_overlay_create_table(text, text) IS
$ii42_comment$
Create the A200b SQL delta/tombstone overlay table contract. This is a
prototype relation-owned overlay for validating mutable semantic behavior
before semantic debt is stored directly in ii42 index-AM pages.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_delta_upsert(
    overlay_table regclass,
    index_name regclass,
    doc_key text,
    atom_ids int4[],
    atom_weights real[],
    doc_ctid tid DEFAULT NULL,
    atom_sources int2[] DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    base_doc_ord int4;
    row_count int8;
BEGIN
    IF NULLIF(doc_key, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 mutable delta doc_key must not be empty';
    END IF;
    IF atom_ids IS NULL OR atom_weights IS NULL THEN
        RAISE EXCEPTION
            'ii42 mutable delta atom ids and weights must not be null';
    END IF;
    IF cardinality(atom_ids) = 0 THEN
        RAISE EXCEPTION 'ii42 mutable delta must contain at least one atom';
    END IF;
    IF cardinality(atom_ids) <> cardinality(atom_weights) THEN
        RAISE EXCEPTION
            'ii42 mutable delta atom/weight length mismatch: % atoms, % weights',
            cardinality(atom_ids),
            cardinality(atom_weights);
    END IF;
    IF atom_sources IS NOT NULL
        AND cardinality(atom_sources) <> cardinality(atom_ids) THEN
        RAISE EXCEPTION
            'ii42 mutable delta atom source length mismatch: % sources, % atoms',
            cardinality(atom_sources),
            cardinality(atom_ids);
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    IF doc_key LIKE 'base_doc_ord:%' THEN
        base_doc_ord := substring(doc_key FROM '^base_doc_ord:([0-9]+)$')::int4;
    END IF;

    EXECUTE format(
        'INSERT INTO %s ('
        || 'index_oid, index_name, generation_id, doc_key, heap_tid, '
        || 'base_doc_ord, operation, atom_ids, atom_weights, atom_sources, '
        || 'metadata, updated_at'
        || ') VALUES ('
        || '$1, $2, $3, $4, $5, $6, ''delta'', $7, $8, $9, '
        || 'COALESCE($10, ''{}''::jsonb), now()'
        || ') ON CONFLICT (index_oid, generation_id, doc_key) DO UPDATE SET '
        || 'index_name = EXCLUDED.index_name, '
        || 'heap_tid = EXCLUDED.heap_tid, '
        || 'base_doc_ord = EXCLUDED.base_doc_ord, '
        || 'operation = ''delta'', '
        || 'atom_ids = EXCLUDED.atom_ids, '
        || 'atom_weights = EXCLUDED.atom_weights, '
        || 'atom_sources = EXCLUDED.atom_sources, '
        || 'metadata = EXCLUDED.metadata, '
        || 'updated_at = now()',
        overlay_table
    )
    USING
        index_name::oid,
        index_name::text,
        generation_id,
        doc_key,
        doc_ctid,
        base_doc_ord,
        atom_ids,
        atom_weights,
        atom_sources,
        metadata;
    GET DIAGNOSTICS row_count = ROW_COUNT;

    RETURN jsonb_build_object(
        'api_version', 'A200b',
        'operation', 'delta_upsert',
        'index_name', index_name::text,
        'overlay_table', overlay_table::text,
        'generation_id', generation_id,
        'doc_key', doc_key,
        'base_doc_ord', base_doc_ord,
        'rows_affected', row_count,
        'atom_count', cardinality(atom_ids)
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_delta_upsert(
    regclass,
    regclass,
    text,
    int4[],
    real[],
    tid,
    int2[],
    jsonb
) IS
$ii42_comment$
Upsert one A200b semantic delta document into the mutable overlay. This
prototype records visible semantic postings without changing foreground
index-AM DML paths.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_tombstone(
    overlay_table regclass,
    index_name regclass,
    doc_key text,
    base_doc_ord int4 DEFAULT NULL,
    doc_ctid tid DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    resolved_base_doc_ord int4 := base_doc_ord;
    row_count int8;
BEGIN
    IF NULLIF(doc_key, '') IS NULL AND base_doc_ord IS NULL THEN
        RAISE EXCEPTION
            'ii42 mutable tombstone requires doc_key or base_doc_ord';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    IF NULLIF(doc_key, '') IS NULL THEN
        doc_key := format('base_doc_ord:%s', base_doc_ord);
    END IF;
    IF resolved_base_doc_ord IS NULL AND doc_key LIKE 'base_doc_ord:%' THEN
        resolved_base_doc_ord :=
            substring(doc_key FROM '^base_doc_ord:([0-9]+)$')::int4;
    END IF;

    EXECUTE format(
        'INSERT INTO %s ('
        || 'index_oid, index_name, generation_id, doc_key, heap_tid, '
        || 'base_doc_ord, operation, metadata, updated_at'
        || ') VALUES ('
        || '$1, $2, $3, $4, $5, $6, ''tombstone'', '
        || 'COALESCE($7, ''{}''::jsonb), now()'
        || ') ON CONFLICT (index_oid, generation_id, doc_key) DO UPDATE SET '
        || 'index_name = EXCLUDED.index_name, '
        || 'heap_tid = EXCLUDED.heap_tid, '
        || 'base_doc_ord = EXCLUDED.base_doc_ord, '
        || 'operation = ''tombstone'', '
        || 'atom_ids = NULL, '
        || 'atom_weights = NULL, '
        || 'atom_sources = NULL, '
        || 'metadata = EXCLUDED.metadata, '
        || 'updated_at = now()',
        overlay_table
    )
    USING
        index_name::oid,
        index_name::text,
        generation_id,
        doc_key,
        doc_ctid,
        resolved_base_doc_ord,
        metadata;
    GET DIAGNOSTICS row_count = ROW_COUNT;

    RETURN jsonb_build_object(
        'api_version', 'A200b',
        'operation', 'tombstone',
        'index_name', index_name::text,
        'overlay_table', overlay_table::text,
        'generation_id', generation_id,
        'doc_key', doc_key,
        'base_doc_ord', resolved_base_doc_ord,
        'rows_affected', row_count
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_tombstone(
    regclass,
    regclass,
    text,
    int4,
    tid,
    jsonb
) IS
$ii42_comment$
Record one A200b tombstone in the mutable overlay. Query helpers use these
tombstones to skip base or delta documents before final top-k ranking.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_overlay_status(
    overlay_table regclass,
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    stats record;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    EXECUTE format(
        'SELECT '
        || 'count(*) FILTER (WHERE operation = ''delta'') AS delta_rows, '
        || 'count(*) FILTER (WHERE operation = ''tombstone'') '
        || 'AS tombstone_rows, '
        || 'COALESCE(sum(cardinality(atom_ids)) '
        || 'FILTER (WHERE operation = ''delta''), 0) AS delta_postings, '
        || 'COALESCE(sum(pg_column_size(atom_ids) + pg_column_size(atom_weights)) '
        || 'FILTER (WHERE operation = ''delta''), 0) AS semantic_delta_bytes, '
        || 'max(updated_at) AS latest_update '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2',
        overlay_table
    )
    INTO stats
    USING index_name::oid, generation_id;

    RETURN jsonb_build_object(
        'api_version', 'A200b',
        'index_name', index_name::text,
        'overlay_table', overlay_table::text,
        'generation_id', generation_id,
        'semantic_delta_overlay_attached', true,
        'physical_index_am_delta_attached', false,
        'native_semantic_page_storage_available', true,
        'native_semantic_page_storage_role',
            'materialized_semantic_delta_mirror_and_debt_log',
        'native_semantic_index_am_ingestion_attached', false,
        'native_semantic_empty_tail_apply_attached', true,
        'native_semantic_append_merge_apply_attached', true,
        'native_semantic_tail_fold_lifecycle_attached', true,
        'native_semantic_lifecycle_execution_route',
            'sql_overlay_to_c_spi_native_page_primitives',
        'native_semantic_ingestion_source',
            'sql_overlay_to_generation_table_then_native_mirror',
        'delta_rows', COALESCE(stats.delta_rows, 0),
        'tombstone_rows', COALESCE(stats.tombstone_rows, 0),
        'delta_postings', COALESCE(stats.delta_postings, 0),
        'semantic_delta_bytes', COALESCE(stats.semantic_delta_bytes, 0),
        'latest_update', stats.latest_update,
        'query_uses_base_plus_delta_overlay', true,
        'next_implementation_step', 'native_semantic_index_am_ingestion'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_overlay_status(regclass, regclass) IS
$ii42_comment$
Return A200b overlay counters for a model-backed ii42 index. These counters
represent the SQL overlay and the lifecycle-integrated native semantic page
mirror/apply/fold capability, not yet direct C/index-AM semantic posting
ingestion.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_semantic_delta_generation_id(
    index_name regclass
)
RETURNS text
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    RETURN format('%s.semantic_delta.%s', generation_id, index_name::oid);
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_generation_id(regclass) IS
$ii42_comment$
Return the deterministic A210 semantic delta generation id for a model-backed
index. The id keeps semantic delta payloads separate from the immutable base
generation while sharing the same generation table/cache contract.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_overlay_signature(
    overlay_table regclass,
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    stats record;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    EXECUTE format(
        'WITH rows AS ('
        || 'SELECT doc_key, heap_tid, base_doc_ord, operation, '
        || 'atom_ids, atom_weights, atom_sources, updated_at '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2'
        || ') SELECT '
        || 'count(*) FILTER (WHERE operation = ''delta'') AS delta_rows, '
        || 'count(*) FILTER (WHERE operation = ''tombstone'') '
        || 'AS tombstone_rows, '
        || 'COALESCE(sum(cardinality(atom_ids)) '
        || 'FILTER (WHERE operation = ''delta''), 0) AS delta_postings, '
        || 'COALESCE(sum(pg_column_size(atom_ids) '
        || '+ pg_column_size(atom_weights)) '
        || 'FILTER (WHERE operation = ''delta''), 0) '
        || 'AS semantic_delta_bytes, '
        || 'max(updated_at) AS latest_update, '
        || 'md5(COALESCE(string_agg('
        || 'concat_ws(''|'', doc_key, operation, '
        || 'COALESCE(heap_tid::text, ''''), '
        || 'COALESCE(base_doc_ord::text, ''''), '
        || 'COALESCE(atom_ids::text, ''''), '
        || 'COALESCE(atom_weights::text, ''''), '
        || 'COALESCE(atom_sources::text, '''')), '
        || 'E''\n'' ORDER BY doc_key, operation), '''')) AS row_signature '
        || 'FROM rows',
        overlay_table
    )
    INTO stats
    USING index_name::oid, generation_id;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'index_oid', index_name::oid,
        'index_name', index_name::text,
        'overlay_table', overlay_table::text,
        'base_generation_id', generation_id,
        'delta_generation_id',
            ii42_model_mutable_semantic_delta_generation_id(index_name),
        'delta_rows', COALESCE(stats.delta_rows, 0),
        'tombstone_rows', COALESCE(stats.tombstone_rows, 0),
        'delta_postings', COALESCE(stats.delta_postings, 0),
        'semantic_delta_bytes', COALESCE(stats.semantic_delta_bytes, 0),
        'latest_update', stats.latest_update,
        'row_signature', COALESCE(stats.row_signature, md5(''))
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_overlay_signature(regclass, regclass) IS
$ii42_comment$
Return the A210 semantic overlay identity used to decide whether a published
semantic delta generation still matches the SQL overlay. This is the SQL
bridge before semantic delta payloads move into native index-AM pages.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_semantic_delta_publish(
    index_name regclass,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    generation_table regclass;
    generation_id text;
    delta_generation_id text;
    effective_head_size int4;
    overlay_signature jsonb;
    delta_rows int8;
    generation bytea;
    deleted_old boolean := false;
    shared_resident_holder_available boolean := false;
    shared_resident_published boolean := false;
    publish_metadata jsonb;
    native_semantic_status text;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_overlay_table option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_table option',
            index_name;
    END IF;

    overlay_table := (options->>'semantic_overlay_table')::regclass;
    generation_table := (options->>'generation_table')::regclass;
    generation_id := options->>'generation_id';
    delta_generation_id :=
        ii42_model_mutable_semantic_delta_generation_id(index_name);
    effective_head_size := COALESCE(impact_head_size, 128);
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION 'ii42 semantic delta impact_head_size must be positive';
    END IF;

    overlay_signature := ii42_model_mutable_overlay_signature(
        overlay_table,
        index_name
    );
    delta_rows := (overlay_signature->>'delta_rows')::int8;

    IF delta_rows = 0 THEN
        deleted_old := ii42_sae_generation_delete(
            generation_table,
            delta_generation_id
        );
        native_semantic_status :=
            ii42_index_native_semantic_delta_clear(index_name);
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish',
            'published', false,
            'reason', 'no_semantic_delta_rows',
            'deleted_old_generation', deleted_old,
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'overlay_signature', overlay_signature,
            'native_semantic_status', native_semantic_status
        );
    END IF;

    DROP TABLE IF EXISTS pg_temp.ii42_mutable_delta_publish_docs;
    CREATE TEMP TABLE ii42_mutable_delta_publish_docs (
        doc_key text PRIMARY KEY,
        atom_ids int4[] NOT NULL,
        atom_weights real[] NOT NULL,
        atom_sources int2[] NOT NULL
    ) ON COMMIT DROP;

    EXECUTE format(
        'INSERT INTO pg_temp.ii42_mutable_delta_publish_docs ('
        || 'doc_key, atom_ids, atom_weights, atom_sources'
        || ') SELECT doc_key, atom_ids, atom_weights, '
        || 'COALESCE(atom_sources, '
        || 'array_fill(0::int2, ARRAY[cardinality(atom_ids)])) '
        || 'FROM %s AS delta '
        || 'WHERE index_oid = $1 '
        || 'AND generation_id = $2 '
        || 'AND operation = ''delta'' '
        || 'AND atom_ids IS NOT NULL '
        || 'AND atom_weights IS NOT NULL '
        || 'AND NOT EXISTS ('
        || 'SELECT 1 FROM %s AS tomb '
        || 'WHERE tomb.index_oid = delta.index_oid '
        || 'AND tomb.generation_id = delta.generation_id '
        || 'AND tomb.operation = ''tombstone'' '
        || 'AND tomb.doc_key = delta.doc_key)',
        overlay_table,
        overlay_table
    )
    USING index_name::oid, generation_id;
    GET DIAGNOSTICS delta_rows = ROW_COUNT;

    IF delta_rows = 0 THEN
        deleted_old := ii42_sae_generation_delete(
            generation_table,
            delta_generation_id
        );
        native_semantic_status :=
            ii42_index_native_semantic_delta_clear(index_name);
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish',
            'published', false,
            'reason', 'all_delta_rows_tombstoned',
            'deleted_old_generation', deleted_old,
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'overlay_signature', overlay_signature,
            'native_semantic_status', native_semantic_status
        );
    END IF;

    generation := ii42_evidence_atom_build_compact_generation_from_table(
        'pg_temp.ii42_mutable_delta_publish_docs'::regclass,
        'doc_key'::name,
        'atom_ids'::name,
        'atom_weights'::name,
        effective_head_size,
        'atom_sources'::name
    );
    publish_metadata := jsonb_build_object(
        'role', 'semantic_delta',
        'api_version', 'A210',
        'builder', 'ii42_evidence_atom_build_compact_generation_from_table',
        'payload_format', 'EATMH002',
        'compact_payload', true,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'generation_table', generation_table::text,
        'base_generation_id', generation_id,
        'delta_generation_id', delta_generation_id,
        'impact_head_size', effective_head_size,
        'generation_bytes', octet_length(generation),
        'native_bundle_format', 'II42NSB1',
        'overlay_signature', overlay_signature
    );

    PERFORM ii42_sae_generation_upsert(
        generation_table,
        delta_generation_id,
        generation,
        publish_metadata
    );
    native_semantic_status := ii42_index_native_semantic_delta_store(
        index_name,
        ii42_native_semantic_delta_bundle(generation, publish_metadata),
        CASE
            WHEN delta_rows > 2147483647 THEN 2147483647
            ELSE delta_rows::int4
        END
    );
    shared_resident_holder_available := ii42_sae_shared_resident_available();
    IF shared_resident_holder_available
        AND ii42_index_shared_preload_resident(index_name) THEN
        shared_resident_published := ii42_sae_generation_publish_shared(
            generation_table,
            delta_generation_id,
            'evidence_atom'
        );
    END IF;
    publish_metadata := publish_metadata || jsonb_build_object(
        'shared_resident_holder_available',
            shared_resident_holder_available,
        'shared_resident_publish_attempted',
            shared_resident_holder_available
            AND ii42_index_shared_preload_resident(index_name),
        'shared_resident_published', shared_resident_published,
        'query_prefers_materialized_semantic_delta',
            shared_resident_published
            OR NOT shared_resident_holder_available
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_delta_publish',
        'published', true,
        'shared_resident_published', shared_resident_published,
        'reason', 'semantic_delta_generation_published',
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'base_generation_id', generation_id,
        'delta_generation_id', delta_generation_id,
        'delta_rows', delta_rows,
        'generation_bytes', octet_length(generation),
        'overlay_signature', overlay_signature,
        'native_semantic_status', native_semantic_status,
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_publish(
    regclass,
    int4
) IS
$ii42_comment$
Materialize the current A200 SQL semantic overlay into a reusable A210 semantic
delta generation and mirror the compact bytes into A200g native semantic pages.
Foreground mutable queries still attach the generation by id until the native
query/fold integration replaces the bridge.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_semantic_delta_publish_native(
    index_name regclass,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    generation_table regclass;
    generation_id text;
    delta_generation_id text;
    effective_head_size int4;
    overlay_signature jsonb;
    delta_rows int8;
    generation bytea;
    deleted_old boolean := false;
    publish_metadata jsonb;
    native_semantic_status text;
    native_doc_map jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_overlay_table option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_table option',
            index_name;
    END IF;

    overlay_table := (options->>'semantic_overlay_table')::regclass;
    generation_table := (options->>'generation_table')::regclass;
    generation_id := options->>'generation_id';
    delta_generation_id :=
        ii42_model_mutable_semantic_delta_generation_id(index_name);
    effective_head_size := COALESCE(impact_head_size, 128);
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION 'ii42 semantic delta impact_head_size must be positive';
    END IF;

    overlay_signature := ii42_model_mutable_overlay_signature(
        overlay_table,
        index_name
    );
    delta_rows := (overlay_signature->>'delta_rows')::int8;

    IF delta_rows = 0 THEN
        deleted_old := ii42_sae_generation_delete(
            generation_table,
            delta_generation_id
        );
        native_semantic_status :=
            ii42_index_native_semantic_delta_clear(index_name);
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish_native',
            'published', false,
            'reason', 'no_semantic_delta_rows',
            'deleted_old_generation', deleted_old,
            'native_only_materialization', true,
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'overlay_signature', overlay_signature,
            'native_semantic_status', native_semantic_status
        );
    END IF;

    DROP TABLE IF EXISTS pg_temp.ii42_mutable_delta_publish_docs;
    CREATE TEMP TABLE ii42_mutable_delta_publish_docs (
        doc_key text PRIMARY KEY,
        heap_tid tid,
        base_doc_ord int4,
        atom_ids int4[] NOT NULL,
        atom_weights real[] NOT NULL,
        atom_sources int2[] NOT NULL
    ) ON COMMIT DROP;

    EXECUTE format(
        'INSERT INTO pg_temp.ii42_mutable_delta_publish_docs ('
        || 'doc_key, heap_tid, base_doc_ord, '
        || 'atom_ids, atom_weights, atom_sources'
        || ') SELECT doc_key, heap_tid, base_doc_ord, '
        || 'atom_ids, atom_weights, '
        || 'COALESCE(atom_sources, '
        || 'array_fill(0::int2, ARRAY[cardinality(atom_ids)])) '
        || 'FROM %s AS delta '
        || 'WHERE index_oid = $1 '
        || 'AND generation_id = $2 '
        || 'AND operation = ''delta'' '
        || 'AND atom_ids IS NOT NULL '
        || 'AND atom_weights IS NOT NULL '
        || 'AND NOT EXISTS ('
        || 'SELECT 1 FROM %s AS tomb '
        || 'WHERE tomb.index_oid = delta.index_oid '
        || 'AND tomb.generation_id = delta.generation_id '
        || 'AND tomb.operation = ''tombstone'' '
        || 'AND tomb.doc_key = delta.doc_key)',
        overlay_table,
        overlay_table
    )
    USING index_name::oid, generation_id;
    GET DIAGNOSTICS delta_rows = ROW_COUNT;

    IF delta_rows = 0 THEN
        deleted_old := ii42_sae_generation_delete(
            generation_table,
            delta_generation_id
        );
        native_semantic_status :=
            ii42_index_native_semantic_delta_clear(index_name);
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish_native',
            'published', false,
            'reason', 'all_delta_rows_tombstoned',
            'deleted_old_generation', deleted_old,
            'native_only_materialization', true,
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'overlay_signature', overlay_signature,
            'native_semantic_status', native_semantic_status
        );
    END IF;

    generation := ii42_evidence_atom_build_compact_generation_from_table(
        'pg_temp.ii42_mutable_delta_publish_docs'::regclass,
        'doc_key'::name,
        'atom_ids'::name,
        'atom_weights'::name,
        effective_head_size,
        'atom_sources'::name
    );
    SELECT
        COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'doc_ord', doc_map.doc_ord,
                    'doc_key', doc_map.doc_key,
                    'heap_tid', doc_map.heap_tid,
                    'base_doc_ord', doc_map.base_doc_ord,
                    'source_kind', 'sql_overlay_native_fallback'
                )
                ORDER BY doc_map.doc_ord
            ),
            '[]'::jsonb
        ),
        count(*)::int4
    INTO native_doc_map, native_doc_map_records
    FROM (
        SELECT
            (
                row_number() OVER (ORDER BY doc_key) - 1
            )::int4 AS doc_ord,
            doc_key,
            heap_tid,
            base_doc_ord
        FROM pg_temp.ii42_mutable_delta_publish_docs
    ) AS doc_map;

    publish_metadata := jsonb_build_object(
        'role', 'semantic_delta',
        'api_version', 'A210',
        'builder', 'ii42_evidence_atom_build_compact_generation_from_table',
        'payload_format', 'EATMH002',
        'compact_payload', true,
        'materialization_source', 'native_semantic_delta_pages',
        'native_only_materialization', true,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'generation_table', generation_table::text,
        'base_generation_id', generation_id,
        'delta_generation_id', delta_generation_id,
        'impact_head_size', effective_head_size,
        'generation_bytes', octet_length(generation),
        'native_bundle_format', 'II42NSB1',
        'native_doc_map_format', 'A210.doc_ord_doc_key_heap_tid_v1',
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map,
        'overlay_signature', overlay_signature
    );

    native_semantic_status := ii42_index_native_semantic_delta_store(
        index_name,
        ii42_native_semantic_delta_bundle(generation, publish_metadata),
        CASE
            WHEN delta_rows > 2147483647 THEN 2147483647
            ELSE delta_rows::int4
        END
    );
    deleted_old := ii42_sae_generation_delete(
        generation_table,
        delta_generation_id
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_delta_publish_native',
        'published', true,
        'native_only_materialization', true,
        'generation_table_generation_deleted', deleted_old,
        'reason', 'native_semantic_delta_published',
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'base_generation_id', generation_id,
        'delta_generation_id', delta_generation_id,
        'delta_rows', delta_rows,
        'generation_bytes', octet_length(generation),
        'native_doc_map_records', native_doc_map_records,
        'overlay_signature', overlay_signature,
        'native_semantic_status', native_semantic_status,
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_publish_native(
    regclass,
    int4
) IS
$ii42_comment$
Materialize the current A200 SQL semantic overlay directly into native semantic
delta pages and remove the reusable generation-table semantic delta row. This is
the A210 native-first materialization slice: it proves native pages can be the
current semantic-delta source before direct native semantic debt ingestion lands.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_semantic_delta_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    generation_table regclass;
    generation_id text;
    delta_generation_id text;
    overlay_signature jsonb;
    overlay_tombstone_rows int8 := 0;
    delta_metadata jsonb;
    delta_generation bytea;
    native_delta_metadata jsonb := '{}'::jsonb;
    generation_bytes int8;
    materialized_exists boolean := false;
    materialized_current boolean := false;
    generation_table_materialized_exists boolean := false;
    generation_table_materialized_current boolean := false;
    generation_table_payload_validation text;
    generation_table_payload_valid boolean := false;
    generation_table_payload_error text;
    native_materialized_exists boolean := false;
    native_materialized_current boolean := false;
    shared_preload_resident boolean := false;
    shared_resident_holder_available boolean := false;
    shared_resident_current boolean := false;
    overlay_delta_rows int8 := 0;
    overlay_signature_complete boolean := false;
    foreground_query_semantic_delta_complete boolean := false;
    foreground_query_offloads_semantic_delta boolean := false;
    foreground_avoids_backend_local_semantic_delta_rebuild boolean := true;
    allow_native_semantic_hot_fallback boolean := false;
    native_semantic_status text;
    native_semantic_validation text;
    native_semantic_tail_status text;
    native_semantic_delta_present boolean := false;
    native_semantic_page_valid boolean := false;
    native_semantic_delta_valid boolean := false;
    native_semantic_bundle_valid boolean := true;
    native_semantic_bundle_error text;
    native_semantic_payload_validation text;
    native_semantic_payload_valid boolean := true;
    native_semantic_payload_sha256 text;
    native_semantic_expected_payload_sha256 text;
    native_semantic_payload_checksum_valid boolean := true;
    native_semantic_delta_repair_due boolean := false;
    native_semantic_delta_clear_due boolean := false;
    native_semantic_delta_query_eligible boolean := false;
    native_doc_map jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    native_doc_map_ready boolean := false;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_records int4 := 0;
    native_tombstones_ready boolean := false;
    native_tombstone_status text;
    native_tombstone_validation text;
    native_tombstone_segment_present boolean := false;
    native_tombstone_segment_valid boolean := false;
    native_tombstone_bytes bytea;
    native_tombstone_source text := 'metadata';
    native_direct_materialized_current boolean := false;
    foreground_semantic_delta_query_source text;
    native_delta_bytes bytea;
    native_delta_payload bytea;
    consistency_policy text := 'realtime';
    realtime_semantic_delta_ready boolean := true;
    realtime_semantic_delta_blocker text := 'none';
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL
        OR NULLIF(options->>'generation_table', '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'index_name', index_name::text,
            'semantic_delta_generation_available', false,
            'materialized_generation_exists', false,
            'materialized_generation_current', false,
            'reason', 'semantic_overlay_or_generation_table_unconfigured'
        );
    END IF;

    overlay_table := (options->>'semantic_overlay_table')::regclass;
    generation_table := (options->>'generation_table')::regclass;
    generation_id := options->>'generation_id';
    consistency_policy := COALESCE(options->>'consistency', 'realtime');
    allow_native_semantic_hot_fallback := COALESCE(
        (options->>'allow_native_semantic_hot_fallback')::boolean,
        false
    );
    delta_generation_id :=
        ii42_model_mutable_semantic_delta_generation_id(index_name);

    EXECUTE format(
        'SELECT '
        || 'count(*) FILTER (WHERE operation = ''delta'') AS delta_rows, '
        || 'count(*) FILTER (WHERE operation = ''tombstone'') '
        || 'AS tombstone_rows '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2',
        overlay_table
    )
    INTO overlay_delta_rows, overlay_tombstone_rows
    USING index_name::oid, generation_id;
    overlay_delta_rows := COALESCE(overlay_delta_rows, 0);
    overlay_tombstone_rows := COALESCE(overlay_tombstone_rows, 0);

    EXECUTE format(
        'SELECT metadata, generation, '
        || 'CASE '
        || 'WHEN metadata->>''generation_bytes'' ~ ''^[0-9]+$'' '
        || 'THEN (metadata->>''generation_bytes'')::int8 '
        || 'ELSE 0::int8 '
        || 'END '
        || 'FROM %s WHERE generation_id = $1',
        generation_table
    )
    INTO delta_metadata, delta_generation, generation_bytes
    USING delta_generation_id;

    native_semantic_status :=
        ii42_index_native_semantic_delta_status(index_name);
    native_semantic_validation :=
        ii42_index_native_semantic_delta_validate(index_name);
    native_semantic_tail_status :=
        ii42_index_native_semantic_tail_status(index_name);
    native_semantic_delta_present :=
        native_semantic_status LIKE '%present=true%';
    native_semantic_page_valid :=
        native_semantic_validation LIKE '%valid=true%';
    native_semantic_delta_valid := native_semantic_page_valid;
    IF native_semantic_delta_present AND native_semantic_page_valid THEN
        native_semantic_payload_valid := false;
        BEGIN
            native_delta_bytes := ii42_index_native_semantic_delta_load(
                index_name
            );
            native_delta_metadata :=
                ii42_native_semantic_delta_metadata(native_delta_bytes);
            native_delta_payload :=
                ii42_native_semantic_delta_payload(native_delta_bytes);
            native_semantic_payload_validation :=
                ii42_evidence_atom_validate(native_delta_payload);
            native_semantic_payload_valid :=
                native_semantic_payload_validation LIKE '%valid=true%';
            native_semantic_expected_payload_sha256 :=
                native_delta_metadata->>'native_payload_sha256';
            native_semantic_payload_sha256 :=
                ii42_bytea_sha256(native_delta_payload);
            native_doc_map :=
                COALESCE(native_delta_metadata->'native_doc_map', '[]'::jsonb);
            IF jsonb_typeof(native_doc_map) = 'array' THEN
                native_doc_map_records := jsonb_array_length(native_doc_map);
                native_doc_map_ready :=
                    COALESCE(
                        native_delta_metadata->>'native_doc_map_format',
                        ''
                    ) = 'A210.doc_ord_doc_key_heap_tid_v1'
                    AND (
                        native_doc_map_records > 0
                        OR COALESCE(
                            (
                                native_delta_metadata
                                ->>'native_tombstone_only_tail'
                            )::boolean,
                            false
                        )
                    );
            ELSE
                native_doc_map := '[]'::jsonb;
                native_doc_map_records := 0;
                native_doc_map_ready := false;
            END IF;
            native_tombstone_status :=
                ii42_index_native_semantic_tombstone_status(index_name);
            native_tombstone_validation :=
                ii42_index_native_semantic_tombstone_validate(index_name);
            native_tombstone_segment_present :=
                native_tombstone_status LIKE '%present=true%';
            native_tombstone_segment_valid :=
                native_tombstone_validation LIKE '%valid=true%';
            IF native_tombstone_segment_present THEN
                native_tombstone_source := 'native_tombstone_pages';
                native_tombstones_ready := false;
                IF native_tombstone_segment_valid THEN
                    BEGIN
                        native_tombstone_bytes :=
                            ii42_index_native_semantic_tombstone_load(
                                index_name
                            );
                        native_tombstones :=
                            convert_from(native_tombstone_bytes, 'UTF8')::jsonb;
                        native_tombstones_ready :=
                            jsonb_typeof(native_tombstones) = 'array';
                    EXCEPTION WHEN others THEN
                        native_tombstones := '[]'::jsonb;
                        native_tombstones_ready := false;
                    END;
                END IF;
            ELSE
                native_tombstone_source := 'metadata';
                native_tombstones :=
                    COALESCE(
                        native_delta_metadata->'native_tombstones',
                        '[]'::jsonb
                    );
                IF jsonb_typeof(native_tombstones) = 'array' THEN
                    native_tombstone_records :=
                        jsonb_array_length(native_tombstones);
                    native_tombstones_ready :=
                        native_tombstone_records = 0
                        OR COALESCE(
                            native_delta_metadata->>'native_tombstone_format',
                            ''
                        ) = 'A210.doc_key_heap_tid_base_doc_ord_v1';
                ELSE
                    native_tombstones := '[]'::jsonb;
                    native_tombstone_records := 0;
                    native_tombstones_ready := false;
                END IF;
            END IF;
            IF native_tombstones_ready
                AND jsonb_typeof(native_tombstones) = 'array' THEN
                native_tombstone_records := jsonb_array_length(native_tombstones);
            ELSE
                native_tombstone_records := 0;
            END IF;
            native_semantic_payload_checksum_valid :=
                native_semantic_expected_payload_sha256 IS NOT NULL
                AND native_semantic_expected_payload_sha256 =
                    native_semantic_payload_sha256;
            native_semantic_delta_valid :=
                native_semantic_delta_valid
                AND native_semantic_payload_valid
                AND native_semantic_payload_checksum_valid
                AND native_tombstones_ready;
        EXCEPTION WHEN others THEN
            native_semantic_bundle_valid := false;
            native_semantic_bundle_error := SQLERRM;
            native_semantic_delta_valid := false;
            native_semantic_payload_valid := false;
            native_semantic_payload_checksum_valid := false;
            native_delta_metadata := '{}'::jsonb;
        END;
    END IF;

    generation_table_materialized_exists := delta_metadata IS NOT NULL;
    IF generation_table_materialized_exists THEN
        BEGIN
            generation_table_payload_validation :=
                ii42_evidence_atom_validate(delta_generation);
            generation_table_payload_valid :=
                generation_table_payload_validation LIKE '%valid=true%';
        EXCEPTION WHEN others THEN
            generation_table_payload_validation := NULL;
            generation_table_payload_valid := false;
            generation_table_payload_error := SQLERRM;
        END;
    END IF;
    native_materialized_exists :=
        COALESCE(native_delta_metadata->>'role', '') = 'semantic_delta';
    materialized_exists :=
        generation_table_materialized_exists OR native_materialized_exists;
    IF materialized_exists AND overlay_delta_rows > 0 THEN
        /*
         * The full overlay signature serializes atom arrays. Status callers
         * only need that cost when a generation-table row or native semantic
         * bundle may be current and needs an exact identity comparison.
         */
        overlay_signature := ii42_model_mutable_overlay_signature(
            overlay_table,
            index_name
        );
        overlay_signature_complete := true;
    ELSE
        overlay_signature := jsonb_build_object(
            'api_version', 'A210',
            'index_oid', index_name::oid,
            'index_name', index_name::text,
            'overlay_table', overlay_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'delta_rows', overlay_delta_rows,
            'tombstone_rows', overlay_tombstone_rows,
            'signature_complete', false,
            'signature_skipped_reason',
                CASE
                    WHEN overlay_delta_rows = 0 THEN 'no_delta_rows'
                    ELSE 'no_materialized_generation'
                END
        );
    END IF;
    generation_table_materialized_current :=
        generation_table_materialized_exists
        AND generation_table_payload_valid
        AND overlay_signature_complete
        AND delta_metadata->>'role' = 'semantic_delta'
        AND delta_metadata->>'base_generation_id' = generation_id
        AND delta_metadata->'overlay_signature' = overlay_signature;
    native_direct_materialized_current :=
        native_semantic_delta_valid
        AND native_materialized_exists
        AND native_delta_metadata->>'base_generation_id' = generation_id
        AND native_doc_map_ready
        AND COALESCE(
            native_delta_metadata->>'materialization_source',
            ''
        ) IN (
            'native_semantic_ingestion_payload_plan',
            'native_semantic_ingestion_encoded_records'
        );
    native_materialized_current :=
        native_semantic_delta_valid
        AND native_materialized_exists
        AND native_delta_metadata->>'base_generation_id' = generation_id
        AND (
            native_direct_materialized_current
            OR (
                overlay_delta_rows > 0
                AND overlay_signature_complete
                AND native_delta_metadata->'overlay_signature'
                    = overlay_signature
            )
        );
    materialized_current :=
        generation_table_materialized_current OR native_materialized_current;
    realtime_semantic_delta_ready :=
        consistency_policy IS DISTINCT FROM 'realtime'
        OR overlay_delta_rows = 0
        OR materialized_current;
    realtime_semantic_delta_blocker := CASE
        WHEN consistency_policy IS DISTINCT FROM 'realtime' THEN 'none'
        WHEN overlay_delta_rows = 0 THEN 'none'
        WHEN materialized_current THEN 'none'
        ELSE 'semantic_delta_generation_not_materialized_for_realtime'
    END;
    shared_preload_resident := ii42_index_shared_preload_resident(index_name);
    shared_resident_holder_available := ii42_sae_shared_resident_available();
    IF generation_table_materialized_current THEN
        shared_resident_current := ii42_sae_generation_shared_resident(
            generation_table,
            delta_generation_id,
            'evidence_atom'
        );
    END IF;
    native_semantic_delta_repair_due :=
        overlay_delta_rows > 0
        AND generation_table_materialized_current
        AND (
            NOT native_semantic_delta_present
            OR NOT native_semantic_delta_valid
        );
    native_semantic_delta_clear_due :=
        overlay_delta_rows = 0
        AND native_semantic_delta_present
        AND NOT native_direct_materialized_current;
    native_semantic_delta_query_eligible :=
        materialized_current
        AND native_semantic_delta_present
        AND native_semantic_delta_valid
        AND (
            NOT shared_preload_resident
            OR NOT shared_resident_holder_available
            OR NOT generation_table_materialized_current
            OR allow_native_semantic_hot_fallback
        );
    foreground_query_semantic_delta_complete :=
        overlay_delta_rows = 0
        OR (
            materialized_current
            AND (
                NOT shared_preload_resident
                OR NOT shared_resident_holder_available
                OR shared_resident_current
                OR native_semantic_delta_query_eligible
            )
        );
    foreground_query_offloads_semantic_delta :=
        overlay_delta_rows > 0
        AND shared_preload_resident
        AND (
            NOT materialized_current
            OR (
                shared_resident_holder_available
                AND NOT shared_resident_current
                AND NOT native_semantic_delta_query_eligible
            )
        );
    foreground_avoids_backend_local_semantic_delta_rebuild :=
        overlay_delta_rows = 0
        OR shared_resident_current
        OR native_semantic_delta_query_eligible
        OR foreground_query_offloads_semantic_delta;
    foreground_semantic_delta_query_source := CASE
        WHEN native_semantic_delta_query_eligible THEN
            'native_semantic_delta_pages'
        WHEN overlay_delta_rows = 0 THEN
            'base_only_no_semantic_delta'
        WHEN materialized_current
            AND shared_preload_resident
            AND shared_resident_holder_available
            AND shared_resident_current THEN
            'shared_resident_semantic_delta'
        WHEN materialized_current AND NOT shared_preload_resident THEN
            'generation_table_semantic_delta'
        WHEN NOT materialized_current AND NOT shared_preload_resident THEN
            'local_build_and_worker_wakeup'
        WHEN foreground_query_offloads_semantic_delta THEN
            'base_eventual_worker_wakeup'
        ELSE
            'base_only_semantic_delta_unavailable'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
        'semantic_delta_generation_available', true,
        'materialized_generation_exists', materialized_exists,
        'materialized_generation_current', materialized_current,
        'generation_table_materialized_exists',
            generation_table_materialized_exists,
        'generation_table_materialized_current',
            generation_table_materialized_current,
        'native_materialized_exists', native_materialized_exists,
        'native_materialized_current', native_materialized_current,
        'native_direct_materialized_current',
            native_direct_materialized_current,
        'native_doc_map_ready', native_doc_map_ready,
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map_format',
            native_delta_metadata->>'native_doc_map_format',
        'native_tombstone_records', native_tombstone_records,
        'native_tombstone_format',
            CASE
                WHEN native_tombstone_source = 'native_tombstone_pages'
                    THEN 'A210.doc_key_heap_tid_base_doc_ord_v1'
                ELSE native_delta_metadata->>'native_tombstone_format'
            END,
        'native_tombstones_ready', native_tombstones_ready,
        'native_tombstone_source', native_tombstone_source,
        'native_tombstone_status', native_tombstone_status,
        'native_tombstone_validation', native_tombstone_validation,
        'native_tombstone_segment_present', native_tombstone_segment_present,
        'native_tombstone_segment_valid', native_tombstone_segment_valid,
        'native_semantic_tail_status', native_semantic_tail_status,
        'native_materialization_source',
            native_delta_metadata->>'materialization_source'
    )
    || jsonb_build_object(
        'shared_preload_resident', shared_preload_resident,
        'consistency_policy', consistency_policy,
        'realtime_requires_materialized_semantic_delta',
            consistency_policy = 'realtime',
        'realtime_semantic_delta_ready', realtime_semantic_delta_ready,
        'realtime_semantic_delta_blocker', realtime_semantic_delta_blocker,
        'shared_resident_available', shared_resident_holder_available,
        'shared_resident_holder_available',
            shared_resident_holder_available,
        'shared_resident_current', shared_resident_current,
        'shared_resident_publish_due',
            generation_table_materialized_current
            AND shared_preload_resident
            AND shared_resident_holder_available
            AND NOT shared_resident_current,
        'needs_publish',
            ((overlay_signature->>'delta_rows')::int8 > 0)
            AND (
                NOT materialized_current
                OR native_semantic_delta_repair_due
            ),
        'safe_to_delete_materialized_delta',
            ((overlay_signature->>'delta_rows')::int8 = 0)
            AND (
                materialized_exists
                OR native_semantic_delta_clear_due
            ),
        'generation_bytes', COALESCE(generation_bytes, 0),
        'native_generation_bytes',
            COALESCE((native_delta_metadata->>'generation_bytes')::int8, 0),
        'payload_format', COALESCE(
            delta_metadata->>'payload_format',
            native_delta_metadata->>'payload_format',
            'unknown'
        ),
        'compact_payload', COALESCE(
            (delta_metadata->>'compact_payload')::boolean,
            (native_delta_metadata->>'compact_payload')::boolean,
            false
        ),
        'overlay_signature', overlay_signature,
        'overlay_signature_complete', overlay_signature_complete,
        'generation_metadata', COALESCE(delta_metadata, '{}'::jsonb),
        'native_semantic_metadata', native_delta_metadata,
        'native_semantic_status', native_semantic_status,
        'native_semantic_validation', native_semantic_validation,
        'native_semantic_delta_present', native_semantic_delta_present,
        'native_semantic_page_valid', native_semantic_page_valid,
        'native_semantic_delta_valid', native_semantic_delta_valid,
        'native_semantic_bundle_valid', native_semantic_bundle_valid,
        'native_semantic_bundle_error', native_semantic_bundle_error,
        'native_semantic_payload_valid', native_semantic_payload_valid,
        'native_semantic_payload_validation',
            native_semantic_payload_validation,
        'native_semantic_delta_repair_due',
            native_semantic_delta_repair_due,
        'native_semantic_delta_clear_due',
            native_semantic_delta_clear_due,
        'native_semantic_delta_query_eligible',
            native_semantic_delta_query_eligible,
        'allow_native_semantic_hot_fallback',
            allow_native_semantic_hot_fallback,
        'foreground_semantic_delta_query_source',
            foreground_semantic_delta_query_source,
        'foreground_uses_native_semantic_delta',
            foreground_semantic_delta_query_source =
                'native_semantic_delta_pages',
        'foreground_query_semantic_delta_complete',
            foreground_query_semantic_delta_complete,
        'foreground_query_offloads_semantic_delta',
            foreground_query_offloads_semantic_delta,
        'foreground_avoids_backend_local_semantic_delta_rebuild',
            foreground_avoids_backend_local_semantic_delta_rebuild,
        'query_prefers_materialized_semantic_delta',
            materialized_current
            AND (
                NOT shared_resident_holder_available
                OR shared_resident_current
                OR native_semantic_delta_query_eligible
            ),
        'foreground_query_offloads_until_shared_resident',
            generation_table_materialized_current
            AND shared_preload_resident
            AND shared_resident_holder_available
            AND NOT shared_resident_current,
        'fallback_local_build_possible',
            NOT materialized_current
    )
    || jsonb_build_object(
        'generation_table_payload_valid',
            generation_table_payload_valid,
        'generation_table_payload_validation',
            generation_table_payload_validation,
        'generation_table_payload_error',
            generation_table_payload_error,
        'native_semantic_payload_sha256',
            native_semantic_payload_sha256,
        'native_semantic_expected_payload_sha256',
            native_semantic_expected_payload_sha256,
        'native_semantic_payload_checksum_valid',
            native_semantic_payload_checksum_valid
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_status(regclass) IS
$ii42_comment$
Report whether the A210 reusable semantic delta generation exists and still
matches the current SQL overlay signature. Operators and maintenance workers
use this to decide whether to publish/delete or republish a materialized
semantic delta. When a shared resident holder is available,
`query_prefers_materialized_semantic_delta` only becomes true after the current
semantic delta is resident too; otherwise shared-preload foreground queries
prefer base eventual reads plus worker wakeup over backend-local payload
parsing. A200g also mirrors published compact semantic deltas into native index
pages and exposes low-level native page counters plus the effective foreground
semantic delta query source. Native pages must pass metapage/page-header
validation before status marks them query-eligible. Generation-table semantic
payloads must also parse as evidence-atom payloads before they count as current,
so a metadata-current but corrupt bridge row can no longer suppress a valid
native mirror. The status path is counts-first: it computes the full atom-array
overlay signature only when an existing materialized generation needs an exact
currentness comparison.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_realtime_readiness(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    consistency_policy text := 'realtime';
    semantic_bridge_configured boolean := false;
    semantic_delta_configured boolean := false;
    semantic_debt_table regclass;
    semantic_debt_status jsonb;
    semantic_delta_status jsonb;
    semantic_debt_error text;
    semantic_delta_error text;
    semantic_delta_status_read boolean := false;
    semantic_delta_status_skipped_reason text;
    semantic_pending_rows int8 := 0;
    realtime_ready boolean := true;
    realtime_blocker text := 'none';
BEGIN
    options := ii42_index_model_options(index_name);
    consistency_policy := COALESCE(options->>'consistency', 'realtime');
    semantic_bridge_configured :=
        NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL
        OR NULLIF(options->>'semantic_debt_table', '') IS NOT NULL;
    semantic_delta_configured :=
        NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL;

    IF NULLIF(options->>'semantic_debt_table', '') IS NOT NULL THEN
        BEGIN
            semantic_debt_table := (options->>'semantic_debt_table')::regclass;
            semantic_debt_status := ii42_model_semantic_debt_status(
                semantic_debt_table,
                index_name
            );
            semantic_pending_rows := COALESCE(
                (semantic_debt_status->>'pending_total_tuples')::int8,
                0
            );
        EXCEPTION WHEN others THEN
            semantic_debt_error := SQLERRM;
            semantic_pending_rows := 0;
        END;
    END IF;

    semantic_delta_status_skipped_reason := CASE
        WHEN consistency_policy IS DISTINCT FROM 'realtime' THEN 'not_realtime'
        WHEN semantic_debt_error IS NOT NULL
            THEN 'semantic_debt_status_unavailable'
        WHEN semantic_pending_rows > 0
            THEN 'pending_semantic_debt_for_realtime'
        WHEN NOT semantic_delta_configured THEN 'semantic_delta_unconfigured'
        ELSE NULL
    END;

    IF semantic_delta_status_skipped_reason IS NULL THEN
        BEGIN
            semantic_delta_status_read := true;
            semantic_delta_status :=
                ii42_model_mutable_semantic_delta_status(index_name);
        EXCEPTION WHEN others THEN
            semantic_delta_error := SQLERRM;
        END;
    END IF;

    realtime_ready := CASE
        WHEN consistency_policy IS DISTINCT FROM 'realtime' THEN true
        WHEN semantic_debt_error IS NOT NULL THEN false
        WHEN semantic_pending_rows > 0 THEN false
        WHEN semantic_delta_error IS NOT NULL THEN false
        WHEN semantic_delta_configured THEN COALESCE(
            (
                semantic_delta_status
                ->>'realtime_semantic_delta_ready'
            )::boolean,
            false
        )
        ELSE true
    END;
    realtime_blocker := CASE
        WHEN consistency_policy IS DISTINCT FROM 'realtime' THEN 'none'
        WHEN semantic_debt_error IS NOT NULL
            THEN 'semantic_debt_status_unavailable'
        WHEN semantic_pending_rows > 0
            THEN 'pending_semantic_debt_for_realtime'
        WHEN semantic_delta_error IS NOT NULL
            THEN 'semantic_delta_status_unavailable'
        WHEN realtime_ready THEN 'none'
        WHEN semantic_delta_configured THEN COALESCE(
            semantic_delta_status->>'realtime_semantic_delta_blocker',
            'semantic_delta_status_unavailable'
        )
        ELSE 'none'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'model_mutable_realtime_readiness',
        'index_name', index_name::text,
        'consistency_policy', consistency_policy,
        'semantic_bridge_configured', semantic_bridge_configured,
        'semantic_delta_configured', semantic_delta_configured,
        'realtime_semantic_query_ready', realtime_ready,
        'realtime_semantic_query_blocker', realtime_blocker,
        'realtime_pending_semantic_rows', semantic_pending_rows,
        'semantic_debt_status', COALESCE(semantic_debt_status, '{}'::jsonb),
        'semantic_delta_status', COALESCE(semantic_delta_status, '{}'::jsonb),
        'semantic_delta_status_read', semantic_delta_status_read,
        'semantic_delta_status_skipped_reason',
            semantic_delta_status_skipped_reason,
        'semantic_debt_error', semantic_debt_error,
        'semantic_delta_error', semantic_delta_error,
        'runtime_or_deployment_status_read', false,
        'model_session_required', false,
        'shared_runtime_service_required_for_this_check', false
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_realtime_readiness(regclass) IS
$ii42_comment$
Return the narrow A210 realtime semantic-readiness preflight for mutable model
queries. It reads only index reloptions, semantic debt counters, and semantic
delta currentness. It short-circuits before semantic-delta status when eventual
policy or pending semantic debt already determines the result; it intentionally
does not read deployment/runtime/query encoder status and does not require a
backend-local model session.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_semantic_delta_publish_shared(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_table regclass;
    delta_generation_id text;
    status jsonb;
    published boolean := false;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish_shared',
            'published', false,
            'reason', 'generation_table_unconfigured',
            'index_name', index_name::text
        );
    END IF;

    generation_table := (options->>'generation_table')::regclass;
    delta_generation_id :=
        ii42_model_mutable_semantic_delta_generation_id(index_name);
    status := ii42_model_mutable_semantic_delta_status(index_name);

    IF NOT COALESCE(
        (status->>'materialized_generation_current')::boolean,
        false
    ) THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish_shared',
            'published', false,
            'reason', 'materialized_generation_not_current',
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'delta_generation_id', delta_generation_id,
            'semantic_delta_status', status
        );
    END IF;

    IF NOT COALESCE(
        (status->>'shared_preload_resident')::boolean,
        false
    ) THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_delta_publish_shared',
            'published', false,
            'reason', 'base_generation_not_shared_resident',
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'delta_generation_id', delta_generation_id,
            'semantic_delta_status', status
        );
    END IF;

    published := ii42_sae_generation_publish_shared(
        generation_table,
        delta_generation_id,
        'evidence_atom'
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_delta_publish_shared',
        'published', published,
        'reason',
            CASE
                WHEN published THEN 'shared_resident_published'
                WHEN NOT COALESCE(
                    (status->>'shared_resident_available')::boolean,
                    false
                ) THEN 'shared_resident_holder_unavailable'
                ELSE 'shared_resident_publish_failed'
            END,
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'delta_generation_id', delta_generation_id,
        'semantic_delta_status', status
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_publish_shared(
    regclass
) IS
$ii42_comment$
Publish the current materialized A210 semantic delta generation into the shared
resident holder without rebuilding the generation row. Maintenance uses this
when the durable generation table is current but shared memory lost or evicted
its resident copy. The index base generation must already be shared-resident;
otherwise explicit SQL publish stays durable-only so cold indexes cannot bypass
the hot-holder policy and consume shared memory.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_create_table(
    schema_name text,
    table_name text
)
RETURNS void
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    qualified_name text;
BEGIN
    IF NULLIF(schema_name, '') IS NULL
        OR NULLIF(table_name, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 semantic debt schema and table names must not be empty';
    END IF;

    qualified_name := format('%I.%I', schema_name, table_name);

    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS %s ('
        || 'debt_id bigserial PRIMARY KEY, '
        || 'index_oid oid NOT NULL, '
        || 'index_name text NOT NULL, '
        || 'generation_id text NOT NULL, '
        || 'doc_key text NOT NULL, '
        || 'heap_tid tid, '
        || 'base_doc_ord int4, '
        || 'operation text NOT NULL CHECK '
        || '(operation IN (''encode'', ''replace'', ''delete'')), '
        || 'state text NOT NULL CHECK '
        || '(state IN (''pending'', ''encoded'', ''failed'', ''cleared'')), '
        || 'input_text text, '
        || 'input_text_hash text, '
        || 'input_bytes int8 NOT NULL DEFAULT 0, '
        || 'attempt_count int4 NOT NULL DEFAULT 0, '
        || 'last_error text, '
        || 'metadata jsonb NOT NULL DEFAULT ''{}''::jsonb, '
        || 'created_at timestamptz NOT NULL DEFAULT now(), '
        || 'updated_at timestamptz NOT NULL DEFAULT now(), '
        || 'resolved_at timestamptz, '
        || 'UNIQUE (index_oid, generation_id, doc_key))',
        qualified_name
    );
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON %s '
        || '(index_oid, generation_id, state, operation)',
        table_name || '_state_idx',
        qualified_name
    );
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON %s '
        || '(index_oid, generation_id, updated_at)',
        table_name || '_updated_idx',
        qualified_name
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_create_table(text, text) IS
$ii42_comment$
Create the A200c semantic debt ledger table. This table is keyed by ii42 index
OID and generation id so it can participate in the same maintenance status and
future worker scheduling model without introducing a separate SAE scheduler.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_native_log_snapshot(
    debt_table regclass,
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    stats record;
    pending_rows jsonb := '[]'::jsonb;
    pending_total int8 := 0;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    EXECUTE format(
        'SELECT '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND operation = ''encode'''
        || ') AS pending_encode_rows, '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND operation = ''replace'''
        || ') AS pending_replace_rows, '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND operation = ''delete'''
        || ') AS pending_delete_rows, '
        || 'count(*) FILTER (WHERE state = ''failed'') AS failed_rows, '
        || 'COALESCE(sum(input_bytes) '
        || 'FILTER (WHERE state = ''pending''), 0) '
        || 'AS pending_bytes_estimate '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2',
        debt_table
    )
    INTO stats
    USING index_name::oid, generation_id;

    pending_total :=
        COALESCE(stats.pending_encode_rows, 0)
        + COALESCE(stats.pending_replace_rows, 0)
        + COALESCE(stats.pending_delete_rows, 0);

    IF pending_total > 0 THEN
        EXECUTE format(
            'SELECT COALESCE(jsonb_agg('
            || 'jsonb_build_object('
            || '''doc_key'', doc_key, '
            || '''operation'', operation, '
            || '''heap_tid'', heap_tid::text, '
            || '''base_doc_ord'', base_doc_ord, '
            || '''input_text_hash'', input_text_hash, '
            || '''input_text'', input_text, '
            || '''input_bytes'', input_bytes, '
            || '''attempt_count'', attempt_count, '
            || '''metadata'', metadata, '
            || '''created_at'', created_at, '
            || '''updated_at'', updated_at'
            || ') ORDER BY doc_key'
            || '), ''[]''::jsonb) '
            || 'FROM %s '
            || 'WHERE index_oid = $1 '
            || 'AND generation_id = $2 '
            || 'AND state = ''pending''',
            debt_table
        )
        INTO pending_rows
        USING index_name::oid, generation_id;
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'kind', 'semantic_debt_log_snapshot',
        'index_oid', index_name::oid::text,
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'pending_total_tuples', pending_total,
        'pending_encode_tuples', COALESCE(stats.pending_encode_rows, 0),
        'pending_replace_tuples', COALESCE(stats.pending_replace_rows, 0),
        'pending_delete_tuples', COALESCE(stats.pending_delete_rows, 0),
        'pending_encode_bytes_estimate',
            COALESCE(stats.pending_bytes_estimate, 0),
        'failed_tuples', COALESCE(stats.failed_rows, 0),
        'rows', pending_rows
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_native_log_snapshot(
    regclass,
    regclass
) IS
$ii42_comment$
Return the deterministic A210 native semantic debt-log snapshot expected from
the authoritative SQL semantic debt ledger. The native debt log stores this
snapshot as opaque bytes, so this helper is the stable SQL-side consumer contract
for validation, maintenance diagnostics, and future native ingestion work.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_native_log_consistency(
    debt_table regclass,
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    expected_snapshot jsonb;
    native_state jsonb := '{}'::jsonb;
    loaded_snapshot jsonb;
    pending_total int8;
    present boolean := false;
    valid boolean := true;
    consistent boolean := false;
    load_error text;
BEGIN
    expected_snapshot := ii42_model_semantic_debt_native_log_snapshot(
        debt_table,
        index_name
    );
    pending_total := COALESCE(
        (expected_snapshot->>'pending_total_tuples')::int8,
        0
    );

    BEGIN
        native_state :=
            ii42_index_native_semantic_debt_log_payload_state(index_name);
        present := COALESCE(
            (native_state->>'present')::boolean,
            (native_state->>'log_present')::boolean,
            false
        );
        valid := COALESCE(
            (native_state->>'valid')::boolean,
            (native_state->>'log_valid')::boolean,
            true
        );
    EXCEPTION WHEN others THEN
        load_error := SQLERRM;
        native_state := jsonb_build_object('error', load_error);
        present := false;
        valid := false;
    END;

    IF pending_total > 0 AND present AND valid THEN
        loaded_snapshot := native_state->'loaded_snapshot';
    END IF;

    consistent := CASE
        WHEN pending_total = 0 THEN NOT present
        WHEN pending_total > 0 THEN
            present AND valid AND loaded_snapshot = expected_snapshot
        ELSE false
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_debt_native_log_consistency',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'native_semantic_debt_log_snapshot_consistent', consistent,
        'pending_total_tuples', pending_total,
        'native_semantic_debt_log_present', present,
        'native_semantic_debt_log_valid', valid,
        'native_semantic_debt_log_bytes',
            COALESCE(
                (native_state->>'bytes')::int8,
                (native_state->>'log_bytes')::int8,
                0
            ),
        'native_semantic_debt_log_records',
            COALESCE(
                (native_state->>'record_count')::int8,
                (native_state->>'log_record_count')::int8,
                (native_state->>'log_records')::int8,
                0
            ),
        'native_semantic_debt_log_payload_loaded',
            COALESCE((native_state->>'payload_loaded')::boolean, false),
        'native_semantic_debt_log_payload_sha256',
            native_state->>'payload_sha256',
        'expected_snapshot', expected_snapshot,
        'loaded_snapshot', loaded_snapshot,
        'native_state', native_state,
        'load_error', load_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_native_log_consistency(
    regclass,
    regclass
) IS
$ii42_comment$
Validate that the native semantic debt-log page payload matches the deterministic
snapshot derived from the authoritative SQL semantic debt ledger. This is an
operator and regression helper for the native debt-log lifecycle; it reads the
payload, checksum, and loaded snapshot through the C JSON helper but does not
make native index-AM semantic posting ingestion authoritative yet.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_native_log_records(
    debt_table regclass,
    index_name regclass
)
RETURNS TABLE(
    row_ordinal int4,
    doc_key text,
    debt_operation text,
    heap_tid text,
    base_doc_ord int4,
    input_text_hash text,
    input_text text,
    input_bytes int8,
    attempt_count int4,
    metadata jsonb,
    created_at timestamptz,
    updated_at timestamptz
)
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    consistency jsonb;
    loaded_snapshot jsonb;
    row_info jsonb;
BEGIN
    consistency := ii42_model_semantic_debt_native_log_consistency(
        debt_table,
        index_name
    );
    IF NOT COALESCE(
        (
            consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean,
        false
    ) THEN
        RAISE EXCEPTION
            'ii42 native semantic debt log is not consistent for index %: %',
            index_name,
            consistency;
    END IF;

    loaded_snapshot := consistency->'loaded_snapshot';
    IF loaded_snapshot IS NULL OR loaded_snapshot = 'null'::jsonb THEN
        RETURN;
    END IF;
    IF loaded_snapshot->>'kind' IS DISTINCT FROM 'semantic_debt_log_snapshot'
    THEN
        RAISE EXCEPTION
            'ii42 native semantic debt log has unsupported payload kind: %',
            loaded_snapshot->>'kind';
    END IF;

    row_ordinal := 0;
    FOR row_info IN
        SELECT value
        FROM jsonb_array_elements(
            COALESCE(loaded_snapshot->'rows', '[]'::jsonb)
        ) AS rows(value)
    LOOP
        row_ordinal := row_ordinal + 1;
        doc_key := row_info->>'doc_key';
        debt_operation := row_info->>'operation';
        heap_tid := row_info->>'heap_tid';
        base_doc_ord := NULLIF(row_info->>'base_doc_ord', '')::int4;
        input_text_hash := row_info->>'input_text_hash';
        input_text := row_info->>'input_text';
        input_bytes := COALESCE((row_info->>'input_bytes')::int8, 0);
        attempt_count := COALESCE((row_info->>'attempt_count')::int4, 0);
        metadata := COALESCE(row_info->'metadata', '{}'::jsonb);
        created_at := NULLIF(row_info->>'created_at', '')::timestamptz;
        updated_at := NULLIF(row_info->>'updated_at', '')::timestamptz;
        RETURN NEXT;
    END LOOP;
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_native_log_records(
    regclass,
    regclass
) IS
$ii42_comment$
Return pending semantic debt records from the native A210 debt-log page payload
after proving the payload matches the authoritative SQL debt ledger snapshot.
This exposes a stable native record stream for future direct index-AM semantic
ingestion while preserving the current SQL-ledger authority boundary.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_plan(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    query_encoder_status jsonb := '{}'::jsonb;
    consistency jsonb := '{}'::jsonb;
    consistency_error text;
    pending_total int8 := 0;
    record_count int8 := 0;
    stream_consistent boolean := false;
    native_route_enabled boolean := false;
    native_record_authoritative boolean := false;
    c_spi_query_invocation_attached boolean := false;
    c_spi_query_failure_accounting_attached boolean := false;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    native_route_enabled := COALESCE(
        (options->>'native_semantic_delta_maintenance')::boolean,
        false
    );

    IF NULLIF(options->>'semantic_debt_table', '') IS NULL
        OR NULLIF(generation_id, '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_plan',
            'index_name', index_name::text,
            'generation_id', generation_id,
            'semantic_bridge_configured', false,
            'native_debt_log_record_stream_available', false,
            'native_debt_log_record_stream_consistent', true,
            'native_debt_log_record_stream_can_drive_worker', false,
            'native_record_stream_is_authoritative', false,
            'sql_ledger_authoritative', true,
            'direct_native_semantic_posting_ingestion_attached', false,
            'direct_native_semantic_posting_ingestion_ready', false,
            'direct_native_semantic_empty_tail_apply_attached', false,
            'direct_native_semantic_empty_tail_apply_ready', false,
            'direct_native_semantic_append_merge_apply_attached', false,
            'direct_native_semantic_append_merge_apply_scope',
                'semantic_bridge_unconfigured',
            'native_semantic_encoded_worker_data_plane_attached', false,
            'native_semantic_encoded_worker_data_plane_scope',
                'semantic_bridge_unconfigured',
            'maintenance_encoder_invocation_attached', false,
            'maintenance_encoder_failure_accounting_attached', false,
            'query_time_encoder_invocation_attached', false,
            'query_time_encoder_failure_accounting_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'semantic_bridge_unconfigured',
            'c_spi_query_time_encoder_failure_accounting_attached', false,
            'direct_native_semantic_tail_fold_lifecycle_attached', false,
            'native_semantic_page_storage_lifecycle_complete', false,
            'lightweight_multi_delta_fold_lifecycle_complete', false,
            'native_semantic_c_index_am_posting_ingestion_attached', false,
            'remaining_native_semantic_index_am_work',
                'configure_semantic_debt_bridge',
            'remaining_native_semantic_index_am_scope',
                '[]'::jsonb,
            'current_native_semantic_lifecycle_route',
                'semantic_bridge_unconfigured',
            'direct_native_semantic_empty_tail_apply_scope',
                'semantic_bridge_unconfigured',
            'current_worker_input_source', 'semantic_bridge_unconfigured',
            'semantic_posting_materialization_target',
                'semantic_bridge_unconfigured',
            'next_storage_step', 'configure_semantic_debt_bridge'
        );
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;

    BEGIN
        query_encoder_status := ii42_model_query_encoder_status(index_name);
    EXCEPTION WHEN others THEN
        query_encoder_status := jsonb_build_object(
            'api_version', 'A210',
            'operation', 'model_query_encoder_status',
            'index_name', index_name::text,
            'sql_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'query_encoder_status_unavailable',
            'sql_query_time_encoder_failure_accounting_attached', false,
            'c_spi_query_time_encoder_failure_accounting_attached', false,
            'index_am_query_time_encoder_invocation_attached', false,
            'index_am_query_time_encoder_failure_accounting_attached',
                false,
            'status_error', SQLERRM
        );
    END;

    BEGIN
        consistency := ii42_model_semantic_debt_native_log_consistency(
            debt_table,
            index_name
        );
    EXCEPTION WHEN others THEN
        consistency_error := SQLERRM;
        consistency := jsonb_build_object('error', consistency_error);
    END;

    stream_consistent := COALESCE(
        (
            consistency
            ->>'native_semantic_debt_log_snapshot_consistent'
        )::boolean,
        false
    );
    pending_total := COALESCE(
        (consistency->>'pending_total_tuples')::int8,
        0
    );
    record_count := COALESCE(
        (consistency->>'native_semantic_debt_log_records')::int8,
        0
    );
    native_record_authoritative := native_route_enabled AND stream_consistent;
    c_spi_query_invocation_attached := COALESCE(
        (
            query_encoder_status
            ->>'c_spi_query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    c_spi_query_failure_accounting_attached := COALESCE(
        (
            query_encoder_status
            ->>'c_spi_query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_plan',
        'index_name', index_name::text,
        'generation_id', generation_id,
        'semantic_bridge_configured', true,
        'native_debt_log_record_stream_available',
            stream_consistent AND pending_total > 0,
        'native_debt_log_record_stream_consistent', stream_consistent,
        'native_debt_log_record_stream_can_drive_worker',
            native_route_enabled AND stream_consistent AND pending_total > 0,
        'native_record_stream_is_authoritative',
            native_record_authoritative,
        'native_record_stream_authority_scope',
            CASE
                WHEN native_record_authoritative
                THEN 'worker_batch_selection'
                ELSE 'none'
            END,
        'sql_ledger_authoritative', true,
        'sql_ledger_authority_scope',
            'resolve_preflight_repair_and_row_locks',
        'direct_native_semantic_posting_ingestion_attached', false,
        'direct_native_semantic_posting_ingestion_ready', false,
        'direct_native_semantic_empty_tail_apply_attached', true,
        'direct_native_semantic_empty_tail_apply_ready',
            stream_consistent AND pending_total > 0,
        'direct_native_semantic_empty_tail_apply_scope',
            'empty_tail_encode_only_full_batch',
        'direct_native_semantic_append_merge_apply_attached', true,
        'direct_native_semantic_append_merge_apply_scope',
            'existing_tail_encode_delete_replace_full_batch',
        'native_semantic_encoded_worker_data_plane_attached', true,
        'native_semantic_encoded_worker_data_plane_scope',
            'encoded_empty_tail_and_append_merge_native_page_apply',
        'maintenance_encoder_invocation_attached', true,
        'maintenance_encoder_failure_accounting_attached', true,
        'query_time_encoder_invocation_attached',
            COALESCE(
                (
                    query_encoder_status
                    ->>'sql_query_time_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'c_spi_query_time_encoder_invocation_attached',
            c_spi_query_invocation_attached,
        'c_spi_query_time_encoder_invocation_scope',
            query_encoder_status
            ->>'c_spi_query_time_encoder_invocation_scope',
        'query_time_encoder_failure_accounting_attached',
            COALESCE(
                (
                    query_encoder_status
                    ->>'sql_query_time_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'c_spi_query_time_encoder_failure_accounting_attached',
            c_spi_query_failure_accounting_attached,
        'c_spi_query_time_encoder_failure_accounting_scope',
            query_encoder_status
            ->>'c_spi_query_time_encoder_failure_accounting_scope',
        'query_time_encoder_invocation_scope',
            'sql_model_query_text_helper',
        'index_am_query_time_encoder_invocation_attached',
            COALESCE(
                (
                    query_encoder_status
                    ->>'index_am_query_time_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'index_am_query_time_encoder_failure_accounting_attached',
            COALESCE(
                (
                    query_encoder_status
                    ->>'index_am_query_time_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'direct_native_semantic_tail_fold_lifecycle_attached', true,
        'native_semantic_page_storage_lifecycle_complete', true,
        'lightweight_multi_delta_fold_lifecycle_complete', true,
        'native_semantic_c_index_am_posting_ingestion_attached', false,
        'remaining_native_semantic_index_am_work',
            'embedded index-AM semantic posting and encoder integration',
        'remaining_native_semantic_index_am_scope',
            jsonb_build_array(
                'final index-AM semantic debt ownership',
                'query-time encoder invocation inside index-AM',
                'query-time encoder failure accounting inside index-AM',
                'single-call C/index-AM semantic posting storage',
                'single-call C/index-AM base/native/tombstone fold merge'
            )
    ) || jsonb_build_object(
        'current_native_semantic_lifecycle_route',
            CASE
                WHEN native_route_enabled
                THEN 'native_debt_log_to_plpgsql_direct_apply_or_tail_fold'
                ELSE 'sql_debt_ledger_to_generation_table_bridge'
            END,
        'current_worker_input_source',
            CASE
                WHEN native_route_enabled
                THEN 'native_semantic_debt_log_batch_state'
                ELSE 'sql_debt_ledger'
            END,
        'semantic_posting_materialization_target',
            CASE
                WHEN native_route_enabled
                THEN 'native_semantic_pages_only'
                ELSE 'generation_table_bridge_with_native_mirror'
            END,
        'record_stream_pending_total_tuples', pending_total,
        'native_debt_log_record_count', record_count,
        'native_semantic_delta_maintenance_enabled', native_route_enabled,
        'resolve_authority', 'sql_debt_ledger',
        'native_record_selection_authority',
            CASE
                WHEN native_record_authoritative
                THEN 'native_semantic_debt_log_batch_state'
                ELSE 'sql_debt_ledger'
            END,
        'posting_materialization_authority',
            'sql_overlay_to_generation_table_or_native_mirror',
        'next_storage_step', 'direct_native_semantic_posting_ingestion',
        'query_time_encoder_status', query_encoder_status,
        'consistency', consistency,
        'consistency_error', consistency_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_plan(regclass) IS
$ii42_comment$
Return the A210 direct-native semantic ingestion readiness plan for one
model-backed ii42 index. The current implementation exposes and validates the
native debt-log record stream that can drive workers. When native semantic
delta maintenance is enabled and the log is consistent, that record stream is
the worker batch-selection authority; SQL ledger rows still own resolve
preflight, repair, row-lock correctness, and maintenance-time encoder failure
accounting. C/index-AM semantic posting
ingestion is not attached yet; lifecycle-integrated empty-tail apply,
append/merge apply, and tail fold helpers are complete and reported separately
so callers do not confuse the working native page lifecycle with the remaining
final posting-storage migration plus query-time encoder invocation/failure
accounting work.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_batch(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    maintenance_plan jsonb := '{}'::jsonb;
    ingestion_plan jsonb;
    native_batch_state jsonb := '{}'::jsonb;
    effective_max_rows int4;
    records jsonb := '[]'::jsonb;
    manifest_records jsonb := '[]'::jsonb;
    batch_manifest jsonb := '{}'::jsonb;
    batch_manifest_sha256 text;
    row_ordinal_min int4;
    row_ordinal_max int4;
    record_count int4 := 0;
    encode_count int4 := 0;
    replace_count int4 := 0;
    delete_count int4 := 0;
    input_bytes int8 := 0;
    all_encode_inputs_present boolean := true;
    stream_available boolean := false;
    stream_consistent boolean := false;
    record_stream_batch_ready boolean := false;
    direct_attached boolean := false;
    blocker text := 'none';
    empty_tail_batch_blocker text := 'none';
    native_tail_status text;
    native_tail_validation text;
    native_tail_present boolean := false;
    native_tail_valid boolean := false;
    native_tail_status_error text;
BEGIN
    IF max_rows IS NOT NULL AND max_rows < 1 THEN
        RAISE EXCEPTION
            'ii42 native semantic ingestion batch max_rows must be >= 1';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';

    IF NULLIF(options->>'semantic_debt_table', '') IS NULL
        OR NULLIF(generation_id, '') IS NULL THEN
        effective_max_rows := COALESCE(max_rows, 32);

        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_batch_plan',
            'index_name', index_name::text,
            'generation_id', generation_id,
            'requested_max_rows', max_rows,
            'effective_max_rows', effective_max_rows,
            'semantic_bridge_configured', false,
            'native_record_stream_consistent', true,
            'native_record_stream_available', false,
            'record_stream_batch_ready', false,
            'direct_native_semantic_posting_ingestion_attached', false,
            'batch_can_feed_direct_ingestion', false,
            'direct_native_semantic_empty_tail_apply_attached', false,
            'batch_can_feed_empty_tail_apply', false,
            'direct_native_semantic_append_merge_apply_attached', false,
            'batch_can_feed_append_merge_apply_candidate', false,
            'native_semantic_encoded_worker_data_plane_attached', false,
            'native_semantic_encoded_worker_data_plane_scope',
                'semantic_bridge_unconfigured',
            'maintenance_encoder_invocation_attached', false,
            'maintenance_encoder_failure_accounting_attached', false,
            'query_time_encoder_invocation_attached', false,
            'query_time_encoder_failure_accounting_attached', false,
            'native_semantic_tail_present', false,
            'native_semantic_tail_valid', false,
            'direct_native_semantic_tail_fold_lifecycle_attached', false,
            'native_semantic_c_index_am_posting_ingestion_attached', false,
            'empty_tail_apply_batch_blocker',
                'semantic_bridge_unconfigured',
            'sql_ledger_authoritative', true,
            'batch_blocker', 'semantic_bridge_unconfigured',
            'batch_row_count', 0,
            'encode_rows', 0,
            'replace_rows', 0,
            'delete_rows', 0,
            'batch_input_bytes', 0,
            'all_encode_inputs_present', true,
            'batch_manifest_format',
                'A210.native_ingestion_batch_manifest.v1',
            'batch_manifest_sha256', NULL,
            'native_ingestion_batch_manifest',
                jsonb_build_object(
                    'format', 'A210.native_ingestion_batch_manifest.v1',
                    'ready', false,
                    'blocker', 'semantic_bridge_unconfigured',
                    'maintenance_encoder_failure_accounting_attached',
                        false,
                    'batch_row_count', 0,
                    'records', '[]'::jsonb
                ),
            'records', '[]'::jsonb
        );
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    ingestion_plan := ii42_model_semantic_native_ingestion_plan(index_name);

    BEGIN
        maintenance_plan := ii42_model_semantic_maintenance_plan(index_name);
    EXCEPTION WHEN others THEN
        maintenance_plan := '{}'::jsonb;
    END;

    effective_max_rows := COALESCE(
        max_rows,
        NULLIF((maintenance_plan->>'worker_batch_rows')::int4, 0),
        32
    );
    effective_max_rows := GREATEST(1, effective_max_rows);

    stream_available := COALESCE(
        (
            ingestion_plan
            ->>'native_debt_log_record_stream_available'
        )::boolean,
        false
    );
    stream_consistent := COALESCE(
        (
            ingestion_plan
            ->>'native_debt_log_record_stream_consistent'
        )::boolean,
        false
    );
    direct_attached := COALESCE(
        (
            ingestion_plan
            ->>'direct_native_semantic_posting_ingestion_attached'
        )::boolean,
        false
    );

    BEGIN
        native_tail_status := ii42_index_native_semantic_delta_status(
            index_name
        );
        native_tail_validation := ii42_index_native_semantic_delta_validate(
            index_name
        );
        native_tail_present := native_tail_status LIKE '%present=true%';
        native_tail_valid := native_tail_validation LIKE '%valid=true%';
    EXCEPTION WHEN others THEN
        native_tail_status_error := SQLERRM;
        native_tail_present := false;
        native_tail_valid := false;
    END;

    IF stream_available THEN
        native_batch_state :=
            ii42_index_native_semantic_debt_log_batch_state(
                index_name,
                effective_max_rows
            );
        records := COALESCE(native_batch_state->'records', '[]'::jsonb);
        manifest_records := COALESCE(
            native_batch_state->'manifest_records',
            '[]'::jsonb
        );
        record_count := COALESCE(
            (native_batch_state->>'batch_row_count')::int4,
            0
        );
        encode_count := COALESCE(
            (native_batch_state->>'encode_rows')::int4,
            0
        );
        replace_count := COALESCE(
            (native_batch_state->>'replace_rows')::int4,
            0
        );
        delete_count := COALESCE(
            (native_batch_state->>'delete_rows')::int4,
            0
        );
        input_bytes := COALESCE(
            (native_batch_state->>'batch_input_bytes')::int8,
            0
        );
        row_ordinal_min := (native_batch_state->>'row_ordinal_min')::int4;
        row_ordinal_max := (native_batch_state->>'row_ordinal_max')::int4;
        all_encode_inputs_present := COALESCE(
            (
                native_batch_state
                ->>'all_encode_inputs_present'
            )::boolean,
            true
        );
    END IF;

    record_stream_batch_ready :=
        stream_available
        AND stream_consistent
        AND record_count > 0
        AND all_encode_inputs_present;

    blocker := CASE
        WHEN NOT stream_consistent
            THEN 'native_record_stream_inconsistent'
        WHEN NOT stream_available
            THEN 'no_native_records'
        WHEN record_count = 0
            THEN 'no_native_records'
        WHEN NOT all_encode_inputs_present
            THEN 'missing_encode_input'
        WHEN NOT direct_attached
            THEN 'direct_native_semantic_posting_ingestion_not_attached'
        ELSE 'none'
    END;
    empty_tail_batch_blocker := CASE
        WHEN NOT stream_consistent
            THEN 'native_record_stream_inconsistent'
        WHEN NOT stream_available
            THEN 'no_native_records'
        WHEN record_count = 0
            THEN 'no_native_records'
        WHEN NOT all_encode_inputs_present
            THEN 'missing_encode_input'
        ELSE 'none'
    END;
    batch_manifest := jsonb_build_object(
        'format', 'A210.native_ingestion_batch_manifest.v1',
        'ready', record_stream_batch_ready,
        'blocker', empty_tail_batch_blocker,
        'index_name', index_name::text,
        'generation_id', generation_id,
        'requested_max_rows', max_rows,
        'effective_max_rows', effective_max_rows,
        'record_stream_source',
            CASE
                WHEN stream_available
                THEN 'native_semantic_debt_log_batch_state'
                ELSE ingestion_plan->>'current_worker_input_source'
            END,
        'native_record_stream_consistent', stream_consistent,
        'native_record_stream_available', stream_available,
        'native_log_record_count',
            COALESCE(
                (ingestion_plan->>'native_debt_log_record_count')::int8,
                0
            ),
        'pending_total_tuples',
            COALESCE(
                (
                    ingestion_plan
                    ->>'record_stream_pending_total_tuples'
                )::int8,
                0
            ),
        'batch_row_count', record_count,
        'encode_rows', encode_count,
        'replace_rows', replace_count,
        'delete_rows', delete_count,
        'batch_input_bytes', input_bytes,
        'row_ordinal_min', row_ordinal_min,
        'row_ordinal_max', row_ordinal_max,
        'all_encode_inputs_present', all_encode_inputs_present,
        'sql_ledger_authoritative', true,
        'sql_ledger_authority_scope',
            'resolve_preflight_repair_and_row_locks',
        'maintenance_encoder_invocation_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'maintenance_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'maintenance_encoder_failure_accounting_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'maintenance_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'query_time_encoder_invocation_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'query_time_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'query_time_encoder_failure_accounting_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'query_time_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'native_record_stream_is_authoritative',
            COALESCE(
                (
                    ingestion_plan
                    ->>'native_record_stream_is_authoritative'
                )::boolean,
                false
            ),
        'native_record_stream_authority_scope',
            COALESCE(
                ingestion_plan->>'native_record_stream_authority_scope',
                'none'
            ),
        'native_record_selection_authority',
            COALESCE(
                ingestion_plan->>'native_record_selection_authority',
                'sql_debt_ledger'
            ),
        'records', manifest_records
    );
    batch_manifest_sha256 :=
        ii42_bytea_sha256(convert_to(batch_manifest::text, 'UTF8'));
    batch_manifest := batch_manifest || jsonb_build_object(
        'manifest_sha256', batch_manifest_sha256
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_batch_plan',
        'index_name', index_name::text,
        'generation_id', generation_id,
        'requested_max_rows', max_rows,
        'effective_max_rows', effective_max_rows,
        'semantic_bridge_configured', true,
        'native_record_stream_consistent', stream_consistent,
        'native_record_stream_available', stream_available,
        'record_stream_batch_ready', record_stream_batch_ready,
        'direct_native_semantic_posting_ingestion_attached', direct_attached,
        'batch_can_feed_direct_ingestion',
            record_stream_batch_ready AND direct_attached,
        'direct_native_semantic_empty_tail_apply_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'direct_native_semantic_empty_tail_apply_attached'
                )::boolean,
                false
            ),
        'batch_can_feed_empty_tail_apply',
            record_stream_batch_ready
            AND empty_tail_batch_blocker = 'none',
        'empty_tail_apply_batch_blocker', empty_tail_batch_blocker,
        'direct_native_semantic_append_merge_apply_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'direct_native_semantic_append_merge_apply_attached'
                )::boolean,
                false
            ),
        'native_semantic_encoded_worker_data_plane_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'native_semantic_encoded_worker_data_plane_attached'
                )::boolean,
                false
            ),
        'native_semantic_encoded_worker_data_plane_scope',
            COALESCE(
                ingestion_plan
                    ->>'native_semantic_encoded_worker_data_plane_scope',
                'semantic_bridge_unconfigured'
            ),
        'batch_can_feed_append_merge_apply_candidate',
            record_stream_batch_ready
            AND native_tail_present
            AND native_tail_valid
            AND COALESCE(
                (
                    ingestion_plan
                    ->>'direct_native_semantic_append_merge_apply_attached'
                )::boolean,
                false
            ),
        'native_semantic_tail_present', native_tail_present,
        'native_semantic_tail_valid', native_tail_valid,
        'native_semantic_tail_status', native_tail_status,
        'native_semantic_tail_validation', native_tail_validation,
        'native_semantic_tail_status_error', native_tail_status_error,
        'direct_native_semantic_tail_fold_lifecycle_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                )::boolean,
                false
            ),
        'native_semantic_c_index_am_posting_ingestion_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'native_semantic_c_index_am_posting_ingestion_attached'
                )::boolean,
                false
            ),
        'sql_ledger_authoritative', true,
        'sql_ledger_authority_scope',
            'resolve_preflight_repair_and_row_locks',
        'native_record_stream_is_authoritative',
            COALESCE(
                (
                    ingestion_plan
                    ->>'native_record_stream_is_authoritative'
                )::boolean,
                false
            ),
        'native_record_stream_authority_scope',
            COALESCE(
                ingestion_plan->>'native_record_stream_authority_scope',
                'none'
            ),
        'native_record_selection_authority',
            COALESCE(
                ingestion_plan->>'native_record_selection_authority',
                'sql_debt_ledger'
            ),
        'current_native_semantic_lifecycle_route',
            ingestion_plan->>'current_native_semantic_lifecycle_route',
        'current_worker_input_source',
            ingestion_plan->>'current_worker_input_source',
        'semantic_posting_materialization_target',
            ingestion_plan->>'semantic_posting_materialization_target',
        'batch_blocker', blocker,
        'batch_row_count', record_count,
        'batch_manifest_format', 'A210.native_ingestion_batch_manifest.v1',
        'batch_manifest_sha256', batch_manifest_sha256,
        'native_ingestion_batch_manifest', batch_manifest,
        'native_debt_log_batch_state', native_batch_state,
        'encode_rows', encode_count,
        'replace_rows', replace_count,
        'delete_rows', delete_count,
        'batch_input_bytes', input_bytes,
        'all_encode_inputs_present', all_encode_inputs_present,
        'ingestion_plan', ingestion_plan,
        'records', records
    ) || jsonb_build_object(
        'maintenance_encoder_invocation_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'maintenance_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'maintenance_encoder_failure_accounting_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'maintenance_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'query_time_encoder_invocation_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'query_time_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'c_spi_query_time_encoder_invocation_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'c_spi_query_time_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'c_spi_query_time_encoder_invocation_scope',
            COALESCE(
                ingestion_plan
                    ->>'c_spi_query_time_encoder_invocation_scope',
                'ii42_model_encode_text_c_over_sql_encode'
            ),
        'query_time_encoder_failure_accounting_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'query_time_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'c_spi_query_time_encoder_failure_accounting_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'c_spi_query_time_encoder_failure_accounting_attached'
                )::boolean,
                false
            ),
        'c_spi_query_time_encoder_failure_accounting_scope',
            ingestion_plan
            ->>'c_spi_query_time_encoder_failure_accounting_scope',
        'index_am_query_time_encoder_invocation_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'index_am_query_time_encoder_invocation_attached'
                )::boolean,
                false
            ),
        'index_am_query_time_encoder_failure_accounting_attached',
            COALESCE(
                (
                    ingestion_plan
                    ->>'index_am_query_time_encoder_failure_accounting_attached'
                )::boolean,
                false
            )
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_batch(
    regclass,
    int4
) IS
$ii42_comment$
Return a bounded A210 native semantic ingestion batch plan from the validated
native debt-log record stream. This is the stable data-plane staging contract
for future direct index-AM semantic posting ingestion: it exposes sorted native
records and batch statistics, reports native worker-selection authority when
native semantic delta maintenance is enabled, keeps SQL ledger rows
authoritative for resolve/repair/row locks, and separately reports whether the
batch can feed the current empty-tail and append/merge lifecycle helpers.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_encoded_handoff_profile(
    batch_plan jsonb,
    encoded_records jsonb,
    allow_partial boolean DEFAULT false
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_native_ingestion_encoded_handoff_profile'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION
ii42_model_semantic_native_ingestion_encoded_handoff_profile(
    jsonb,
    jsonb,
    boolean
) IS
$ii42_comment$
Validate pre-encoded A210 native semantic rows against a bounded native
debt-log batch manifest in C and return the handoff profile consumed by the
empty-tail and append/merge page-apply helpers. This is the shared
worker-facing encoded-record contract before final direct index-AM semantic
posting ingestion is attached.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_resolve_preflight_c(
    debt_table regclass,
    index_name regclass,
    generation_id text,
    batch_plan jsonb,
    lock_rows boolean DEFAULT true
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_native_ingestion_resolve_preflight_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_resolve_preflight_c(
    regclass,
    regclass,
    text,
    jsonb,
    boolean
) IS
$ii42_comment$
C/SPI implementation of the A210 native semantic debt-row preflight and
optional row lock. This keeps SQL debt rows authoritative while moving the
row-level pending/missing/locked accounting needed by direct native semantic
page writes out of PL/pgSQL.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_resolve_preflight(
    debt_table regclass,
    index_name regclass,
    batch_plan jsonb,
    lock_rows boolean DEFAULT true
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    RETURN ii42_model_semantic_native_ingestion_resolve_preflight_c(
        debt_table,
        index_name,
        generation_id,
        batch_plan,
        lock_rows
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_resolve_preflight(
    regclass,
    regclass,
    jsonb,
    boolean
) IS
$ii42_comment$
Validate, and optionally lock, the SQL semantic debt rows that a native debt-log
batch is about to consume. Direct native semantic page writes first validate the
batch without locks before expensive payload building, then lock the matching
rows immediately before storing pages. Stale or concurrently consumed native
batch records therefore fail before the index relation is modified, while the
SQL debt ledger remains authoritative and the native debt-log stream supplies
deterministic batch ordering. The public wrapper resolves model options, while
the row matching, missing-record report, and optional row lock are implemented
by the C/SPI helper.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_authority_handoff_plan(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    batch_plan jsonb := '{}'::jsonb;
    preflight jsonb := '{}'::jsonb;
    batch_ready boolean := false;
    preflight_ready boolean := false;
    lifecycle_ready boolean := false;
    native_record_authoritative boolean := false;
    native_handoff_attached boolean := false;
    final_writer_attached boolean := false;
    maintenance_encoder_invocation_attached boolean := false;
    maintenance_encoder_failure_accounting_attached boolean := false;
    query_time_encoder_invocation_attached boolean := false;
    query_time_encoder_failure_accounting_attached boolean := false;
    c_spi_query_time_encoder_invocation_attached boolean := false;
    c_spi_query_time_encoder_failure_accounting_attached boolean := false;
    index_am_query_time_encoder_invocation_attached boolean := false;
    index_am_query_time_encoder_failure_accounting_attached boolean := false;
    handoff_blocker text := 'none';
BEGIN
    IF max_rows IS NOT NULL AND max_rows < 1 THEN
        RAISE EXCEPTION
            'ii42 native semantic authority handoff max_rows must be >= 1';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';

    IF NULLIF(options->>'semantic_debt_table', '') IS NULL
        OR NULLIF(generation_id, '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_authority_handoff_plan',
            'index_name', index_name::text,
            'generation_id', generation_id,
            'requested_max_rows', max_rows,
            'semantic_bridge_configured', false,
            'native_debt_log_selection_ready', false,
            'sql_ledger_preflight_ready', false,
            'native_lifecycle_preconditions_ready', false,
            'native_debt_lifecycle_authority_handoff_attached', false,
            'native_debt_lifecycle_authority_handoff_ready', false,
            'maintenance_encoder_invocation_attached', false,
            'maintenance_encoder_failure_accounting_attached', false,
            'query_time_encoder_invocation_attached', false,
            'query_time_encoder_failure_accounting_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'semantic_bridge_unconfigured',
            'c_spi_query_time_encoder_failure_accounting_attached', false,
            'encoder_failure_accounting_attached', false,
            'final_c_index_am_posting_storage_attached', false,
            'sql_ledger_authoritative', true,
            'native_record_stream_is_authoritative', false,
            'handoff_blocker', 'semantic_bridge_unconfigured',
            'batch_plan', '{}'::jsonb,
            'sql_ledger_preflight', '{}'::jsonb
        );
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    batch_plan := ii42_model_semantic_native_ingestion_batch(
        index_name,
        max_rows
    );
    batch_ready := COALESCE(
        (batch_plan->>'record_stream_batch_ready')::boolean,
        false
    );

    IF batch_ready THEN
        preflight := ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            false
        );
        preflight_ready := COALESCE(
            (preflight->>'ready')::boolean,
            false
        );
    END IF;

    final_writer_attached := COALESCE(
        (
            batch_plan
            ->>'native_semantic_c_index_am_posting_ingestion_attached'
        )::boolean,
        false
    );
    native_record_authoritative := COALESCE(
        (
            batch_plan
            ->>'native_record_stream_is_authoritative'
        )::boolean,
        false
    );
    maintenance_encoder_invocation_attached := COALESCE(
        (
            batch_plan
            ->>'maintenance_encoder_invocation_attached'
        )::boolean,
        false
    );
    maintenance_encoder_failure_accounting_attached := COALESCE(
        (
            batch_plan
            ->>'maintenance_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    query_time_encoder_invocation_attached := COALESCE(
        (
            batch_plan
            ->>'query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    query_time_encoder_failure_accounting_attached := COALESCE(
        (
            batch_plan
            ->>'query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    c_spi_query_time_encoder_invocation_attached := COALESCE(
        (
            batch_plan
            ->>'c_spi_query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    c_spi_query_time_encoder_failure_accounting_attached := COALESCE(
        (
            batch_plan
            ->>'c_spi_query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    index_am_query_time_encoder_invocation_attached := COALESCE(
        (
            batch_plan
            ->>'index_am_query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    index_am_query_time_encoder_failure_accounting_attached := COALESCE(
        (
            batch_plan
            ->>'index_am_query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    lifecycle_ready :=
        batch_ready
        AND preflight_ready
        AND COALESCE(
            (
                batch_plan
                #>>'{ingestion_plan,native_semantic_page_storage_lifecycle_complete}'
            )::boolean,
            false
        )
        AND COALESCE(
            (
                batch_plan
                #>>'{ingestion_plan,lightweight_multi_delta_fold_lifecycle_complete}'
            )::boolean,
            false
        );
    native_handoff_attached := native_record_authoritative;

    handoff_blocker := CASE
        WHEN NOT batch_ready
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        WHEN NOT preflight_ready
            THEN COALESCE(
                preflight->>'blocker',
                'sql_ledger_preflight_not_ready'
            )
        WHEN NOT native_handoff_attached
            THEN 'native_debt_lifecycle_authority_handoff_not_attached'
        ELSE 'none'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_authority_handoff_plan',
        'index_name', index_name::text,
        'generation_id', generation_id,
        'requested_max_rows', max_rows,
        'effective_max_rows', batch_plan->>'effective_max_rows',
        'semantic_bridge_configured', true,
        'native_debt_log_selection_ready', batch_ready,
        'sql_ledger_preflight_ready', preflight_ready,
        'native_lifecycle_preconditions_ready', lifecycle_ready,
        'native_debt_lifecycle_authority_handoff_attached',
            native_handoff_attached,
        'native_debt_lifecycle_authority_handoff_ready',
            lifecycle_ready AND native_handoff_attached,
        'maintenance_encoder_invocation_attached',
            maintenance_encoder_invocation_attached,
        'maintenance_encoder_failure_accounting_attached',
            maintenance_encoder_failure_accounting_attached,
        'query_time_encoder_invocation_attached',
            query_time_encoder_invocation_attached,
        'query_time_encoder_invocation_scope',
            COALESCE(
                batch_plan->>'query_time_encoder_invocation_scope',
                'sql_model_query_text_helper'
            ),
        'query_time_encoder_failure_accounting_attached',
            query_time_encoder_failure_accounting_attached,
        'c_spi_query_time_encoder_invocation_attached',
            c_spi_query_time_encoder_invocation_attached,
        'c_spi_query_time_encoder_invocation_scope',
            COALESCE(
                batch_plan->>'c_spi_query_time_encoder_invocation_scope',
                'ii42_model_encode_text_c_over_sql_encode'
            ),
        'c_spi_query_time_encoder_failure_accounting_attached',
            c_spi_query_time_encoder_failure_accounting_attached,
        'c_spi_query_time_encoder_failure_accounting_scope',
            batch_plan->>'c_spi_query_time_encoder_failure_accounting_scope',
        'index_am_query_time_encoder_invocation_attached',
            index_am_query_time_encoder_invocation_attached,
        'index_am_query_time_encoder_failure_accounting_attached',
            index_am_query_time_encoder_failure_accounting_attached,
        'encoder_failure_accounting_attached',
            maintenance_encoder_failure_accounting_attached,
        'final_c_index_am_posting_storage_attached', final_writer_attached,
        'sql_ledger_authoritative', true,
        'sql_ledger_authority_scope',
            'resolve_preflight_repair_and_row_locks',
        'native_record_stream_is_authoritative',
            native_record_authoritative,
        'native_record_stream_authority_scope',
            COALESCE(
                batch_plan->>'native_record_stream_authority_scope',
                'none'
            ),
        'native_record_selection_authority',
            COALESCE(
                batch_plan->>'native_record_selection_authority',
                'sql_debt_ledger'
            ),
        'remaining_direct_index_am_posting_blocker',
            CASE
                WHEN final_writer_attached
                THEN 'none'
                ELSE 'final_c_index_am_posting_storage_not_attached'
            END,
        'current_native_semantic_lifecycle_route',
            batch_plan->>'current_native_semantic_lifecycle_route',
        'current_worker_input_source',
            batch_plan->>'current_worker_input_source',
        'semantic_posting_materialization_target',
            batch_plan->>'semantic_posting_materialization_target',
        'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
        'batch_row_count',
            COALESCE((batch_plan->>'batch_row_count')::int4, 0),
        'preflight_matched_rows',
            COALESCE((preflight->>'matched_rows')::int4, 0),
        'preflight_missing_rows',
            COALESCE((preflight->>'missing_rows')::int4, 0),
        'handoff_blocker', handoff_blocker,
        'authority_handoff_blockers', jsonb_build_object(
            'sql_ledger_still_authoritative', true,
            'sql_ledger_authority_scope',
                'resolve_preflight_repair_and_row_locks',
            'native_record_stream_not_authoritative',
                NOT native_record_authoritative,
            'native_record_selection_authority_not_attached',
                NOT native_handoff_attached,
            'maintenance_encoder_failure_accounting_not_attached',
                NOT maintenance_encoder_failure_accounting_attached,
            'query_time_encoder_invocation_not_attached',
                NOT query_time_encoder_invocation_attached,
            'query_time_encoder_failure_accounting_not_attached',
                NOT query_time_encoder_failure_accounting_attached,
            'c_spi_query_time_encoder_invocation_not_attached',
                NOT c_spi_query_time_encoder_invocation_attached,
            'c_spi_query_time_encoder_failure_accounting_not_attached',
                NOT c_spi_query_time_encoder_failure_accounting_attached,
            'index_am_query_time_encoder_invocation_not_attached',
                NOT index_am_query_time_encoder_invocation_attached,
            'index_am_query_time_encoder_failure_accounting_not_attached',
                NOT index_am_query_time_encoder_failure_accounting_attached,
            'encoder_failure_accounting_not_attached',
                NOT maintenance_encoder_failure_accounting_attached,
            'final_c_index_am_posting_storage_not_attached',
                NOT final_writer_attached,
            'batch_not_ready', NOT batch_ready,
            'sql_ledger_preflight_not_ready', NOT preflight_ready
        ),
        'batch_plan', batch_plan,
        'sql_ledger_preflight', preflight
    );
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_ingestion_authority_handoff_plan(
    regclass,
    int4
) IS
$ii42_comment$
Return the A210 native semantic authority-handoff readiness profile for one
bounded native debt-log batch. The profile uses the native batch-state reader
and C/SPI SQL-ledger preflight to prove whether existing lifecycle pieces are
ready before final C/index-AM semantic posting ingestion is attached. It is a
non-mutating gate: SQL debt rows remain authoritative for resolve preflight,
repair, and row locks; query-time encoder invocation remains outside the index
AM; and the final posting writer remains explicitly unattached until those
pieces land. Native debt-log selection authority is reported separately from
SQL resolve authority so native-only maintenance can be considered attached
without over-claiming final C/index-AM posting storage.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_posting_writer_plan(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    batch_plan jsonb := '{}'::jsonb;
    preflight jsonb := '{}'::jsonb;
    query_encoder_status jsonb := '{}'::jsonb;
    semantic_bridge_configured boolean := false;
    batch_ready boolean := false;
    preflight_ready boolean := false;
    final_writer_attached boolean := false;
    sql_query_encoder_attached boolean := false;
    c_spi_query_encoder_attached boolean := false;
    sql_query_failure_accounting_attached boolean := false;
    c_spi_query_failure_accounting_attached boolean := false;
    index_am_query_encoder_attached boolean := false;
    index_am_query_failure_accounting_attached boolean := false;
    encoder_batch_contract_attached boolean := false;
    encoded_handoff_validator_attached boolean := false;
    resolve_preflight_c_attached boolean := false;
    resolve_batch_c_attached boolean := false;
    compact_payload_builder_attached boolean := false;
    merge_payload_builder_attached boolean := false;
    native_delta_store_attached boolean := false;
    native_tail_store_attached boolean := false;
    empty_tail_apply_attached boolean := false;
    append_merge_apply_attached boolean := false;
    encoded_worker_data_plane_attached boolean := false;
    encoded_data_plane_apply_ready boolean := false;
    lock_owned_encoded_data_plane_first_attached boolean := false;
    lock_owned_encoded_writer_attached boolean := false;
    encoded_data_plane_apply_blocker text := 'none';
    single_call_c_spi_writer_attached boolean := false;
    lock_owned_worker_writer_attached boolean := false;
    current_c_primitives_attached boolean := false;
    writer_ready boolean := false;
    writer_blocker text := 'none';
    status_error text;
BEGIN
    IF max_rows IS NOT NULL AND max_rows < 1 THEN
        RAISE EXCEPTION
            'ii42 native semantic posting writer max_rows must be >= 1';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    semantic_bridge_configured :=
        NULLIF(options->>'semantic_debt_table', '') IS NOT NULL
        AND NULLIF(generation_id, '') IS NOT NULL;

    IF semantic_bridge_configured IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_posting_writer_plan',
            'writer_contract_version',
                'A210.native_posting_writer_plan.v1',
            'index_name', index_name::text,
            'generation_id', generation_id,
            'requested_max_rows', max_rows,
            'semantic_bridge_configured', false,
            'writer_ready', false,
            'writer_blocker', 'semantic_bridge_unconfigured',
            'current_c_primitives_attached', false,
            'single_call_c_index_am_posting_writer_attached', false,
            'native_semantic_c_index_am_posting_ingestion_attached',
                false,
            'direct_native_semantic_posting_ingestion_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'semantic_bridge_unconfigured',
            'c_spi_query_time_encoder_failure_accounting_attached', false,
            'current_orchestration', 'semantic_bridge_unconfigured',
            'target_orchestration', 'single_c_index_am_posting_writer',
            'batch_plan', '{}'::jsonb,
            'sql_ledger_preflight', '{}'::jsonb
        );
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    batch_plan := ii42_model_semantic_native_ingestion_batch(
        index_name,
        max_rows
    );
    batch_ready := COALESCE(
        (batch_plan->>'record_stream_batch_ready')::boolean,
        false
    );

    IF batch_ready THEN
        preflight := ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            false
        );
        preflight_ready := COALESCE(
            (preflight->>'ready')::boolean,
            false
        );
    END IF;

    BEGIN
        query_encoder_status := ii42_model_query_encoder_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := SQLERRM;
        query_encoder_status := jsonb_build_object(
            'status_error',
            status_error,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'query_encoder_status_unavailable',
            'c_spi_query_time_encoder_failure_accounting_attached', false
        );
    END;

    encoded_handoff_validator_attached := to_regprocedure(
        'ii42_model_semantic_native_ingestion_' ||
        'encoded_handoff_profile(jsonb,jsonb,boolean)'
    ) IS NOT NULL;
    encoder_batch_contract_attached := to_regprocedure(
        'ii42_model_semantic_native_ingestion_' ||
        'encode_batch(regclass,jsonb,boolean)'
    ) IS NOT NULL;
    resolve_preflight_c_attached := to_regprocedure(
        'ii42_model_semantic_native_ingestion_' ||
        'resolve_preflight_c(regclass,regclass,text,jsonb,boolean)'
    ) IS NOT NULL;
    resolve_batch_c_attached := to_regprocedure(
        'ii42_model_semantic_native_ingestion_' ||
        'resolve_batch_c(regclass,regclass,text,jsonb,text,jsonb)'
    ) IS NOT NULL;
    compact_payload_builder_attached := to_regprocedure(
        'ii42_evidence_atom_build_compact_generation_from_docs(' ||
        'integer,text[],text[],integer[],integer[],text[],' ||
        'integer[],integer[],real[])'
    ) IS NOT NULL;
    merge_payload_builder_attached := to_regprocedure(
        'ii42_evidence_atom_merge_compact_generation(' ||
        'integer,bytea,integer[],text[],text[],integer[],' ||
        'text[],text[],integer[],text[],integer[],text[],' ||
        'text[],text[],integer[],integer[],text[],text[],' ||
        'text[],integer[],integer[],text[],integer[],' ||
        'integer[],real[])'
    ) IS NOT NULL;
    native_delta_store_attached := to_regprocedure(
        'ii42_index_native_semantic_delta_store' ||
        '(regclass,bytea,integer)'
    ) IS NOT NULL;
    native_tail_store_attached := to_regprocedure(
        'ii42_index_native_semantic_tail_store' ||
        '(regclass,bytea,integer,bytea,integer)'
    ) IS NOT NULL;
    single_call_c_spi_writer_attached := to_regprocedure(
        'ii42_model_semantic_native_posting_writer_apply(regclass,int4)'
    ) IS NOT NULL;
    lock_owned_worker_writer_attached := to_regprocedure(
        'ii42_model_semantic_native_posting_writer_apply_locked(regclass,int4)'
    ) IS NOT NULL;
    lock_owned_encoded_writer_attached := to_regprocedure(
        'ii42_model_semantic_native_posting_writer_apply_from_encoded_locked' ||
        '(regclass,jsonb,jsonb,int4)'
    ) IS NOT NULL;

    final_writer_attached := COALESCE(
        (
            batch_plan
            ->>'native_semantic_c_index_am_posting_ingestion_attached'
        )::boolean,
        false
    );
    sql_query_encoder_attached := COALESCE(
        (
            query_encoder_status
            ->>'sql_query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    c_spi_query_encoder_attached := COALESCE(
        (
            query_encoder_status
            ->>'c_spi_query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    sql_query_failure_accounting_attached := COALESCE(
        (
            query_encoder_status
            ->>'sql_query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    c_spi_query_failure_accounting_attached := COALESCE(
        (
            query_encoder_status
            ->>'c_spi_query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    index_am_query_encoder_attached := COALESCE(
        (
            query_encoder_status
            ->>'index_am_query_time_encoder_invocation_attached'
        )::boolean,
        false
    );
    index_am_query_failure_accounting_attached := COALESCE(
        (
            query_encoder_status
            ->>'index_am_query_time_encoder_failure_accounting_attached'
        )::boolean,
        false
    );
    empty_tail_apply_attached := COALESCE(
        (
            batch_plan
            ->>'direct_native_semantic_empty_tail_apply_attached'
        )::boolean,
        false
    );
    append_merge_apply_attached := COALESCE(
        (
            batch_plan
            ->>'direct_native_semantic_append_merge_apply_attached'
        )::boolean,
        false
    );
    encoded_worker_data_plane_attached := COALESCE(
        (
            batch_plan
            ->>'native_semantic_encoded_worker_data_plane_attached'
        )::boolean,
        false
    );
    current_c_primitives_attached :=
        encoded_handoff_validator_attached
        AND encoder_batch_contract_attached
        AND resolve_preflight_c_attached
        AND resolve_batch_c_attached
        AND compact_payload_builder_attached
        AND merge_payload_builder_attached
        AND native_delta_store_attached
        AND native_tail_store_attached
        AND empty_tail_apply_attached
        AND append_merge_apply_attached
        AND encoded_worker_data_plane_attached;
    encoded_data_plane_apply_ready :=
        batch_ready
        AND preflight_ready
        AND current_c_primitives_attached;
    lock_owned_encoded_data_plane_first_attached :=
        lock_owned_worker_writer_attached
        AND lock_owned_encoded_writer_attached
        AND encoded_data_plane_apply_ready;
    encoded_data_plane_apply_blocker := CASE
        WHEN encoded_data_plane_apply_ready THEN 'none'
        WHEN NOT batch_ready
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        WHEN NOT preflight_ready
            THEN COALESCE(preflight->>'blocker', 'sql_preflight_not_ready')
        WHEN NOT encoded_handoff_validator_attached
            THEN 'encoded_handoff_validator_not_attached'
        WHEN NOT encoder_batch_contract_attached
            THEN 'encoder_batch_contract_not_attached'
        WHEN NOT resolve_preflight_c_attached
            THEN 'resolve_preflight_c_not_attached'
        WHEN NOT resolve_batch_c_attached
            THEN 'resolve_batch_c_not_attached'
        WHEN NOT compact_payload_builder_attached
            THEN 'compact_payload_builder_not_attached'
        WHEN NOT merge_payload_builder_attached
            THEN 'merge_payload_builder_not_attached'
        WHEN NOT native_delta_store_attached
            THEN 'native_delta_store_not_attached'
        WHEN NOT native_tail_store_attached
            THEN 'native_tail_store_not_attached'
        WHEN NOT empty_tail_apply_attached
            THEN 'empty_tail_apply_not_attached'
        WHEN NOT append_merge_apply_attached
            THEN 'append_merge_apply_not_attached'
        WHEN NOT encoded_worker_data_plane_attached
            THEN 'encoded_worker_data_plane_not_attached'
        ELSE 'encoded_data_plane_not_ready'
    END;
    writer_ready :=
        batch_ready
        AND preflight_ready
        AND current_c_primitives_attached
        AND final_writer_attached;

    writer_blocker := CASE
        WHEN NOT batch_ready
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        WHEN NOT preflight_ready
            THEN COALESCE(preflight->>'blocker', 'sql_preflight_not_ready')
        WHEN NOT current_c_primitives_attached
            THEN 'native_c_primitives_incomplete'
        WHEN NOT final_writer_attached
            THEN 'single_call_c_index_am_posting_writer_not_attached'
        ELSE 'none'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_posting_writer_plan',
        'writer_contract_version', 'A210.native_posting_writer_plan.v1',
        'index_name', index_name::text,
        'generation_id', generation_id,
        'requested_max_rows', max_rows,
        'effective_max_rows', batch_plan->>'effective_max_rows',
        'semantic_bridge_configured', true,
        'native_debt_log_selection_ready', batch_ready,
        'sql_ledger_preflight_ready', preflight_ready,
        'sql_ledger_authoritative', true,
        'sql_ledger_authority_scope',
            'resolve_preflight_repair_and_row_locks',
        'native_record_stream_is_authoritative',
            COALESCE(
                (
                    batch_plan
                    ->>'native_record_stream_is_authoritative'
                )::boolean,
                false
            ),
        'current_c_primitives_attached', current_c_primitives_attached,
        'encoded_handoff_validator_attached',
            encoded_handoff_validator_attached,
        'encoder_batch_contract_attached',
            encoder_batch_contract_attached,
        'resolve_preflight_c_attached', resolve_preflight_c_attached,
        'resolve_batch_c_attached', resolve_batch_c_attached,
        'compact_payload_builder_attached',
            compact_payload_builder_attached,
        'merge_payload_builder_attached', merge_payload_builder_attached,
        'native_delta_store_attached', native_delta_store_attached,
        'native_tail_store_attached', native_tail_store_attached,
        'empty_tail_apply_attached', empty_tail_apply_attached,
        'append_merge_apply_attached', append_merge_apply_attached,
        'encoded_worker_data_plane_attached',
            encoded_worker_data_plane_attached
    ) || jsonb_build_object(
        'encoded_native_data_plane_apply_ready',
            encoded_data_plane_apply_ready,
        'encoded_native_data_plane_apply_blocker',
            encoded_data_plane_apply_blocker,
        'single_call_c_spi_native_posting_writer_attached',
            single_call_c_spi_writer_attached,
        'single_call_c_spi_native_posting_writer_contract',
            CASE
                WHEN single_call_c_spi_writer_attached
                THEN 'A210.native_posting_writer_apply.v1'
                ELSE NULL
            END,
        'lock_owned_worker_posting_writer_attached',
            lock_owned_worker_writer_attached,
        'lock_owned_worker_posting_writer_contract',
            CASE
                WHEN lock_owned_worker_writer_attached
                THEN 'A210.native_posting_writer_apply_locked.v1'
                ELSE NULL
            END,
        'lock_owned_encoded_data_plane_first_attached',
            lock_owned_encoded_data_plane_first_attached,
        'lock_owned_encoded_posting_writer_attached',
            lock_owned_encoded_writer_attached,
        'lock_owned_encoded_posting_writer_contract',
            CASE
                WHEN lock_owned_encoded_writer_attached
                THEN 'A210.native_posting_writer_apply_from_encoded_locked.v1'
                ELSE NULL
            END,
        'lock_owned_encoded_data_plane_first_contract',
            CASE
                WHEN lock_owned_encoded_data_plane_first_attached
                THEN 'A210.lock_owned_encoded_native_page_apply_first.v1'
                ELSE NULL
            END,
        'fallback_to_semantic_debt_maintain_internal_attached',
            lock_owned_worker_writer_attached,
        'sql_query_time_encoder_invocation_attached',
            sql_query_encoder_attached,
        'c_spi_query_time_encoder_invocation_attached',
            c_spi_query_encoder_attached,
        'c_spi_query_time_encoder_invocation_scope',
            query_encoder_status
            ->>'c_spi_query_time_encoder_invocation_scope',
        'sql_query_time_encoder_failure_accounting_attached',
            sql_query_failure_accounting_attached,
        'c_spi_query_time_encoder_failure_accounting_attached',
            c_spi_query_failure_accounting_attached,
        'c_spi_query_time_encoder_failure_accounting_scope',
            query_encoder_status
            ->>'c_spi_query_time_encoder_failure_accounting_scope',
        'index_am_query_time_encoder_invocation_attached',
            index_am_query_encoder_attached,
        'index_am_query_time_encoder_failure_accounting_attached',
            index_am_query_failure_accounting_attached,
        'single_call_c_index_am_posting_writer_attached',
            final_writer_attached,
        'final_c_index_am_posting_writer_attached',
            final_writer_attached,
        'final_c_index_am_posting_writer_blocker',
            CASE
                WHEN final_writer_attached THEN 'none'
                ELSE 'single_call_c_index_am_posting_writer_not_attached'
            END,
        'writer_contract_gap',
            CASE
                WHEN final_writer_attached THEN 'none'
                ELSE 'final_c_index_am_posting_writer_not_attached'
            END,
        'final_writer_migration_target',
            'single_c_index_am_posting_writer',
        'native_semantic_c_index_am_posting_ingestion_attached',
            final_writer_attached,
        'direct_native_semantic_posting_ingestion_attached',
            final_writer_attached,
        'writer_ready', writer_ready,
        'writer_blocker', writer_blocker,
        'current_orchestration',
            CASE
                WHEN single_call_c_spi_writer_attached
                THEN 'c_spi_native_posting_writer_over_c_primitives'
                ELSE 'plpgsql_sql_control_plane_over_c_primitives'
            END,
        'target_orchestration', 'single_c_index_am_posting_writer',
        'writer_step_contract', jsonb_build_object(
            'current_single_call_entrypoint',
                CASE
                    WHEN single_call_c_spi_writer_attached
                    THEN 'ii42_model_semantic_native_posting_writer_apply'
                    ELSE NULL
                END,
            'current_worker_lock_owned_entrypoint',
                CASE
                    WHEN lock_owned_worker_writer_attached
                    THEN 'ii42_model_semantic_native_posting_writer_apply_locked'
                    ELSE NULL
                END,
            'current_batch_selection',
                'native_semantic_debt_log_batch_state',
            'current_encode_or_handoff',
                'shared_encoder_batch_or_pre_encoded_worker_records',
            'current_lock_owned_apply_preference',
                CASE
                    WHEN lock_owned_encoded_data_plane_first_attached
                    THEN 'encoded_native_page_apply_before_internal_maintain'
                    ELSE 'internal_maintain_fallback_only'
                END,
            'current_payload_builder',
                'c_compact_generation_builders',
            'current_page_store',
                'c_native_semantic_page_store',
            'current_resolve',
                'c_spi_semantic_debt_batch_resolve',
            'remaining_step',
                'single_c_index_am_posting_writer'
        ),
        'remaining_writer_scope', jsonb_build_array(
            'move encoder invocation into worker/index-AM boundary',
            'move query-time encoder failure accounting fully into index-AM boundary',
            'replace C/SPI writer entrypoint with one C/index-AM writer call',
            'store final semantic postings through index-AM writer'
        ),
        'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
        'batch_row_count',
            COALESCE((batch_plan->>'batch_row_count')::int4, 0),
        'preflight_matched_rows',
            COALESCE((preflight->>'matched_rows')::int4, 0),
        'preflight_missing_rows',
            COALESCE((preflight->>'missing_rows')::int4, 0),
        'batch_plan', batch_plan,
        'sql_ledger_preflight', preflight,
        'query_encoder_status', query_encoder_status,
        'status_error', status_error
    ) || jsonb_build_object(
        'native_record_stream_authority_scope',
            COALESCE(
                batch_plan->>'native_record_stream_authority_scope',
                'none'
            ),
        'native_record_selection_authority',
            COALESCE(
                batch_plan->>'native_record_selection_authority',
                'sql_debt_ledger'
            ),
        'current_native_semantic_lifecycle_route',
            batch_plan->>'current_native_semantic_lifecycle_route',
        'current_worker_input_source',
            batch_plan->>'current_worker_input_source',
        'semantic_posting_materialization_target',
            batch_plan->>'semantic_posting_materialization_target'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_posting_writer_plan(
    regclass,
    int4
) IS
$ii42_comment$
Return the A210 native semantic posting-writer contract for a bounded debt-log
batch. This is a non-mutating readiness profile for the remaining direct
C/index-AM posting writer: it proves the current C primitives are present,
reports SQL-ledger preflight readiness, and keeps the single-call final writer
flag false until SQL orchestration is replaced by index-AM writer code.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
    index_name regclass,
    batch_plan jsonb,
    encoded_records jsonb,
    impact_head_size int4,
    raise_on_error boolean
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    empty_encoded_apply jsonb := '{}'::jsonb;
    merge_encoded_apply jsonb := '{}'::jsonb;
    encoded_apply jsonb := '{}'::jsonb;
    after_native_state jsonb := '{}'::jsonb;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    encoded_apply_reason text := 'encoded_data_plane_not_applied';
    encoded_apply_error text;
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native posting writer impact_head_size must be >= 1';
    END IF;
    IF COALESCE(batch_plan->>'operation', '')
        <> 'semantic_native_ingestion_batch_plan' THEN
        RAISE EXCEPTION
            'ii42 encoded native posting writer received invalid batch plan';
    END IF;
    IF COALESCE(batch_plan->>'index_name', '') <> index_name::text THEN
        RAISE EXCEPTION
            'ii42 encoded native posting writer index mismatch: % vs %',
            batch_plan->>'index_name',
            index_name::text;
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 encoded native posting writer locked apply requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the locked encoded posting-writer helper, or use '
                || 'ii42_model_semantic_native_posting_writer_apply(index).';
    END IF;

    IF COALESCE(
        (batch_plan->>'record_stream_batch_ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        encoded_apply_reason := COALESCE(
            batch_plan->>'batch_blocker',
            'batch_not_ready'
        );
    ELSE
        BEGIN
            empty_encoded_apply :=
                ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded(
                    index_name,
                    batch_plan,
                    COALESCE(encoded_records, '[]'::jsonb),
                    effective_head_size
                );

            IF COALESCE(
                (empty_encoded_apply->>'applied')::boolean,
                false
            ) THEN
                encoded_apply := empty_encoded_apply;
                encoded_apply_reason :=
                    'native_empty_tail_apply_from_encoded_converged';
            ELSE
                merge_encoded_apply :=
                    ii42_model_semantic_native_ingestion_apply_merge_from_encoded(
                        index_name,
                        batch_plan,
                        COALESCE(encoded_records, '[]'::jsonb),
                        effective_head_size
                    );
                IF COALESCE(
                    (merge_encoded_apply->>'applied')::boolean,
                    false
                ) THEN
                    encoded_apply := merge_encoded_apply;
                    encoded_apply_reason :=
                        'native_append_merge_apply_from_encoded_converged';
                ELSE
                    encoded_apply_reason := COALESCE(
                        merge_encoded_apply->>'apply_blocker',
                        empty_encoded_apply->>'apply_blocker',
                        'encoded_data_plane_not_applied'
                    );
                END IF;
            END IF;
        EXCEPTION WHEN others THEN
            IF raise_on_error THEN
                RAISE;
            END IF;
            encoded_apply_error := SQLERRM;
            encoded_apply_reason := 'encoded_data_plane_error';
        END;
    END IF;

    after_native_state := ii42_generation_cache_state_json(index_name);

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation',
            'semantic_native_posting_writer_apply_from_encoded_locked',
        'writer_contract_version',
            'A210.native_posting_writer_apply_from_encoded_locked.v1',
        'writer_entrypoint',
            'sql_locked_native_posting_writer_apply_from_encoded',
        'index_name', index_name::text,
        'requested_impact_head_size', impact_head_size,
        'effective_impact_head_size', effective_head_size,
        'raise_on_error', raise_on_error,
        'caller_must_hold_maintenance_lock', true,
        'maintenance_lock_acquired', true,
        'maintenance_lock_source', 'caller_owned_maintenance_lock',
        'maintenance_lock_released', false,
        'maintenance_lock_release_route', 'caller_retains_lock',
        'encoded_input_contract',
            'A210.native_ingestion_encoded_records.v1',
        'worker_handoff_contract',
            'A210.encoded_native_page_apply.v1',
        'encoded_records_input_count',
            CASE
                WHEN jsonb_typeof(COALESCE(encoded_records, '[]'::jsonb))
                    = 'array'
                    THEN jsonb_array_length(
                        COALESCE(encoded_records, '[]'::jsonb)
                    )
                ELSE 0
            END,
        'applied',
            COALESCE((encoded_apply->>'applied')::boolean, false),
        'reason', encoded_apply_reason,
        'error', encoded_apply_error,
        'direct_empty_tail_apply_used',
            COALESCE(
                (empty_encoded_apply->>'applied')::boolean,
                false
            ),
        'direct_merge_apply_used',
            COALESCE(
                (merge_encoded_apply->>'applied')::boolean,
                false
            ),
        'native_record_stream_batch_consumed',
            COALESCE((encoded_apply->>'applied')::boolean, false),
        'applied_batch_manifest_sha256',
            COALESCE(
                encoded_apply->>'batch_manifest_sha256',
                batch_plan->>'batch_manifest_sha256'
            )
    ) || jsonb_build_object(
        'lock_owned_native_page_validation_checked', true,
        'lock_owned_native_page_validation_source',
            'ii42_generation_cache_state_json_after_lock_owned_apply',
        'lock_owned_native_semantic_delta_present',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_delta,present}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_delta_valid',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_delta,valid}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_debt_log_present',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_debt,log_present}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_debt_log_valid',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_debt,log_valid}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_tombstone_present',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_tombstone,present}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_tombstone_valid',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_tombstone,valid}'
                )::boolean,
                false
            ),
        'lock_owned_native_page_validation',
            jsonb_build_object(
                'native_semantic_delta',
                    after_native_state->'native_semantic_delta',
                'native_semantic_debt',
                    after_native_state->'native_semantic_debt',
                'native_semantic_tombstone',
                    after_native_state->'native_semantic_tombstone'
            ),
        'semantic_posting_materialization_route', CASE
            WHEN empty_encoded_apply->>'operation'
                = 'semantic_native_ingestion_apply_empty_tail_from_encoded'
                AND COALESCE(
                    (empty_encoded_apply->>'applied')::boolean,
                    false
                )
                THEN 'native_semantic_empty_tail_apply_from_encoded'
            WHEN merge_encoded_apply->>'operation'
                = 'semantic_native_ingestion_apply_merge_from_encoded'
                AND COALESCE(
                    (merge_encoded_apply->>'applied')::boolean,
                    false
                )
                THEN 'native_semantic_append_merge_apply_from_encoded'
            ELSE 'none'
        END,
        'native_execution_profile',
            COALESCE(
                encoded_apply->'native_execution_profile',
                '{}'::jsonb
            ),
        'encoded_apply', encoded_apply,
        'direct_empty_tail_apply', empty_encoded_apply,
        'direct_merge_apply', merge_encoded_apply,
        'batch_plan', batch_plan
    );
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
    regclass,
    jsonb,
    jsonb,
    int4,
    boolean
) IS
$ii42_comment$
Run the A210 pre-encoded native page writer while the caller already owns the
per-index maintenance lock. `raise_on_error=false` is the worker/default mode
used before falling back to internal debt maintenance; `raise_on_error=true` is
for explicit public pre-encoded writer calls that must preserve strict bad-input
errors while still using the same lock-owned encoded data-plane seam.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
    index_name regclass,
    batch_plan jsonb,
    encoded_records jsonb,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE sql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
    SELECT ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
        index_name,
        batch_plan,
        encoded_records,
        impact_head_size,
        false
    );
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
    regclass,
    jsonb,
    jsonb,
    int4
) IS
$ii42_comment$
Run the A210 pre-encoded native page writer while the caller already owns the
per-index maintenance lock. This isolates the lock-owned encoded data-plane seam
used by workers and by `ii42_model_semantic_native_posting_writer_apply_locked`.
It still uses the current SQL/C-primitive orchestration and keeps the final
C/index-AM writer explicitly unattached.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_posting_writer_apply_locked(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    before_plan jsonb;
    native_debt_log_repair_sync jsonb := '{}'::jsonb;
    batch_plan jsonb := '{}'::jsonb;
    encode_batch jsonb := '{}'::jsonb;
    encoded_records jsonb := '[]'::jsonb;
    empty_encoded_apply jsonb := '{}'::jsonb;
    merge_encoded_apply jsonb := '{}'::jsonb;
    encoded_apply jsonb := '{}'::jsonb;
    maintain_result jsonb := '{}'::jsonb;
    after_plan jsonb;
    after_native_state jsonb := '{}'::jsonb;
    encoded_apply_attempted boolean := false;
    encoded_apply_used boolean := false;
    fallback_to_internal boolean := false;
    encoded_apply_reason text := 'not_attempted';
    encoded_apply_error text;
    native_debt_log_repaired_before_apply boolean := false;
BEGIN
    IF max_rows IS NOT NULL AND max_rows < 1 THEN
        RAISE EXCEPTION
            'ii42 native semantic posting writer max_rows must be >= 1';
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 native semantic posting writer locked apply requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the locked posting-writer helper, or use '
                || 'ii42_model_semantic_native_posting_writer_apply(index).';
    END IF;

    before_plan := ii42_model_semantic_native_posting_writer_plan(
        index_name,
        max_rows
    );
    IF COALESCE(
        (
            before_plan
            #>>'{batch_plan,native_record_stream_consistent}'
        )::boolean,
        true
    ) IS DISTINCT FROM true THEN
        native_debt_log_repair_sync :=
            ii42_model_semantic_debt_sync_configured_native_counters(
                index_name
            );
        native_debt_log_repaired_before_apply := true;
        before_plan := ii42_model_semantic_native_posting_writer_plan(
            index_name,
            max_rows
        );
    END IF;
    batch_plan := COALESCE(before_plan->'batch_plan', '{}'::jsonb);

    IF COALESCE(
        (before_plan->>'semantic_bridge_configured')::boolean,
        false
    ) THEN
        IF COALESCE(
            (batch_plan->>'record_stream_batch_ready')::boolean,
            false
        ) THEN
            encoded_apply_attempted := true;
            encoded_apply_reason := 'encoded_data_plane_not_applied';

            BEGIN
                encode_batch :=
                    ii42_model_semantic_native_ingestion_encode_batch(
                        index_name,
                        batch_plan,
                        false
                    );
                encoded_records := COALESCE(
                    encode_batch->'encoded_records',
                    '[]'::jsonb
                );

                IF COALESCE(
                    (encode_batch->>'encode_failed_rows')::int4,
                    0
                ) = 0 THEN
                    encoded_apply :=
                        ii42_model_semantic_native_posting_writer_apply_from_encoded_locked(
                            index_name,
                            batch_plan,
                            encoded_records,
                            128
                        );
                    empty_encoded_apply := COALESCE(
                        encoded_apply->'direct_empty_tail_apply',
                        '{}'::jsonb
                    );
                    merge_encoded_apply := COALESCE(
                        encoded_apply->'direct_merge_apply',
                        '{}'::jsonb
                    );
                    encoded_apply_used := COALESCE(
                        (encoded_apply->>'applied')::boolean,
                        false
                    );
                    encoded_apply_reason := COALESCE(
                        encoded_apply->>'reason',
                        'encoded_data_plane_not_applied'
                    );
                ELSE
                    encoded_apply_reason := 'encoded_rows_failed';
                END IF;
            EXCEPTION WHEN others THEN
                encoded_apply_error := SQLERRM;
                encoded_apply_reason := 'encoded_data_plane_error';
            END;
        ELSE
            encoded_apply_reason := COALESCE(
                batch_plan->>'batch_blocker',
                before_plan->>'writer_blocker',
                'batch_not_ready'
            );
        END IF;

        IF encoded_apply_used THEN
            maintain_result := jsonb_build_object(
                'api_version', 'A210',
                'operation', 'semantic_debt_maintain',
                'maintained', true,
                'reason', encoded_apply_reason,
                'native_only_semantic_delta', true,
                'semantic_debt_input_source',
                    'native_semantic_debt_log_batch_state',
                'native_semantic_debt_log_records_consumed', true,
                'native_semantic_debt_log_batch_state_consumed', true,
                'native_semantic_debt_log_repaired_before_consume',
                    native_debt_log_repaired_before_apply,
                'native_semantic_debt_log_repair_sync',
                    native_debt_log_repair_sync,
                'native_maintenance_batch_state_refreshed_before_apply',
                    true,
                'native_maintenance_batch_state',
                    (batch_plan - 'records') || jsonb_build_object(
                        'batch_manifest_sha256',
                            batch_plan->>'batch_manifest_sha256'
                    ),
                'processed_rows',
                    COALESCE((batch_plan->>'batch_row_count')::int4, 0),
                'resolved_rows',
                    COALESCE(
                        (
                            encoded_apply
                            #>>'{encoded_apply,resolved_rows}'
                        )::int4,
                        0
                    ),
                'encoded_rows',
                    COALESCE(
                        (
                            encoded_apply
                            #>>'{encoded_apply,encoded_rows}'
                        )::int4,
                        0
                    ),
                'delete_rows',
                    COALESCE(
                        (
                            encoded_apply
                            #>>'{encoded_apply,delete_rows}'
                        )::int4,
                        0
                    ),
                'replace_rows',
                    COALESCE(
                        (
                            encoded_apply
                            #>>'{encoded_apply,replace_rows}'
                        )::int4,
                        0
                    ),
                'native_tombstone_rows',
                    COALESCE(
                        (
                            encoded_apply
                            #>>'{encoded_apply,native_tombstone_records}'
                        )::int4,
                        0
                    ),
                'semantic_delta_materialization_source',
                    encoded_apply->>'semantic_posting_materialization_route',
                'native_semantic_delta_present_after_publish', true,
                'semantic_delta_publish',
                    COALESCE(encoded_apply->'encoded_apply', encoded_apply),
                'native_execution_profile',
                    COALESCE(
                        encoded_apply->'native_execution_profile',
                        '{}'::jsonb
                    )
            );
        ELSE
            fallback_to_internal := true;
            maintain_result := ii42_model_semantic_debt_maintain_internal(
                index_name,
                max_rows,
                true
            );
        END IF;

        IF native_debt_log_repaired_before_apply THEN
            maintain_result := maintain_result || jsonb_build_object(
                'native_semantic_debt_log_repaired_before_consume', true,
                'native_semantic_debt_log_repair_sync',
                    native_debt_log_repair_sync
            );
            IF COALESCE(
                (maintain_result->>'maintained')::boolean,
                false
            ) IS DISTINCT FROM true
                AND maintain_result->>'reason' = 'no_pending'
            THEN
                maintain_result := maintain_result || jsonb_build_object(
                    'maintained', true,
                    'reason', 'native_semantic_debt_log_repaired'
                );
            END IF;
        END IF;
    END IF;

    after_plan := ii42_model_semantic_native_posting_writer_plan(
        index_name,
        max_rows
    );
    after_native_state := ii42_generation_cache_state_json(index_name);

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_posting_writer_apply_locked',
        'writer_contract_version',
            'A210.native_posting_writer_apply_locked.v1',
        'writer_entrypoint',
            'sql_locked_native_posting_writer_apply',
        'index_name', index_name::text,
        'requested_max_rows', max_rows,
        'maintained',
            COALESCE((maintain_result->>'maintained')::boolean, false),
        'applied',
            COALESCE((maintain_result->>'maintained')::boolean, false),
        'reason', CASE
            WHEN COALESCE(
                (before_plan->>'semantic_bridge_configured')::boolean,
                false
            )
            THEN COALESCE(maintain_result->>'reason', 'unknown')
            ELSE before_plan->>'writer_blocker'
        END,
        'caller_must_hold_maintenance_lock', true,
        'maintenance_lock_acquired', true,
        'maintenance_lock_source', 'caller_owned_maintenance_lock',
        'single_call_c_spi_native_posting_writer_attached', true,
        'single_call_c_spi_native_posting_writer_contract',
            'A210.native_posting_writer_apply_locked.v1',
        'single_call_c_index_am_posting_writer_attached', false,
        'final_c_index_am_posting_writer_attached', false,
        'final_c_index_am_posting_writer_blocker',
            'single_call_c_index_am_posting_writer_not_attached',
        'writer_contract_gap',
            'final_c_index_am_posting_writer_not_attached',
        'final_writer_migration_target',
            'single_c_index_am_posting_writer',
        'current_orchestration',
            'caller_locked_posting_writer_over_c_primitives',
        'target_orchestration', 'single_c_index_am_posting_writer',
        'sql_ledger_authoritative', true,
        'sql_ledger_authority_scope',
            COALESCE(
                before_plan->>'sql_ledger_authority_scope',
                'resolve_preflight_repair_and_row_locks'
            ),
        'sql_ledger_preflight_resolver',
            before_plan#>>'{sql_ledger_preflight,resolver}',
        'native_record_stream_is_authoritative',
            COALESCE(
                (
                    before_plan->>'native_record_stream_is_authoritative'
                )::boolean,
                false
            ),
        'native_record_stream_authority_scope',
            COALESCE(
                before_plan->>'native_record_stream_authority_scope',
                before_plan#>>'{batch_plan,native_record_stream_authority_scope}',
                'none'
            ),
        'native_record_selection_authority',
            COALESCE(
                before_plan->>'native_record_selection_authority',
                before_plan#>>'{batch_plan,native_record_selection_authority}',
                'sql_debt_ledger'
            ),
        'native_record_stream_batch_consumed',
            COALESCE(
                (
                    maintain_result
                    ->>'native_semantic_debt_log_batch_state_consumed'
                )::boolean,
                false
            ),
        'applied_batch_manifest_sha256',
            COALESCE(
                maintain_result
                    #>>'{native_maintenance_batch_state,batch_manifest_sha256}',
                before_plan->>'batch_manifest_sha256'
            ),
        'before_batch_manifest_sha256',
            before_plan->>'batch_manifest_sha256',
        'after_batch_manifest_sha256',
            after_plan->>'batch_manifest_sha256',
        'semantic_posting_materialization_target',
            COALESCE(
                before_plan->>'semantic_posting_materialization_target',
                before_plan
                    #>>'{batch_plan,semantic_posting_materialization_target}',
                'native_semantic_pages'
            ),
        'semantic_posting_materialization_route',
            COALESCE(
                maintain_result->>'semantic_posting_materialization_route',
                maintain_result->>'semantic_delta_materialization_source',
                'none'
            )
    ) || jsonb_build_object(
        'lock_owned_native_page_validation_checked', true,
        'lock_owned_native_page_validation_source',
            'ii42_generation_cache_state_json_after_lock_owned_apply',
        'lock_owned_native_semantic_delta_present',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_delta,present}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_delta_valid',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_delta,valid}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_debt_log_present',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_debt,log_present}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_debt_log_valid',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_debt,log_valid}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_tombstone_present',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_tombstone,present}'
                )::boolean,
                false
            ),
        'lock_owned_native_semantic_tombstone_valid',
            COALESCE(
                (
                    after_native_state
                    #>>'{native_semantic_tombstone,valid}'
                )::boolean,
                false
            ),
        'lock_owned_native_page_validation',
            jsonb_build_object(
                'native_semantic_delta',
                    after_native_state->'native_semantic_delta',
                'native_semantic_debt',
                    after_native_state->'native_semantic_debt',
                'native_semantic_tombstone',
                    after_native_state->'native_semantic_tombstone'
            ),
        'lock_owned_encoded_data_plane_attempted', encoded_apply_attempted,
        'lock_owned_encoded_data_plane_used', encoded_apply_used,
        'lock_owned_encoded_apply_reason', encoded_apply_reason,
        'lock_owned_encoded_apply_error', encoded_apply_error,
        'lock_owned_encoded_empty_apply', empty_encoded_apply,
        'lock_owned_encoded_merge_apply', merge_encoded_apply,
        'lock_owned_encode_batch', encode_batch,
        'native_semantic_debt_log_repaired_before_apply',
            native_debt_log_repaired_before_apply,
        'native_semantic_debt_log_repair_sync',
            native_debt_log_repair_sync,
        'fallback_to_semantic_debt_maintain_internal', fallback_to_internal,
        'writer_ready_after',
            COALESCE((after_plan->>'writer_ready')::boolean, false),
        'writer_blocker_after',
            COALESCE(
                after_plan->>'writer_blocker',
                'posting_writer_plan_unavailable'
            ),
        'native_execution_profile',
            COALESCE(
                maintain_result->'native_execution_profile',
                '{}'::jsonb
            ),
        'semantic_delta_error', maintain_result->>'semantic_delta_error',
        'semantic_delta_publish', maintain_result->'semantic_delta_publish',
        'maintain_result', maintain_result,
        'before_plan', before_plan,
        'after_plan', after_plan
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_posting_writer_apply_locked(
    regclass,
    int4
) IS
$ii42_comment$
Run the A210 native semantic posting-writer contract when the caller already
owns the per-index maintenance lock. C workers use this lock-owned bridge so
worker-driven native semantic convergence and manual writer calls report the
same writer-level lifecycle contract without recursively taking the lock.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_posting_writer_apply(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_native_posting_writer_apply'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_semantic_native_posting_writer_apply(
    regclass,
    int4
) IS
$ii42_comment$
Run the current A210 native semantic posting-writer entrypoint as one C/SPI
call. This is the migration seam for the final C/index-AM writer: the C wrapper
takes the normal per-index maintenance lock, delegates to the lock-owned native
posting-writer bridge, reuses the validated native debt-log batch, C/SPI
preflight/resolve helpers, compact payload builders, and native page stores, and
reports the before/after writer plan. It deliberately keeps
single_call_c_index_am_posting_writer_attached=false until this C/SPI entrypoint
is replaced by index-AM writer code.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_posting_writer_apply_from_encoded(
    index_name regclass,
    encoded_records jsonb,
    max_rows int4 DEFAULT NULL,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_native_posting_writer_apply_from_encoded'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION
ii42_model_semantic_native_posting_writer_apply_from_encoded(
    regclass,
    jsonb,
    int4,
    int4
) IS
$ii42_comment$
Run the A210 pre-encoded worker data-plane through the native posting-writer
entrypoint. The C/SPI wrapper takes the normal maintenance lock, derives the
bounded native debt-log batch, tries the empty-tail and append/merge
`*_from_encoded` native page apply helpers, releases the lock, and returns the
same writer-level handoff contract. This keeps pre-encoded worker rows behind
the posting-writer seam while the final C/index-AM writer is still unattached.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_resolve_batch_c(
    debt_table regclass,
    index_name regclass,
    generation_id text,
    batch_plan jsonb,
    maintained_by text,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_native_ingestion_resolve_batch_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_resolve_batch_c(
    regclass,
    regclass,
    text,
    jsonb,
    text,
    jsonb
) IS
$ii42_comment$
C/SPI implementation of the A210 native semantic debt-row batch state
transition. Direct native page apply paths call this only after payload storage
has succeeded and the same batch has passed locked preflight, so the SQL debt
ledger and native debt-log stream remain the authoritative lifecycle controls.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_resolve_batch(
    debt_table regclass,
    index_name regclass,
    batch_plan jsonb,
    maintained_by text,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
BEGIN
    IF NULLIF(maintained_by, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 native semantic resolve batch maintained_by is required';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    RETURN ii42_model_semantic_native_ingestion_resolve_batch_c(
        debt_table,
        index_name,
        generation_id,
        batch_plan,
        maintained_by,
        COALESCE(metadata, '{}'::jsonb)
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_resolve_batch(
    regclass,
    regclass,
    jsonb,
    text,
    jsonb
) IS
$ii42_comment$
Resolve all SQL semantic debt rows consumed by one A210 native semantic page
apply batch. This is the public wrapper around the C/SPI batch updater; it keeps
the API shape close to the existing PL/pgSQL lifecycle functions while avoiding
per-row resolve calls on the native direct-apply hot path.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_build_payload_from_encoded(
    index_name regclass,
    batch_plan jsonb,
    encoded_records jsonb,
    impact_head_size int4 DEFAULT 128,
    allow_partial boolean DEFAULT false
)
RETURNS TABLE(
    generation bytea,
    generation_validation text,
    encoded_rows int4,
    delete_rows int4,
    replace_rows int4,
    payload_rows int4,
    native_doc_map jsonb,
    native_doc_map_records int4
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    handoff_profile jsonb := '{}'::jsonb;
    expected_rows int4 := 0;
    invalid_rows int4 := 0;
    unmatched_rows int4 := 0;
    duplicate_rows int4 := 0;
    missing_rows int4 := 0;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic ingestion impact_head_size must be positive';
    END IF;

    handoff_profile :=
        ii42_model_semantic_native_ingestion_encoded_handoff_profile(
            batch_plan,
            COALESCE(encoded_records, '[]'::jsonb),
            allow_partial
        );

    SELECT
        COALESCE((handoff_profile->>'expected_rows')::int4, 0),
        COALESCE((handoff_profile->>'invalid_rows')::int4, 0),
        COALESCE((handoff_profile->>'unmatched_rows')::int4, 0),
        COALESCE((handoff_profile->>'duplicate_rows')::int4, 0),
        COALESCE((handoff_profile->>'missing_rows')::int4, 0),
        COALESCE((handoff_profile->>'delete_rows')::int4, 0),
        COALESCE((handoff_profile->>'replace_rows')::int4, 0),
        COALESCE((handoff_profile->>'encoded_rows')::int4, 0)
    INTO
        expected_rows,
        invalid_rows,
        unmatched_rows,
        duplicate_rows,
        missing_rows,
        delete_rows,
        replace_rows,
        encoded_rows;

    IF invalid_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native ingestion rows are invalid: %',
            invalid_rows;
    END IF;
    IF unmatched_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native ingestion rows do not match batch: %',
            unmatched_rows;
    END IF;
    IF duplicate_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native ingestion rows contain duplicates: %',
            duplicate_rows;
    END IF;
    IF missing_rows > 0 AND allow_partial IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 encoded native ingestion rows are missing batch rows: %',
            missing_rows;
    END IF;

    generation := NULL;
    generation_validation := NULL;
    payload_rows := 0;
    native_doc_map := '[]'::jsonb;
    native_doc_map_records := 0;

    IF encoded_rows = 0 THEN
        RETURN NEXT;
        RETURN;
    END IF;

    WITH batch_records AS (
        SELECT
            row_ordinal,
            doc_key,
            operation,
            heap_tid,
            base_doc_ord
        FROM jsonb_to_recordset(
            COALESCE(batch_plan->'records', '[]'::jsonb)
        ) AS record(
            row_ordinal int4,
            doc_key text,
            operation text,
            heap_tid text,
            base_doc_ord int4
        )
    ),
    encoded_raw AS (
        SELECT
            NULLIF(value->>'doc_key', '') AS doc_key,
            NULLIF(value->>'heap_tid', '') AS heap_tid,
            NULLIF(value->>'base_doc_ord', '')::int4 AS base_doc_ord,
            NULLIF(value->>'operation', '') AS operation,
            NULLIF(value->>'row_ordinal', '')::int4 AS row_ordinal,
            (
                SELECT array_agg(atom.value::int4 ORDER BY atom.ordinality)
                FROM jsonb_array_elements_text(value->'atoms')
                    WITH ORDINALITY AS atom(value, ordinality)
            ) AS atom_ids,
            (
                SELECT array_agg(weight.value::real ORDER BY weight.ordinality)
                FROM jsonb_array_elements_text(value->'weights')
                    WITH ORDINALITY AS weight(value, ordinality)
            ) AS atom_weights
        FROM jsonb_array_elements(
            COALESCE(encoded_records, '[]'::jsonb)
        ) AS entry(value)
    ),
    matched AS (
        SELECT
            encoded_raw.doc_key,
            COALESCE(encoded_raw.heap_tid, batch_records.heap_tid)
                AS heap_tid,
            COALESCE(
                encoded_raw.base_doc_ord,
                batch_records.base_doc_ord
            ) AS base_doc_ord,
            encoded_raw.operation AS source_operation,
            encoded_raw.row_ordinal AS source_row_ordinal,
            encoded_raw.atom_ids,
            encoded_raw.atom_weights
        FROM encoded_raw
        JOIN batch_records
            ON batch_records.row_ordinal = encoded_raw.row_ordinal
            AND batch_records.doc_key = encoded_raw.doc_key
            AND batch_records.operation = encoded_raw.operation
            AND batch_records.operation <> 'delete'
        WHERE encoded_raw.atom_ids IS NOT NULL
            AND encoded_raw.atom_weights IS NOT NULL
            AND cardinality(encoded_raw.atom_ids) > 0
            AND cardinality(encoded_raw.atom_ids) =
                cardinality(encoded_raw.atom_weights)
    ),
    ordered_input AS (
        SELECT
            (row_number() OVER (
                ORDER BY source_row_ordinal, doc_key
            ) - 1)::int4 AS input_ord,
            doc_key,
            heap_tid,
            base_doc_ord,
            source_operation,
            source_row_ordinal,
            atom_ids,
            atom_weights
        FROM matched
    ),
    doc_bounds AS (
        SELECT
            input_ord,
            sum(cardinality(atom_ids)) OVER (ORDER BY input_ord)::int4
                AS end_pos
        FROM ordered_input
    ),
    postings AS (
        SELECT
            docs.input_ord,
            p.ord::int4,
            p.atom_id::int4,
            impacts.impact::real
        FROM ordered_input AS docs
        JOIN LATERAL unnest(docs.atom_ids) WITH ORDINALITY
            AS p(atom_id, ord) ON true
        JOIN LATERAL unnest(docs.atom_weights) WITH ORDINALITY
            AS impacts(impact, ord) ON impacts.ord = p.ord
    ),
    builder_input AS (
        SELECT
            COALESCE(
                array_agg(doc_key ORDER BY input_ord),
                ARRAY[]::text[]
            ) AS doc_keys,
            COALESCE(
                array_agg(heap_tid ORDER BY input_ord),
                ARRAY[]::text[]
            ) AS heap_tids,
            COALESCE(
                array_agg(base_doc_ord ORDER BY input_ord),
                ARRAY[]::int4[]
            ) AS base_doc_ords,
            COALESCE(
                array_agg(source_row_ordinal ORDER BY input_ord),
                ARRAY[]::int4[]
            ) AS source_row_ordinals,
            COALESCE(
                array_agg(source_operation ORDER BY input_ord),
                ARRAY[]::text[]
            ) AS source_operations,
            COALESCE(
                ARRAY[0]::int4[] || array_agg(
                    end_pos ORDER BY input_ord
                ),
                ARRAY[0]::int4[]
            ) AS doc_starts,
            COALESCE(
                (
                    SELECT array_agg(atom_id ORDER BY input_ord, ord)
                    FROM postings
                ),
                ARRAY[]::int4[]
            ) AS doc_atom_ids,
            COALESCE(
                (
                    SELECT array_agg(impact ORDER BY input_ord, ord)
                    FROM postings
                ),
                ARRAY[]::real[]
            ) AS doc_impacts
        FROM ordered_input
        LEFT JOIN doc_bounds USING (input_ord)
    )
    SELECT
        builder.generation,
        CASE
            WHEN builder.generation IS NULL THEN NULL
            ELSE ii42_evidence_atom_validate(builder.generation)
        END,
        builder.payload_rows,
        builder.native_doc_map,
        builder.native_doc_map_records
    INTO
        generation,
        generation_validation,
        payload_rows,
        native_doc_map,
        native_doc_map_records
    FROM builder_input AS input
    CROSS JOIN LATERAL ii42_evidence_atom_build_compact_generation_from_docs(
        impact_head_size,
        input.doc_keys,
        input.heap_tids,
        input.base_doc_ords,
        input.source_row_ordinals,
        input.source_operations,
        input.doc_starts,
        input.doc_atom_ids,
        input.doc_impacts
    ) AS builder;

    RETURN NEXT;
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_ingestion_build_payload_from_encoded(
    regclass,
    jsonb,
    jsonb,
    int4,
    boolean
) IS
$ii42_comment$
Build an A210 EATMH002 payload and native doc map from pre-encoded semantic
atoms after validating that the encoded rows match the bounded native debt-log
batch manifest. This is the direct-ingestion data-plane contract that lets a
future C/worker encoder hand atoms to native storage without rebuilding posting
payloads through the row-by-row PL/pgSQL encoder loop.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_encode_batch(
    index_name regclass,
    batch_plan jsonb,
    fail_fast boolean DEFAULT false
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    record_info jsonb;
    encoded jsonb;
    record_atom_ids int4[];
    record_atom_weights real[];
    encoded_records jsonb := '[]'::jsonb;
    failures jsonb := '[]'::jsonb;
    row_error text;
    batch_rows int4 := 0;
    encoded_rows int4 := 0;
    encode_failed_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
BEGIN
    IF COALESCE(batch_plan->>'operation', '')
        <> 'semantic_native_ingestion_batch_plan' THEN
        RAISE EXCEPTION
            'ii42 native semantic encode batch received invalid batch plan';
    END IF;
    IF COALESCE(batch_plan->>'index_name', '') <> index_name::text THEN
        RAISE EXCEPTION
            'ii42 native semantic encode batch index mismatch: % vs %',
            batch_plan->>'index_name',
            index_name::text;
    END IF;

    FOR record_info IN
        SELECT value
        FROM jsonb_array_elements(
            COALESCE(batch_plan->'records', '[]'::jsonb)
        ) AS records(value)
        ORDER BY (value->>'row_ordinal')::int4
    LOOP
        batch_rows := batch_rows + 1;

        IF record_info->>'operation' = 'delete' THEN
            delete_rows := delete_rows + 1;
            CONTINUE;
        ELSIF record_info->>'operation' = 'replace' THEN
            replace_rows := replace_rows + 1;
        END IF;

        BEGIN
            encoded := ii42_model_encode_text(
                index_name,
                record_info->>'input_text'
            );

            SELECT array_agg(value::int4 ORDER BY ordinality)
            INTO record_atom_ids
            FROM jsonb_array_elements_text(encoded->'atoms')
                WITH ORDINALITY AS atom(value, ordinality);

            SELECT array_agg(value::real ORDER BY ordinality)
            INTO record_atom_weights
            FROM jsonb_array_elements_text(encoded->'weights')
                WITH ORDINALITY AS weight(value, ordinality);

            IF record_atom_ids IS NULL
                OR record_atom_weights IS NULL
                OR cardinality(record_atom_ids) = 0
                OR cardinality(record_atom_ids)
                    <> cardinality(record_atom_weights) THEN
                RAISE EXCEPTION
                    'ii42 semantic encoder returned invalid atoms for %',
                    record_info->>'doc_key';
            END IF;

            encoded_records := encoded_records || jsonb_build_array(
                jsonb_build_object(
                    'doc_key', record_info->>'doc_key',
                    'heap_tid', record_info->>'heap_tid',
                    'base_doc_ord', record_info->>'base_doc_ord',
                    'operation', record_info->>'operation',
                    'row_ordinal', record_info->>'row_ordinal',
                    'input_text_hash', record_info->>'input_text_hash',
                    'batch_manifest_sha256',
                        batch_plan->>'batch_manifest_sha256',
                    'atoms', to_jsonb(record_atom_ids),
                    'weights', to_jsonb(record_atom_weights),
                    'runtime', encoded->>'runtime'
                )
            );
            encoded_rows := encoded_rows + 1;
        EXCEPTION WHEN others THEN
            IF fail_fast THEN
                RAISE;
            END IF;

            row_error := SQLERRM;
            encode_failed_rows := encode_failed_rows + 1;
            failures := failures || jsonb_build_array(
                jsonb_build_object(
                    'doc_key', record_info->>'doc_key',
                    'operation', record_info->>'operation',
                    'row_ordinal', record_info->>'row_ordinal',
                    'error', row_error
                )
            );
        END;
    END LOOP;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_encode_batch',
        'encoder_batch_contract',
            'A210.native_ingestion_encoder_batch.v1',
        'index_name', index_name::text,
        'generation_id', batch_plan->>'generation_id',
        'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
        'batch_row_count', batch_rows,
        'encoded_rows', encoded_rows,
        'encode_failed_rows', encode_failed_rows,
        'delete_rows', delete_rows,
        'replace_rows', replace_rows,
        'encoded_records_input_count',
            CASE
                WHEN jsonb_typeof(encoded_records) = 'array'
                    THEN jsonb_array_length(encoded_records)
                ELSE 0
            END,
        'failures', failures,
        'encoded_input_contract',
            'A210.native_ingestion_encoded_records.v1',
        'encoded_records', encoded_records,
        'source_batch',
            (batch_plan - 'records') || jsonb_build_object(
                'encoder_batch_contract',
                    'A210.native_ingestion_encoder_batch.v1'
            )
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_encode_batch(
    regclass,
    jsonb,
    boolean
) IS
$ii42_comment$
Encode a bounded A210 native semantic ingestion batch into the pre-encoded row
contract consumed by the empty-tail and append/merge native page helpers. This
keeps SQL responsible for invoking the configured encoder and reporting encode
failures, while making the encoder output stream a stable boundary for the
future C/index-AM posting writer.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_build_payload(
    index_name regclass,
    batch_plan jsonb,
    impact_head_size int4 DEFAULT 128,
    fail_fast boolean DEFAULT false
)
RETURNS TABLE(
    generation bytea,
    generation_validation text,
    encoded_rows int4,
    encode_failed_rows int4,
    delete_rows int4,
    replace_rows int4,
    payload_rows int4,
    native_doc_map jsonb,
    native_doc_map_records int4,
    failures jsonb
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encode_batch jsonb := '{}'::jsonb;
    encoded_records jsonb := '[]'::jsonb;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic ingestion impact_head_size must be positive';
    END IF;

    generation := NULL;
    generation_validation := NULL;
    encoded_rows := 0;
    encode_failed_rows := 0;
    delete_rows := 0;
    replace_rows := 0;
    payload_rows := 0;
    native_doc_map := '[]'::jsonb;
    native_doc_map_records := 0;
    failures := '[]'::jsonb;

    encode_batch := ii42_model_semantic_native_ingestion_encode_batch(
        index_name,
        batch_plan,
        fail_fast
    );
    encoded_records := COALESCE(
        encode_batch->'encoded_records',
        '[]'::jsonb
    );
    encoded_rows := COALESCE(
        (encode_batch->>'encoded_rows')::int4,
        0
    );
    encode_failed_rows := COALESCE(
        (encode_batch->>'encode_failed_rows')::int4,
        0
    );
    delete_rows := COALESCE((encode_batch->>'delete_rows')::int4, 0);
    replace_rows := COALESCE((encode_batch->>'replace_rows')::int4, 0);
    failures := COALESCE(encode_batch->'failures', '[]'::jsonb);

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.encoded_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.native_doc_map,
        payload.native_doc_map_records
    INTO
        generation,
        generation_validation,
        encoded_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map,
        native_doc_map_records
    FROM ii42_model_semantic_native_ingestion_build_payload_from_encoded(
        index_name,
        batch_plan,
        encoded_records,
        impact_head_size,
        encode_failed_rows > 0
    ) AS payload;

    IF payload_rows = 0 OR generation IS NULL THEN
        RETURN NEXT;
        RETURN;
    END IF;

    RETURN NEXT;
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_build_payload(
    regclass,
    jsonb,
    int4,
    boolean
) IS
$ii42_comment$
Build an A210 EATMH002 payload and native doc map directly from a validated
native semantic debt batch. SQL still owns per-row encoder calls and failure
reporting, while the encoded-row deduplication, ordering, impact-head build,
compact serialization, and native doc-map construction are performed by the
C native-ingestion payload builder.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_payload_plan(
    index_name regclass,
    max_rows int4 DEFAULT NULL,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    batch_plan jsonb;
    overlay_status jsonb := '{}'::jsonb;
    native_status_before text;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    encoded_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
    encode_failed_rows int4 := 0;
    failures jsonb := '[]'::jsonb;
    generation bytea;
    generation_bytes int4 := 0;
    generation_sha256 text;
    generation_validation text;
    native_doc_map jsonb := '[]'::jsonb;
    native_doc_map_ready boolean := false;
    native_doc_map_records int4 := 0;
    payload_built boolean := false;
    payload_covers_batch boolean := false;
    native_tombstone_layout_required boolean := false;
    payload_build_blocker text := 'none';
    direct_store_blocker text := 'none';
    pending_total int4 := 0;
    batch_rows int4 := 0;
    payload_rows int4 := 0;
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic ingestion impact_head_size must be positive';
    END IF;

    batch_plan := ii42_model_semantic_native_ingestion_batch(
        index_name,
        max_rows
    );
    native_status_before := ii42_index_native_semantic_delta_status(index_name);

    BEGIN
        options := ii42_index_model_options(index_name);
        IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
            overlay_table := (options->>'semantic_overlay_table')::regclass;
            overlay_status := ii42_model_mutable_overlay_status(
                overlay_table,
                index_name
            );
        END IF;
    EXCEPTION WHEN others THEN
        overlay_status := jsonb_build_object('error', SQLERRM);
    END;

    pending_total := COALESCE(
        (
            batch_plan
            #>>'{ingestion_plan,record_stream_pending_total_tuples}'
        )::int4,
        0
    );
    batch_rows := COALESCE((batch_plan->>'batch_row_count')::int4, 0);
    replace_rows := COALESCE((batch_plan->>'replace_rows')::int4, 0);

    IF COALESCE(
        (batch_plan->>'record_stream_batch_ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_payload_plan',
            'index_name', index_name::text,
            'impact_head_size', effective_head_size,
            'payload_built', false,
            'payload_covers_batch', false,
            'payload_build_blocker', batch_plan->>'batch_blocker',
            'direct_store_ready', false,
            'direct_store_blocker', batch_plan->>'batch_blocker',
            'direct_empty_tail_apply_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'direct_native_semantic_empty_tail_apply_attached'
                    )::boolean,
                    false
                ),
            'direct_empty_tail_apply_ready', false,
            'direct_empty_tail_apply_blocker',
                COALESCE(
                    batch_plan->>'empty_tail_apply_batch_blocker',
                    batch_plan->>'batch_blocker'
                ),
            'direct_append_merge_apply_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'direct_native_semantic_append_merge_apply_attached'
                    )::boolean,
                    false
                ),
            'direct_append_merge_apply_candidate',
                COALESCE(
                    (
                        batch_plan
                        ->>'batch_can_feed_append_merge_apply_candidate'
                    )::boolean,
                    false
                ),
            'direct_tail_fold_lifecycle_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_c_index_am_posting_ingestion_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'native_semantic_c_index_am_posting_ingestion_attached'
                    )::boolean,
                    false
                ),
            'current_native_semantic_lifecycle_route',
                batch_plan->>'current_native_semantic_lifecycle_route',
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'encoded_rows', 0,
            'delete_rows', 0,
            'replace_rows', replace_rows,
            'encode_failed_rows', 0,
            'native_doc_map_ready', false,
            'native_doc_map_records', 0,
            'native_doc_map', '[]'::jsonb,
            'native_tombstone_layout_required', false,
            'batch_plan', batch_plan
        );
    END IF;

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.encoded_rows,
        payload.encode_failed_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.native_doc_map,
        payload.native_doc_map_records,
        payload.failures
    INTO
        generation,
        generation_validation,
        encoded_rows,
        encode_failed_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map,
        native_doc_map_records,
        failures
    FROM ii42_model_semantic_native_ingestion_build_payload(
        index_name,
        batch_plan,
        effective_head_size,
        false
    ) AS payload;

    native_tombstone_layout_required := delete_rows > 0;

    IF encode_failed_rows = 0 AND encoded_rows > 0 AND generation IS NOT NULL
    THEN
        generation_bytes := octet_length(generation);
        generation_sha256 := ii42_bytea_sha256(generation);
        payload_built := true;
    END IF;

    native_doc_map_ready :=
        payload_built
        AND native_doc_map_records = encoded_rows
        AND native_doc_map_records > 0;
    payload_covers_batch :=
        payload_built
        AND native_doc_map_ready
        AND encode_failed_rows = 0
        AND delete_rows = 0
        AND encoded_rows = COALESCE((batch_plan->>'batch_row_count')::int4, 0);

    payload_build_blocker := CASE
        WHEN encode_failed_rows > 0
            THEN 'encode_failed'
        WHEN encoded_rows = 0 AND delete_rows > 0
            THEN 'delete_records_require_native_tombstone_layout'
        WHEN encoded_rows = 0
            THEN 'no_encode_records'
        ELSE 'none'
    END;

    direct_store_blocker := CASE
        WHEN payload_build_blocker <> 'none'
            THEN payload_build_blocker
        WHEN COALESCE((overlay_status->>'delta_rows')::int4, 0) > 0
            OR COALESCE((overlay_status->>'tombstone_rows')::int4, 0) > 0
            THEN 'sql_overlay_not_empty'
        WHEN native_status_before LIKE '%present=true%'
            THEN 'native_semantic_tail_not_empty'
        WHEN pending_total = 0 OR batch_rows = 0
            THEN 'no_native_records'
        WHEN batch_rows <> pending_total
            THEN 'partial_batch_not_safe_for_empty_tail_apply'
        WHEN native_tombstone_layout_required
            THEN 'delete_records_require_native_tombstone_layout'
        WHEN replace_rows > 0
            THEN 'replace_records_require_native_tombstone_layout'
        WHEN NOT native_doc_map_ready
            THEN 'native_doc_map_unavailable'
        WHEN NOT payload_covers_batch
            THEN 'payload_does_not_cover_full_batch'
        WHEN COALESCE(
            (batch_plan->>'batch_can_feed_empty_tail_apply')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN COALESCE(
                batch_plan->>'empty_tail_apply_batch_blocker',
                batch_plan->>'batch_blocker'
            )
        ELSE 'none'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_payload_plan',
        'index_name', index_name::text,
        'generation_id', batch_plan->>'generation_id',
        'impact_head_size', effective_head_size,
        'payload_built', payload_built,
        'payload_covers_batch', payload_covers_batch,
        'payload_build_blocker', payload_build_blocker,
        'direct_store_ready',
            payload_covers_batch
            AND direct_store_blocker = 'none',
        'direct_store_blocker', direct_store_blocker,
        'direct_empty_tail_apply_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'direct_native_semantic_empty_tail_apply_attached'
                )::boolean,
                false
            ),
        'direct_empty_tail_apply_ready',
            payload_covers_batch
            AND direct_store_blocker = 'none',
        'direct_empty_tail_apply_blocker', direct_store_blocker,
        'direct_append_merge_apply_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'direct_native_semantic_append_merge_apply_attached'
                )::boolean,
                false
            ),
        'direct_append_merge_apply_candidate',
            COALESCE(
                (
                    batch_plan
                    ->>'batch_can_feed_append_merge_apply_candidate'
                )::boolean,
                false
            ),
        'direct_tail_fold_lifecycle_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                )::boolean,
                false
            ),
        'native_semantic_c_index_am_posting_ingestion_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'native_semantic_c_index_am_posting_ingestion_attached'
                )::boolean,
                false
            ),
        'current_native_semantic_lifecycle_route',
            batch_plan->>'current_native_semantic_lifecycle_route',
        'overlay_status', overlay_status,
        'native_status_before', native_status_before,
        'payload_format', CASE WHEN payload_built THEN 'EATMH002' END,
        'payload_bytes', generation_bytes,
        'payload_sha256', generation_sha256,
        'payload_validation', generation_validation,
        'native_doc_map_ready', native_doc_map_ready,
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map,
        'encoded_rows', encoded_rows,
        'delete_rows', delete_rows,
        'replace_rows', replace_rows,
        'encode_failed_rows', encode_failed_rows,
        'encode_failures', failures,
        'native_tombstone_layout_required',
            native_tombstone_layout_required,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_empty_tail_payload_plan',
            'source', 'native_semantic_debt_log_batch_state',
            'target', 'native_semantic_pages',
            'encoded_rows', encoded_rows,
            'delete_rows', delete_rows,
            'replace_rows', replace_rows,
            'payload_rows', payload_rows,
            'payload_bytes', generation_bytes,
            'native_doc_map_records', native_doc_map_records,
            'uses_sql_temp_tables', false,
            'empty_tail_payload_builder',
                'c_native_ingestion_compact_generation_builder',
            'heap_scan_required', false,
            'c_index_am_posting_ingestion_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'native_semantic_c_index_am_posting_ingestion_attached'
                    )::boolean,
                    false
                ),
            'next_c_migration_step',
                'direct_native_semantic_posting_ingestion'
        ),
        'batch_plan', batch_plan
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_payload_plan(
    regclass,
    int4,
    int4
) IS
$ii42_comment$
Encode a bounded native semantic ingestion batch into an EATMH002 compact
payload without mutating persistent index pages. This proves the native
debt-log stream can drive the encoder and compact C generation builder directly
without backend temp tables, while separately reporting whether the payload is
safe for the current empty-tail direct native page apply helper and why general
cases still require append, merge-fold, or tombstone storage.
$ii42_comment$;

CREATE FUNCTION
ii42_model_semantic_native_ingestion_merge_build_payload_from_encoded(
    index_name regclass,
    source_native_payload bytea,
    source_native_doc_map jsonb,
    source_native_tombstones jsonb,
    batch_plan jsonb,
    encoded_records jsonb,
    impact_head_size int4 DEFAULT 128,
    allow_partial boolean DEFAULT false
)
RETURNS TABLE(
    generation bytea,
    generation_validation text,
    existing_rows int4,
    encoded_rows int4,
    delete_rows int4,
    replace_rows int4,
    payload_rows int4,
    merged_doc_map jsonb,
    merged_doc_map_records int4,
    merged_tombstones jsonb,
    merged_tombstone_records int4
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    handoff_profile jsonb := '{}'::jsonb;
    expected_rows int4 := 0;
    invalid_rows int4 := 0;
    unmatched_rows int4 := 0;
    duplicate_rows int4 := 0;
    missing_rows int4 := 0;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic merge impact_head_size must be positive';
    END IF;

    handoff_profile :=
        ii42_model_semantic_native_ingestion_encoded_handoff_profile(
            batch_plan,
            COALESCE(encoded_records, '[]'::jsonb),
            allow_partial
        );

    SELECT
        COALESCE((handoff_profile->>'expected_rows')::int4, 0),
        COALESCE((handoff_profile->>'invalid_rows')::int4, 0),
        COALESCE((handoff_profile->>'unmatched_rows')::int4, 0),
        COALESCE((handoff_profile->>'duplicate_rows')::int4, 0),
        COALESCE((handoff_profile->>'missing_rows')::int4, 0),
        COALESCE((handoff_profile->>'delete_rows')::int4, 0),
        COALESCE((handoff_profile->>'replace_rows')::int4, 0),
        COALESCE((handoff_profile->>'encoded_rows')::int4, 0)
    INTO
        expected_rows,
        invalid_rows,
        unmatched_rows,
        duplicate_rows,
        missing_rows,
        delete_rows,
        replace_rows,
        encoded_rows;

    IF invalid_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native merge ingestion rows are invalid: %',
            invalid_rows;
    END IF;
    IF unmatched_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native merge ingestion rows do not match batch: %',
            unmatched_rows;
    END IF;
    IF duplicate_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded native merge ingestion rows contain duplicates: %',
            duplicate_rows;
    END IF;
    IF missing_rows > 0 AND allow_partial IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 encoded native merge ingestion rows are missing batch rows: %',
            missing_rows;
    END IF;

    generation := NULL;
    generation_validation := NULL;
    existing_rows := 0;
    payload_rows := 0;
    merged_doc_map := '[]'::jsonb;
    merged_doc_map_records := 0;
    merged_tombstones := '[]'::jsonb;
    merged_tombstone_records := 0;

    WITH source_docs AS (
        SELECT
            COALESCE(
                array_agg(
                    (entry.value->>'doc_ord')::int4
                    ORDER BY (entry.value->>'doc_ord')::int4
                ),
                ARRAY[]::int4[]
            ) AS doc_ords,
            COALESCE(
                array_agg(
                    entry.value->>'doc_key'
                    ORDER BY (entry.value->>'doc_ord')::int4
                ),
                ARRAY[]::text[]
            ) AS doc_keys,
            COALESCE(
                array_agg(
                    NULLIF(entry.value->>'heap_tid', '')
                    ORDER BY (entry.value->>'doc_ord')::int4
                ),
                ARRAY[]::text[]
            ) AS heap_tids,
            COALESCE(
                array_agg(
                    NULLIF(entry.value->>'base_doc_ord', '')::int4
                    ORDER BY (entry.value->>'doc_ord')::int4
                ),
                ARRAY[]::int4[]
            ) AS base_doc_ords
        FROM jsonb_array_elements(
            COALESCE(source_native_doc_map, '[]'::jsonb)
        ) AS entry(value)
        WHERE NULLIF(entry.value->>'doc_key', '') IS NOT NULL
            AND NULLIF(entry.value->>'doc_ord', '') IS NOT NULL
    ),
    source_tombstones AS (
        SELECT
            COALESCE(
                array_agg(
                    entry.value->>'doc_key'
                    ORDER BY entry.value->>'doc_key'
                ),
                ARRAY[]::text[]
            ) AS doc_keys,
            COALESCE(
                array_agg(
                    NULLIF(entry.value->>'heap_tid', '')
                    ORDER BY entry.value->>'doc_key'
                ),
                ARRAY[]::text[]
            ) AS heap_tids,
            COALESCE(
                array_agg(
                    NULLIF(entry.value->>'base_doc_ord', '')::int4
                    ORDER BY entry.value->>'doc_key'
                ),
                ARRAY[]::int4[]
            ) AS base_doc_ords,
            COALESCE(
                array_agg(
                    COALESCE(
                        NULLIF(entry.value->>'source_kind', ''),
                        'existing_native_tombstone'
                    )
                    ORDER BY entry.value->>'doc_key'
                ),
                ARRAY[]::text[]
            ) AS source_kinds,
            COALESCE(
                array_agg(
                    NULLIF(entry.value->>'source_row_ordinal', '')::int4
                    ORDER BY entry.value->>'doc_key'
                ),
                ARRAY[]::int4[]
            ) AS row_ordinals,
            COALESCE(
                array_agg(
                    COALESCE(
                        NULLIF(entry.value->>'source_operation', ''),
                        'tombstone'
                    )
                    ORDER BY entry.value->>'doc_key'
                ),
                ARRAY[]::text[]
            ) AS operations
        FROM jsonb_array_elements(
            COALESCE(source_native_tombstones, '[]'::jsonb)
        ) AS entry(value)
        WHERE NULLIF(entry.value->>'doc_key', '') IS NOT NULL
    ),
    batch_records AS (
        SELECT
            row_ordinal,
            doc_key,
            operation,
            heap_tid,
            base_doc_ord
        FROM jsonb_to_recordset(
            COALESCE(batch_plan->'records', '[]'::jsonb)
        ) AS record(
            row_ordinal int4,
            doc_key text,
            operation text,
            heap_tid text,
            base_doc_ord int4
        )
    ),
    mutation_input AS (
        SELECT
            COALESCE(
                array_agg(doc_key ORDER BY row_ordinal),
                ARRAY[]::text[]
            ) AS doc_keys,
            COALESCE(
                array_agg(heap_tid ORDER BY row_ordinal),
                ARRAY[]::text[]
            ) AS heap_tids,
            COALESCE(
                array_agg(base_doc_ord ORDER BY row_ordinal),
                ARRAY[]::int4[]
            ) AS base_doc_ords,
            COALESCE(
                array_agg(row_ordinal ORDER BY row_ordinal),
                ARRAY[]::int4[]
            ) AS row_ordinals,
            COALESCE(
                array_agg(operation ORDER BY row_ordinal),
                ARRAY[]::text[]
            ) AS operations
        FROM batch_records
        WHERE operation IN ('delete', 'replace')
            AND doc_key IS NOT NULL
    ),
    encoded_raw AS (
        SELECT
            NULLIF(value->>'doc_key', '') AS doc_key,
            NULLIF(value->>'heap_tid', '') AS heap_tid,
            NULLIF(value->>'base_doc_ord', '')::int4 AS base_doc_ord,
            NULLIF(value->>'operation', '') AS operation,
            NULLIF(value->>'row_ordinal', '')::int4 AS row_ordinal,
            (
                SELECT array_agg(atom.value::int4 ORDER BY atom.ordinality)
                FROM jsonb_array_elements_text(value->'atoms')
                    WITH ORDINALITY AS atom(value, ordinality)
            ) AS atom_ids,
            (
                SELECT array_agg(weight.value::real ORDER BY weight.ordinality)
                FROM jsonb_array_elements_text(value->'weights')
                    WITH ORDINALITY AS weight(value, ordinality)
            ) AS atom_weights
        FROM jsonb_array_elements(
            COALESCE(encoded_records, '[]'::jsonb)
        ) AS entry(value)
    ),
    encoded_docs AS (
        SELECT
            row_number() OVER (
                ORDER BY encoded_raw.row_ordinal, encoded_raw.doc_key
            ) - 1 AS input_doc_ord,
            encoded_raw.doc_key,
            COALESCE(encoded_raw.heap_tid, batch_records.heap_tid)
                AS heap_tid,
            COALESCE(
                encoded_raw.base_doc_ord,
                batch_records.base_doc_ord
            ) AS base_doc_ord,
            encoded_raw.row_ordinal,
            'new_encode_batch' AS source_kind,
            encoded_raw.atom_ids,
            encoded_raw.atom_weights
        FROM encoded_raw
        JOIN batch_records
            ON batch_records.row_ordinal = encoded_raw.row_ordinal
            AND batch_records.doc_key = encoded_raw.doc_key
            AND batch_records.operation = encoded_raw.operation
            AND batch_records.operation <> 'delete'
        WHERE encoded_raw.atom_ids IS NOT NULL
            AND encoded_raw.atom_weights IS NOT NULL
            AND cardinality(encoded_raw.atom_ids) > 0
            AND cardinality(encoded_raw.atom_ids) =
                cardinality(encoded_raw.atom_weights)
    ),
    encoded_bounds AS (
        SELECT
            input_doc_ord,
            sum(cardinality(atom_ids))
                OVER (ORDER BY input_doc_ord)::int4 AS end_pos
        FROM encoded_docs
    ),
    encoded_postings AS (
        SELECT
            docs.input_doc_ord::int4,
            p.ord::int4,
            p.atom_id::int4,
            impacts.impact::real
        FROM encoded_docs AS docs
        JOIN LATERAL unnest(docs.atom_ids) WITH ORDINALITY
            AS p(atom_id, ord) ON true
        JOIN LATERAL unnest(docs.atom_weights) WITH ORDINALITY
            AS impacts(impact, ord) ON impacts.ord = p.ord
    ),
    encoded_arrays AS (
        SELECT
            COALESCE(
                array_agg(doc_key ORDER BY input_doc_ord),
                ARRAY[]::text[]
            ) AS doc_keys,
            COALESCE(
                array_agg(heap_tid ORDER BY input_doc_ord),
                ARRAY[]::text[]
            ) AS heap_tids,
            COALESCE(
                array_agg(base_doc_ord ORDER BY input_doc_ord),
                ARRAY[]::int4[]
            ) AS base_doc_ords,
            COALESCE(
                array_agg(row_ordinal ORDER BY input_doc_ord),
                ARRAY[]::int4[]
            ) AS row_ordinals,
            COALESCE(
                array_agg(source_kind ORDER BY input_doc_ord),
                ARRAY[]::text[]
            ) AS source_kinds,
            COALESCE(
                ARRAY[0]::int4[] || array_agg(
                    end_pos ORDER BY input_doc_ord
                ),
                ARRAY[0]::int4[]
            ) AS doc_starts,
            COALESCE(
                (
                    SELECT array_agg(
                        atom_id ORDER BY input_doc_ord, ord
                    )
                    FROM encoded_postings
                ),
                ARRAY[]::int4[]
            ) AS atom_ids,
            COALESCE(
                (
                    SELECT array_agg(
                        impact ORDER BY input_doc_ord, ord
                    )
                    FROM encoded_postings
                ),
                ARRAY[]::real[]
            ) AS impacts
        FROM encoded_docs
        LEFT JOIN encoded_bounds USING (input_doc_ord)
    )
    SELECT
        builder.existing_rows,
        builder.payload_rows,
        builder.merged_doc_map,
        builder.merged_doc_map_records,
        builder.merged_tombstones,
        builder.merged_tombstone_records,
        builder.generation,
        CASE
            WHEN builder.generation IS NULL THEN NULL
            ELSE ii42_evidence_atom_validate(builder.generation)
        END
    INTO
        existing_rows,
        payload_rows,
        merged_doc_map,
        merged_doc_map_records,
        merged_tombstones,
        merged_tombstone_records,
        generation,
        generation_validation
    FROM source_docs
    CROSS JOIN source_tombstones
    CROSS JOIN mutation_input
    CROSS JOIN encoded_arrays
    CROSS JOIN LATERAL ii42_evidence_atom_merge_compact_generation(
        impact_head_size,
        source_native_payload,
        source_docs.doc_ords,
        source_docs.doc_keys,
        source_docs.heap_tids,
        source_docs.base_doc_ords,
        source_tombstones.doc_keys,
        source_tombstones.heap_tids,
        source_tombstones.base_doc_ords,
        source_tombstones.source_kinds,
        source_tombstones.row_ordinals,
        source_tombstones.operations,
        mutation_input.doc_keys,
        mutation_input.heap_tids,
        mutation_input.base_doc_ords,
        mutation_input.row_ordinals,
        mutation_input.operations,
        encoded_arrays.doc_keys,
        encoded_arrays.heap_tids,
        encoded_arrays.base_doc_ords,
        encoded_arrays.row_ordinals,
        encoded_arrays.source_kinds,
        encoded_arrays.doc_starts,
        encoded_arrays.atom_ids,
        encoded_arrays.impacts
    ) AS builder;

    IF payload_rows = 0 OR generation IS NULL THEN
        RETURN NEXT;
        RETURN;
    END IF;

    RETURN NEXT;
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_ingestion_merge_build_payload_from_encoded(
    regclass,
    bytea,
    jsonb,
    jsonb,
    jsonb,
    jsonb,
    int4,
    boolean
) IS
$ii42_comment$
Build the A210 native append/merge EATMH002 payload from an existing native
semantic tail plus pre-encoded semantic atoms. This validates the encoded rows
against the bounded native debt-log batch and gives a future C/worker encoder
the same merge data-plane contract as the SQL row-by-row encoder path.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_merge_build_payload(
    index_name regclass,
    source_native_payload bytea,
    source_native_doc_map jsonb,
    source_native_tombstones jsonb,
    batch_plan jsonb,
    impact_head_size int4 DEFAULT 128,
    fail_fast boolean DEFAULT false
)
RETURNS TABLE(
    generation bytea,
    generation_validation text,
    existing_rows int4,
    encoded_rows int4,
    encode_failed_rows int4,
    delete_rows int4,
    replace_rows int4,
    payload_rows int4,
    merged_doc_map jsonb,
    merged_doc_map_records int4,
    merged_tombstones jsonb,
    merged_tombstone_records int4,
    failures jsonb
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encode_batch jsonb := '{}'::jsonb;
    encoded_records jsonb := '[]'::jsonb;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic merge impact_head_size must be positive';
    END IF;

    generation := NULL;
    generation_validation := NULL;
    existing_rows := 0;
    encoded_rows := 0;
    encode_failed_rows := 0;
    delete_rows := 0;
    replace_rows := 0;
    payload_rows := 0;
    merged_doc_map := '[]'::jsonb;
    merged_doc_map_records := 0;
    merged_tombstones := '[]'::jsonb;
    merged_tombstone_records := 0;
    failures := '[]'::jsonb;

    encode_batch := ii42_model_semantic_native_ingestion_encode_batch(
        index_name,
        batch_plan,
        fail_fast
    );
    encoded_records := COALESCE(
        encode_batch->'encoded_records',
        '[]'::jsonb
    );
    encoded_rows := COALESCE(
        (encode_batch->>'encoded_rows')::int4,
        0
    );
    encode_failed_rows := COALESCE(
        (encode_batch->>'encode_failed_rows')::int4,
        0
    );
    delete_rows := COALESCE((encode_batch->>'delete_rows')::int4, 0);
    replace_rows := COALESCE((encode_batch->>'replace_rows')::int4, 0);
    failures := COALESCE(encode_batch->'failures', '[]'::jsonb);

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.existing_rows,
        payload.encoded_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.merged_doc_map,
        payload.merged_doc_map_records,
        payload.merged_tombstones,
        payload.merged_tombstone_records
    INTO
        generation,
        generation_validation,
        existing_rows,
        encoded_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        merged_doc_map,
        merged_doc_map_records,
        merged_tombstones,
        merged_tombstone_records
    FROM ii42_model_semantic_native_ingestion_merge_build_payload_from_encoded(
        index_name,
        source_native_payload,
        source_native_doc_map,
        source_native_tombstones,
        batch_plan,
        encoded_records,
        impact_head_size,
        encode_failed_rows > 0
    ) AS payload;

    IF payload_rows = 0 OR generation IS NULL THEN
        RETURN NEXT;
        RETURN;
    END IF;

    RETURN NEXT;
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_merge_build_payload(
    regclass,
    bytea,
    jsonb,
    jsonb,
    jsonb,
    int4,
    boolean
) IS
$ii42_comment$
Build the A210 native append/merge EATMH002 payload without temporary tables.
The helper preserves per-record encoder failure reporting for plan mode and
uses SQL only for existing-tail/tombstone visibility staging. Encoded merged
docs are handed to the C native-ingestion builder for doc-map construction,
impact-head rebuild, and compact EATMH002 serialization before direct
index-AM posting ingestion is attached.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_merge_payload_plan(
    index_name regclass,
    max_rows int4 DEFAULT NULL,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    batch_plan jsonb;
    record_info jsonb;
    encoded jsonb;
    atom_ids int4[];
    atom_weights real[];
    atom_sources int2[];
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    native_status_before text;
    native_validation text;
    native_bytes bytea;
    native_payload bytea;
    native_metadata jsonb := '{}'::jsonb;
    native_doc_map jsonb := '[]'::jsonb;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_rows int4 := 0;
    native_payload_validation text;
    native_payload_checksum_valid boolean := false;
    existing_rows int4 := 0;
    encoded_rows int4 := 0;
    encode_failed_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
    payload_rows int4 := 0;
    generation bytea;
    generation_validation text;
    native_doc_map_out jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    native_tombstones_out jsonb := '[]'::jsonb;
    native_tombstone_records int4 := 0;
    native_tombstone_status_after text;
    failures jsonb := '[]'::jsonb;
    row_error text;
    merge_blocker text := 'none';
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic merge impact_head_size must be positive';
    END IF;

    batch_plan := ii42_model_semantic_native_ingestion_batch(
        index_name,
        max_rows
    );
    native_status_before := ii42_index_native_semantic_delta_status(index_name);
    native_validation := ii42_index_native_semantic_delta_validate(index_name);

    merge_blocker := CASE
        WHEN native_status_before NOT LIKE '%present=true%'
            THEN 'native_semantic_tail_empty'
        WHEN native_validation NOT LIKE '%valid=true%'
            THEN 'native_semantic_tail_invalid'
        WHEN COALESCE(
            (batch_plan->>'record_stream_batch_ready')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        ELSE 'none'
    END;

    IF merge_blocker = 'none' THEN
        BEGIN
            native_bytes := ii42_index_native_semantic_delta_load(index_name);
            native_metadata :=
                ii42_native_semantic_delta_metadata(native_bytes);
            native_payload := ii42_native_semantic_delta_payload(native_bytes);
            native_payload_validation :=
                ii42_evidence_atom_validate(native_payload);
            native_payload_checksum_valid :=
                native_metadata->>'native_payload_sha256' IS NOT NULL
                AND native_metadata->>'native_payload_sha256'
                    = ii42_bytea_sha256(native_payload);
            native_doc_map :=
                COALESCE(native_metadata->'native_doc_map', '[]'::jsonb);
            native_tombstones :=
                COALESCE(native_metadata->'native_tombstones', '[]'::jsonb);
            IF jsonb_typeof(native_tombstones) = 'array' THEN
                native_tombstone_rows := jsonb_array_length(native_tombstones);
            ELSE
                native_tombstones := '[]'::jsonb;
                native_tombstone_rows := 0;
            END IF;

            IF COALESCE(native_metadata->>'role', '') <> 'semantic_delta'
                OR COALESCE(
                    native_metadata->>'native_doc_map_format',
                    ''
                ) <> 'A210.doc_ord_doc_key_heap_tid_v1'
                OR jsonb_typeof(native_doc_map) <> 'array'
                OR (
                    jsonb_array_length(native_doc_map) = 0
                    AND COALESCE(
                        (
                            native_metadata
                            ->>'native_tombstone_only_tail'
                        )::boolean,
                        false
                    ) IS DISTINCT FROM true
                )
                OR (
                    native_tombstone_rows > 0
                    AND COALESCE(
                        native_metadata->>'native_tombstone_format',
                        ''
                    ) <> 'A210.doc_key_heap_tid_base_doc_ord_v1'
                )
                OR native_payload_validation NOT LIKE '%valid=true%'
                OR native_payload_checksum_valid IS DISTINCT FROM true THEN
                merge_blocker := 'native_semantic_tail_not_mergeable';
            END IF;
        EXCEPTION WHEN others THEN
            merge_blocker := 'native_semantic_tail_load_failed';
            row_error := SQLERRM;
            failures := failures || jsonb_build_array(
                jsonb_build_object('phase', 'load_native_tail', 'error', row_error)
            );
        END;
    END IF;

    IF merge_blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_merge_payload_plan',
            'index_name', index_name::text,
            'merge_payload_built', false,
            'merge_ready', false,
            'merge_blocker', merge_blocker,
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'direct_append_merge_apply_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'direct_native_semantic_append_merge_apply_attached'
                    )::boolean,
                    false
                ),
            'direct_append_merge_apply_candidate',
                COALESCE(
                    (
                        batch_plan
                        ->>'batch_can_feed_append_merge_apply_candidate'
                    )::boolean,
                    false
                ),
            'direct_tail_fold_lifecycle_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_c_index_am_posting_ingestion_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'native_semantic_c_index_am_posting_ingestion_attached'
                    )::boolean,
                    false
                ),
            'current_native_semantic_lifecycle_route',
                batch_plan->>'current_native_semantic_lifecycle_route',
            'existing_rows', 0,
            'encoded_rows', 0,
            'payload_rows', 0,
            'encode_failed_rows', 0,
            'encode_failures', failures,
            'batch_plan', batch_plan
        );
    END IF;

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.existing_rows,
        payload.encoded_rows,
        payload.encode_failed_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.merged_doc_map,
        payload.merged_doc_map_records,
        payload.merged_tombstones,
        payload.merged_tombstone_records,
        payload.failures
    INTO
        generation,
        generation_validation,
        existing_rows,
        encoded_rows,
        encode_failed_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map_out,
        native_doc_map_records,
        native_tombstones_out,
        native_tombstone_records,
        failures
    FROM ii42_model_semantic_native_ingestion_merge_build_payload(
        index_name,
        native_payload,
        native_doc_map,
        native_tombstones,
        batch_plan,
        effective_head_size,
        false
    ) AS payload;

    IF encode_failed_rows > 0 THEN
        merge_blocker := 'encode_failed';
    ELSIF encoded_rows = 0 AND delete_rows = 0 AND replace_rows = 0 THEN
        merge_blocker := 'no_encode_records';
    ELSIF generation IS NULL THEN
        merge_blocker := 'merge_generation_missing';
    ELSIF generation_validation NOT LIKE '%valid=true%' THEN
        merge_blocker := 'merge_generation_invalid';
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_merge_payload_plan',
        'index_name', index_name::text,
        'impact_head_size', effective_head_size,
        'merge_payload_built',
            generation IS NOT NULL
            AND generation_validation LIKE '%valid=true%'
            AND merge_blocker = 'none',
        'merge_ready',
            generation IS NOT NULL
            AND generation_validation LIKE '%valid=true%'
            AND merge_blocker = 'none',
        'merge_blocker', merge_blocker,
        'native_status_before', native_status_before,
        'native_validation', native_validation,
        'native_payload_validation', native_payload_validation,
        'native_payload_checksum_valid', native_payload_checksum_valid,
        'direct_append_merge_apply_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'direct_native_semantic_append_merge_apply_attached'
                )::boolean,
                false
            ),
        'direct_append_merge_apply_candidate',
            COALESCE(
                (
                    batch_plan
                    ->>'batch_can_feed_append_merge_apply_candidate'
                )::boolean,
                false
            ),
        'direct_tail_fold_lifecycle_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                )::boolean,
                false
            ),
        'native_semantic_c_index_am_posting_ingestion_attached',
            COALESCE(
                (
                    batch_plan
                    ->>'native_semantic_c_index_am_posting_ingestion_attached'
                )::boolean,
                false
            ),
        'current_native_semantic_lifecycle_route',
            batch_plan->>'current_native_semantic_lifecycle_route',
        'existing_rows', existing_rows,
        'encoded_rows', encoded_rows,
        'delete_rows', delete_rows,
        'replace_rows', replace_rows,
        'payload_rows', payload_rows,
        'payload_format', CASE WHEN generation IS NOT NULL THEN 'EATMH002' END,
        'payload_bytes', CASE
            WHEN generation IS NULL THEN 0
            ELSE octet_length(generation)
        END,
        'payload_sha256', CASE
            WHEN generation IS NULL THEN NULL
            ELSE ii42_bytea_sha256(generation)
        END,
        'payload_validation', generation_validation,
        'native_doc_map_ready',
            native_doc_map_records = payload_rows
            AND (
                native_doc_map_records > 0
                OR (
                    payload_rows = 0
                    AND native_tombstone_records > 0
                )
            ),
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map_out,
        'native_tombstone_format',
            'A210.doc_key_heap_tid_base_doc_ord_v1',
        'native_tombstone_records', native_tombstone_records,
        'native_tombstone_only_tail',
            payload_rows = 0 AND native_tombstone_records > 0,
        'native_tombstones', native_tombstones_out,
        'encode_failed_rows', encode_failed_rows,
        'encode_failures', failures,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_append_merge',
            'source', 'native_semantic_tail_plus_native_debt_log',
            'target', 'native_semantic_pages',
            'existing_rows', existing_rows,
            'encoded_rows', encoded_rows,
            'delete_rows', delete_rows,
            'replace_rows', replace_rows,
            'payload_rows', payload_rows,
            'payload_bytes', CASE
                WHEN generation IS NULL THEN 0
                ELSE octet_length(generation)
            END,
            'native_doc_map_records', native_doc_map_records,
            'native_tombstone_records', native_tombstone_records,
            'native_tombstone_only_tail',
                payload_rows = 0 AND native_tombstone_records > 0,
            'uses_sql_temp_tables', false,
            'merge_payload_builder', 'c_native_merge_visibility_compact_builder',
            'heap_scan_required', false,
            'c_index_am_posting_ingestion_attached',
                COALESCE(
                    (
                        batch_plan
                        ->>'native_semantic_c_index_am_posting_ingestion_attached'
                    )::boolean,
                    false
                ),
            'next_c_migration_step',
                'direct_native_semantic_posting_ingestion'
        ),
        'batch_plan', batch_plan
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_merge_payload_plan(
    regclass,
    int4,
    int4
) IS
$ii42_comment$
Build a non-mutating A210 merged semantic payload from an existing native
EATMH semantic tail plus a bounded native debt batch. This is the read/rebuild
half of native append/merge ingestion; delete and replace records are folded
through metadata tombstones so foreground native queries can suppress replaced
base identities until a later native tombstone segment compacts them.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_apply_merge(
    index_name regclass,
    max_rows int4 DEFAULT NULL,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    batch_plan jsonb;
    record_info jsonb;
    encoded jsonb;
    atom_ids int4[];
    atom_weights real[];
    atom_sources int2[];
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    native_status_before text;
    native_status_after text;
    native_validation text;
    native_bytes bytea;
    native_payload bytea;
    native_metadata jsonb := '{}'::jsonb;
    native_doc_map jsonb := '[]'::jsonb;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_rows int4 := 0;
    native_payload_validation text;
    native_payload_checksum_valid boolean := false;
    existing_rows int4 := 0;
    encoded_rows int4 := 0;
    resolved_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
    payload_rows int4 := 0;
    generation bytea;
    generation_validation text;
    native_doc_map_out jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    native_tombstones_out jsonb := '[]'::jsonb;
    native_tombstone_records int4 := 0;
    native_tail_store_status_after text;
    native_tombstone_status_after text;
    publish_metadata jsonb;
    native_counter_sync jsonb := '{}'::jsonb;
    semantic_delta_status jsonb := '{}'::jsonb;
    apply_blocker text := 'none';
    resolve_batch jsonb := '{}'::jsonb;
    resolve_preflight jsonb := '{}'::jsonb;
    resolve_lock jsonb := '{}'::jsonb;
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic merge impact_head_size must be positive';
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 native semantic merge apply requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the native append/merge mutator, or use '
                || 'ii42_index_try_maintain(index).';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic debt reloption',
            index_name;
    END IF;
    debt_table := (options->>'semantic_debt_table')::regclass;

    batch_plan := ii42_model_semantic_native_ingestion_batch(
        index_name,
        max_rows
    );
    native_status_before := ii42_index_native_semantic_delta_status(index_name);
    native_validation := ii42_index_native_semantic_delta_validate(index_name);

    apply_blocker := CASE
        WHEN native_status_before NOT LIKE '%present=true%'
            THEN 'native_semantic_tail_empty'
        WHEN native_validation NOT LIKE '%valid=true%'
            THEN 'native_semantic_tail_invalid'
        WHEN COALESCE(
            (batch_plan->>'record_stream_batch_ready')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        ELSE 'none'
    END;

    IF apply_blocker = 'none' THEN
        BEGIN
            native_bytes := ii42_index_native_semantic_delta_load(index_name);
            native_metadata :=
                ii42_native_semantic_delta_metadata(native_bytes);
            native_payload := ii42_native_semantic_delta_payload(native_bytes);
            native_payload_validation :=
                ii42_evidence_atom_validate(native_payload);
            native_payload_checksum_valid :=
                native_metadata->>'native_payload_sha256' IS NOT NULL
                AND native_metadata->>'native_payload_sha256'
                    = ii42_bytea_sha256(native_payload);
            native_doc_map :=
                COALESCE(native_metadata->'native_doc_map', '[]'::jsonb);
            native_tombstones :=
                COALESCE(native_metadata->'native_tombstones', '[]'::jsonb);
            IF jsonb_typeof(native_tombstones) = 'array' THEN
                native_tombstone_rows := jsonb_array_length(native_tombstones);
            ELSE
                native_tombstones := '[]'::jsonb;
                native_tombstone_rows := 0;
            END IF;

            IF COALESCE(native_metadata->>'role', '') <> 'semantic_delta'
                OR COALESCE(
                    native_metadata->>'native_doc_map_format',
                    ''
                ) <> 'A210.doc_ord_doc_key_heap_tid_v1'
                OR jsonb_typeof(native_doc_map) <> 'array'
                OR (
                    jsonb_array_length(native_doc_map) = 0
                    AND COALESCE(
                        (
                            native_metadata
                            ->>'native_tombstone_only_tail'
                        )::boolean,
                        false
                    ) IS DISTINCT FROM true
                )
                OR (
                    native_tombstone_rows > 0
                    AND COALESCE(
                        native_metadata->>'native_tombstone_format',
                        ''
                    ) <> 'A210.doc_key_heap_tid_base_doc_ord_v1'
                )
                OR native_payload_validation NOT LIKE '%valid=true%'
                OR native_payload_checksum_valid IS DISTINCT FROM true THEN
                apply_blocker := 'native_semantic_tail_not_mergeable';
            END IF;
        EXCEPTION WHEN others THEN
            apply_blocker := 'native_semantic_tail_load_failed';
        END;
    END IF;

    IF apply_blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_merge',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker', apply_blocker,
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'batch_plan', batch_plan
        );
    END IF;

    resolve_preflight :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            false
        );
    IF COALESCE(
        (resolve_preflight->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_merge',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_preflight->>'blocker',
                    'semantic_debt_resolve_preflight_failed'
                ),
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'resolve_preflight', resolve_preflight,
            'batch_plan', batch_plan
        );
    END IF;

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.existing_rows,
        payload.encoded_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.merged_doc_map,
        payload.merged_doc_map_records,
        payload.merged_tombstones,
        payload.merged_tombstone_records
    INTO
        generation,
        generation_validation,
        existing_rows,
        encoded_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map_out,
        native_doc_map_records,
        native_tombstones_out,
        native_tombstone_records
    FROM ii42_model_semantic_native_ingestion_merge_build_payload(
        index_name,
        native_payload,
        native_doc_map,
        native_tombstones,
        batch_plan,
        effective_head_size,
        true
    ) AS payload;

    IF encoded_rows = 0 AND delete_rows = 0 AND replace_rows = 0 THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_merge',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker', 'no_pending_records',
            'native_status_before', native_status_before,
            'batch_plan', batch_plan
        );
    END IF;
    IF generation IS NULL THEN
        RAISE EXCEPTION
            'ii42 native merge apply did not build a payload';
    END IF;
    IF generation_validation NOT LIKE '%valid=true%' THEN
        RAISE EXCEPTION
            'ii42 native merge apply built invalid payload: %',
            generation_validation;
    END IF;

    IF native_doc_map_records <> payload_rows THEN
        RAISE EXCEPTION
            'ii42 native merge apply doc map has % rows but payload has %',
            native_doc_map_records,
            payload_rows;
    END IF;

    resolve_lock :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            true
        );
    IF COALESCE(
        (resolve_lock->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_merge',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_lock->>'blocker',
                    'semantic_debt_resolve_lock_failed'
                ),
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'payload_validation', generation_validation,
            'payload_rows', payload_rows,
            'resolve_preflight', resolve_preflight,
            'resolve_lock', resolve_lock,
            'resolve_batch', resolve_batch,
            'batch_plan', batch_plan
        );
    END IF;

    publish_metadata := jsonb_build_object(
        'role', 'semantic_delta',
        'api_version', 'A210',
        'builder', 'ii42_model_semantic_native_ingestion_apply_merge',
        'payload_format', 'EATMH002',
        'compact_payload', true,
        'materialization_source', 'native_semantic_ingestion_payload_plan',
        'native_direct_semantic_ingestion', true,
        'native_append_merge_apply', true,
        'native_doc_map_format', 'A210.doc_ord_doc_key_heap_tid_v1',
        'native_doc_map', native_doc_map_out,
        'native_tombstone_format', 'A210.doc_key_heap_tid_base_doc_ord_v1',
        'native_tombstones', native_tombstones_out,
        'native_tombstone_only_tail',
            payload_rows = 0 AND native_tombstone_records > 0,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'base_generation_id', generation_id,
        'delta_generation_id',
            ii42_model_mutable_semantic_delta_generation_id(index_name),
        'impact_head_size', effective_head_size,
        'generation_bytes', octet_length(generation),
        'native_bundle_format', 'II42NSB1',
        'previous_native_payload_sha256',
            native_metadata->>'native_payload_sha256',
        'source_batch',
            (batch_plan - 'records') || jsonb_build_object(
                'resolve_preflight', resolve_preflight,
                'resolve_lock', resolve_lock
            )
    );

    native_tail_store_status_after := ii42_index_native_semantic_tail_store(
        index_name,
        ii42_native_semantic_delta_bundle(generation, publish_metadata),
        payload_rows,
        CASE
            WHEN native_tombstone_records > 0
                THEN convert_to(native_tombstones_out::text, 'UTF8')
            ELSE ''::bytea
        END,
        native_tombstone_records
    );
    native_status_after := ii42_index_native_semantic_delta_status(index_name);
    native_tombstone_status_after :=
        ii42_index_native_semantic_tombstone_status(index_name);

    resolve_batch := ii42_model_semantic_native_ingestion_resolve_batch(
        debt_table,
        index_name,
        batch_plan,
        'ii42_model_semantic_native_ingestion_apply_merge',
        jsonb_build_object('native_append_merge_apply', true)
    );
    resolved_rows := COALESCE((resolve_batch->>'resolved_rows')::int4, 0);
    IF COALESCE((resolve_batch->>'ready')::boolean, false)
        IS DISTINCT FROM true
        OR resolved_rows <> COALESCE(
            (batch_plan->>'batch_row_count')::int4,
            0
        ) THEN
        RAISE EXCEPTION
            'ii42 native merge apply batch resolve failed: %',
            resolve_batch;
    END IF;

    native_counter_sync := ii42_model_semantic_debt_sync_native_counters(
        debt_table,
        index_name
    );
    semantic_delta_status := ii42_model_mutable_semantic_delta_status(
        index_name
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_apply_merge',
        'index_name', index_name::text,
        'applied', true,
        'apply_blocker', 'none',
        'existing_rows', existing_rows,
        'encoded_rows', encoded_rows,
        'delete_rows', delete_rows,
        'replace_rows', replace_rows,
        'resolved_rows', resolved_rows,
        'payload_rows', payload_rows,
        'payload_bytes', octet_length(generation),
        'payload_sha256', ii42_bytea_sha256(generation),
        'payload_validation', generation_validation,
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map_out,
        'native_tombstone_records', native_tombstone_records,
        'native_tombstone_only_tail',
            payload_rows = 0 AND native_tombstone_records > 0,
        'native_tombstones', native_tombstones_out,
        'native_tombstone_storage', 'native_tombstone_pages',
        'native_tail_store_status_after', native_tail_store_status_after,
        'native_tombstone_status_after', native_tombstone_status_after,
        'native_status_before', native_status_before,
        'native_status_after', native_status_after,
        'native_counter_sync', native_counter_sync,
        'semantic_delta_status', semantic_delta_status,
        'resolve_preflight', resolve_preflight,
        'resolve_lock', resolve_lock,
        'resolve_batch', resolve_batch,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_append_merge',
            'source', 'native_semantic_tail_plus_native_debt_log',
            'target', 'native_semantic_pages',
            'existing_rows', existing_rows,
            'encoded_rows', encoded_rows,
            'delete_rows', delete_rows,
            'replace_rows', replace_rows,
            'resolved_rows', resolved_rows,
            'resolve_route', 'c_semantic_debt_resolve_batch',
            'resolve_batch_ready',
                COALESCE((resolve_batch->>'ready')::boolean, false),
            'resolve_batch_resolved_rows',
                COALESCE((resolve_batch->>'resolved_rows')::int4, 0),
            'payload_rows', payload_rows,
            'payload_bytes', octet_length(generation),
            'native_doc_map_records', native_doc_map_records,
            'native_tombstone_records', native_tombstone_records,
            'native_tombstone_only_tail',
                payload_rows = 0 AND native_tombstone_records > 0,
            'tail_store_route', 'c_native_semantic_tail_store',
            'uses_sql_temp_tables', false,
            'merge_payload_builder', 'c_native_merge_visibility_compact_builder',
            'heap_scan_required', false,
            'c_index_am_posting_ingestion_attached', false,
            'next_c_migration_step',
                'direct_native_semantic_posting_ingestion'
        ),
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_apply_merge(
    regclass,
    int4,
    int4
) IS
$ii42_comment$
Apply the A210 native semantic append/merge path by rebuilding the existing
compact native semantic tail with a bounded debt batch, storing the merged
EATMH002 payload back into native pages, and resolving the consumed debt rows.
Delete and replace records are preserved in native tombstone pages that suppress
base identities during foreground native queries.
Callers must already hold the per-index maintenance lock.
$ii42_comment$;

CREATE FUNCTION
ii42_model_semantic_native_ingestion_apply_merge_from_encoded(
    index_name regclass,
    batch_plan jsonb,
    encoded_records jsonb,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    record_info jsonb;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    native_status_before text;
    native_status_after text;
    native_validation text;
    native_bytes bytea;
    native_payload bytea;
    native_metadata jsonb := '{}'::jsonb;
    native_doc_map jsonb := '[]'::jsonb;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_rows int4 := 0;
    native_payload_validation text;
    native_payload_checksum_valid boolean := false;
    existing_rows int4 := 0;
    encoded_rows int4 := 0;
    resolved_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
    payload_rows int4 := 0;
    generation bytea;
    generation_validation text;
    native_doc_map_out jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    native_tombstones_out jsonb := '[]'::jsonb;
    native_tombstone_records int4 := 0;
    native_tail_store_status_after text;
    native_tombstone_status_after text;
    publish_metadata jsonb;
    native_counter_sync jsonb := '{}'::jsonb;
    semantic_delta_status jsonb := '{}'::jsonb;
    apply_blocker text := 'none';
    resolve_batch jsonb := '{}'::jsonb;
    resolve_preflight jsonb := '{}'::jsonb;
    resolve_lock jsonb := '{}'::jsonb;
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic merge impact_head_size must be positive';
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 encoded native semantic merge apply requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the encoded native append/merge mutator, or use '
                || 'ii42_index_try_maintain(index).';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic debt reloption',
            index_name;
    END IF;
    debt_table := (options->>'semantic_debt_table')::regclass;

    native_status_before := ii42_index_native_semantic_delta_status(index_name);
    native_validation := ii42_index_native_semantic_delta_validate(index_name);

    apply_blocker := CASE
        WHEN COALESCE(batch_plan->>'operation', '')
            <> 'semantic_native_ingestion_batch_plan'
            THEN 'invalid_batch_plan'
        WHEN COALESCE(batch_plan->>'index_name', '') <> index_name::text
            THEN 'batch_index_mismatch'
        WHEN native_status_before NOT LIKE '%present=true%'
            THEN 'native_semantic_tail_empty'
        WHEN native_validation NOT LIKE '%valid=true%'
            THEN 'native_semantic_tail_invalid'
        WHEN COALESCE(
            (batch_plan->>'record_stream_batch_ready')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        ELSE 'none'
    END;

    IF apply_blocker = 'none' THEN
        BEGIN
            native_bytes := ii42_index_native_semantic_delta_load(index_name);
            native_metadata :=
                ii42_native_semantic_delta_metadata(native_bytes);
            native_payload := ii42_native_semantic_delta_payload(native_bytes);
            native_payload_validation :=
                ii42_evidence_atom_validate(native_payload);
            native_payload_checksum_valid :=
                native_metadata->>'native_payload_sha256' IS NOT NULL
                AND native_metadata->>'native_payload_sha256'
                    = ii42_bytea_sha256(native_payload);
            native_doc_map :=
                COALESCE(native_metadata->'native_doc_map', '[]'::jsonb);
            native_tombstones :=
                COALESCE(native_metadata->'native_tombstones', '[]'::jsonb);
            IF jsonb_typeof(native_tombstones) = 'array' THEN
                native_tombstone_rows := jsonb_array_length(native_tombstones);
            ELSE
                native_tombstones := '[]'::jsonb;
                native_tombstone_rows := 0;
            END IF;

            IF COALESCE(native_metadata->>'role', '') <> 'semantic_delta'
                OR COALESCE(
                    native_metadata->>'native_doc_map_format',
                    ''
                ) <> 'A210.doc_ord_doc_key_heap_tid_v1'
                OR jsonb_typeof(native_doc_map) <> 'array'
                OR (
                    jsonb_array_length(native_doc_map) = 0
                    AND COALESCE(
                        (
                            native_metadata
                            ->>'native_tombstone_only_tail'
                        )::boolean,
                        false
                    ) IS DISTINCT FROM true
                )
                OR (
                    native_tombstone_rows > 0
                    AND COALESCE(
                        native_metadata->>'native_tombstone_format',
                        ''
                    ) <> 'A210.doc_key_heap_tid_base_doc_ord_v1'
                )
                OR native_payload_validation NOT LIKE '%valid=true%'
                OR native_payload_checksum_valid IS DISTINCT FROM true THEN
                apply_blocker := 'native_semantic_tail_not_mergeable';
            END IF;
        EXCEPTION WHEN others THEN
            apply_blocker := 'native_semantic_tail_load_failed';
        END;
    END IF;

    IF apply_blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_merge_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker', apply_blocker,
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'batch_plan', batch_plan
        );
    END IF;

    resolve_preflight :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            false
        );
    IF COALESCE(
        (resolve_preflight->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_merge_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_preflight->>'blocker',
                    'semantic_debt_resolve_preflight_failed'
                ),
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'resolve_preflight', resolve_preflight,
            'batch_plan', batch_plan
        );
    END IF;

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.existing_rows,
        payload.encoded_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.merged_doc_map,
        payload.merged_doc_map_records,
        payload.merged_tombstones,
        payload.merged_tombstone_records
    INTO
        generation,
        generation_validation,
        existing_rows,
        encoded_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map_out,
        native_doc_map_records,
        native_tombstones_out,
        native_tombstone_records
    FROM ii42_model_semantic_native_ingestion_merge_build_payload_from_encoded(
        index_name,
        native_payload,
        native_doc_map,
        native_tombstones,
        batch_plan,
        encoded_records,
        effective_head_size,
        false
    ) AS payload;

    IF encoded_rows = 0 AND delete_rows = 0 AND replace_rows = 0 THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_merge_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker', 'no_pending_records',
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'native_status_before', native_status_before,
            'batch_plan', batch_plan
        );
    END IF;
    IF generation IS NULL THEN
        RAISE EXCEPTION
            'ii42 encoded native merge apply did not build a payload';
    END IF;
    IF generation_validation NOT LIKE '%valid=true%' THEN
        RAISE EXCEPTION
            'ii42 encoded native merge apply built invalid payload: %',
            generation_validation;
    END IF;

    IF native_doc_map_records <> payload_rows THEN
        RAISE EXCEPTION
            'ii42 encoded native merge apply doc map has % rows but payload %',
            native_doc_map_records,
            payload_rows;
    END IF;

    resolve_lock :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            true
        );
    IF COALESCE(
        (resolve_lock->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_merge_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_lock->>'blocker',
                    'semantic_debt_resolve_lock_failed'
                ),
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_payload_validation', native_payload_validation,
            'native_payload_checksum_valid', native_payload_checksum_valid,
            'payload_validation', generation_validation,
            'payload_rows', payload_rows,
            'resolve_preflight', resolve_preflight,
            'resolve_lock', resolve_lock,
            'resolve_batch', resolve_batch,
            'batch_plan', batch_plan
        );
    END IF;

    publish_metadata := jsonb_build_object(
        'role', 'semantic_delta',
        'api_version', 'A210',
        'builder',
            'ii42_model_semantic_native_ingestion_apply_merge_from_encoded',
        'payload_format', 'EATMH002',
        'compact_payload', true,
        'materialization_source',
            'native_semantic_ingestion_encoded_records',
        'native_direct_semantic_ingestion', true,
        'native_append_merge_apply', true,
        'native_append_merge_apply_from_encoded', true,
        'native_doc_map_format', 'A210.doc_ord_doc_key_heap_tid_v1',
        'native_doc_map', native_doc_map_out,
        'native_tombstone_format', 'A210.doc_key_heap_tid_base_doc_ord_v1',
        'native_tombstones', native_tombstones_out,
        'native_tombstone_only_tail',
            payload_rows = 0 AND native_tombstone_records > 0,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'base_generation_id', generation_id,
        'delta_generation_id',
            ii42_model_mutable_semantic_delta_generation_id(index_name),
        'impact_head_size', effective_head_size,
        'generation_bytes', octet_length(generation),
        'native_bundle_format', 'II42NSB1',
        'previous_native_payload_sha256',
            native_metadata->>'native_payload_sha256',
        'source_batch',
            (batch_plan - 'records') || jsonb_build_object(
                'resolve_preflight', resolve_preflight,
                'resolve_lock', resolve_lock,
                'encoded_input_contract',
                    'A210.native_ingestion_encoded_records.v1'
            )
    );

    native_tail_store_status_after := ii42_index_native_semantic_tail_store(
        index_name,
        ii42_native_semantic_delta_bundle(generation, publish_metadata),
        payload_rows,
        CASE
            WHEN native_tombstone_records > 0
                THEN convert_to(native_tombstones_out::text, 'UTF8')
            ELSE ''::bytea
        END,
        native_tombstone_records
    );
    native_status_after := ii42_index_native_semantic_delta_status(index_name);
    native_tombstone_status_after :=
        ii42_index_native_semantic_tombstone_status(index_name);

    resolve_batch := ii42_model_semantic_native_ingestion_resolve_batch(
        debt_table,
        index_name,
        batch_plan,
        'ii42_model_semantic_native_ingestion_apply_merge_from_encoded',
        jsonb_build_object(
            'native_append_merge_apply',
                true,
            'native_append_merge_apply_from_encoded',
                true
        )
    );
    resolved_rows := COALESCE((resolve_batch->>'resolved_rows')::int4, 0);
    IF COALESCE((resolve_batch->>'ready')::boolean, false)
        IS DISTINCT FROM true
        OR resolved_rows <> COALESCE(
            (batch_plan->>'batch_row_count')::int4,
            0
        ) THEN
        RAISE EXCEPTION
            'ii42 encoded native merge apply batch resolve failed: %',
            resolve_batch;
    END IF;

    native_counter_sync := ii42_model_semantic_debt_sync_native_counters(
        debt_table,
        index_name
    );
    semantic_delta_status := ii42_model_mutable_semantic_delta_status(
        index_name
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_apply_merge_from_encoded',
        'index_name', index_name::text,
        'applied', true,
        'apply_blocker', 'none',
        'encoded_input_contract',
            'A210.native_ingestion_encoded_records.v1',
        'worker_handoff_contract',
            'A210.encoded_native_page_apply.v1',
        'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
        'existing_rows', existing_rows,
        'encoded_rows', encoded_rows,
        'delete_rows', delete_rows,
        'replace_rows', replace_rows,
        'resolved_rows', resolved_rows,
        'payload_rows', payload_rows,
        'payload_bytes', octet_length(generation),
        'payload_sha256', ii42_bytea_sha256(generation),
        'payload_validation', generation_validation,
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map_out,
        'native_tombstone_records', native_tombstone_records,
        'native_tombstone_only_tail',
            payload_rows = 0 AND native_tombstone_records > 0,
        'native_tombstones', native_tombstones_out,
        'native_tombstone_storage', 'native_tombstone_pages',
        'native_tail_store_status_after', native_tail_store_status_after,
        'native_tombstone_status_after', native_tombstone_status_after,
        'native_status_before', native_status_before,
        'native_status_after', native_status_after,
        'native_counter_sync', native_counter_sync,
        'semantic_delta_status', semantic_delta_status,
        'resolve_preflight', resolve_preflight,
        'resolve_lock', resolve_lock,
        'resolve_batch', resolve_batch,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_append_merge_from_encoded',
            'worker_handoff_contract',
                'A210.encoded_native_page_apply.v1',
            'source', 'pre_encoded_native_semantic_debt_log_batch_state',
            'target', 'native_semantic_pages',
            'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'existing_rows', existing_rows,
            'encoded_rows', encoded_rows,
            'delete_rows', delete_rows,
            'replace_rows', replace_rows,
            'resolved_rows', resolved_rows,
            'resolve_route', 'c_semantic_debt_resolve_batch',
            'resolve_batch_ready',
                COALESCE((resolve_batch->>'ready')::boolean, false),
            'resolve_batch_resolved_rows',
                COALESCE((resolve_batch->>'resolved_rows')::int4, 0),
            'payload_rows', payload_rows,
            'payload_bytes', octet_length(generation),
            'native_doc_map_records', native_doc_map_records,
            'native_tombstone_records', native_tombstone_records,
            'native_tombstone_only_tail',
                payload_rows = 0 AND native_tombstone_records > 0,
            'tail_store_route', 'c_native_semantic_tail_store',
            'uses_sql_temp_tables', false,
            'merge_payload_builder', 'c_native_merge_visibility_compact_builder',
            'heap_scan_required', false,
            'encoded_worker_data_plane_attached', true,
            'resolve_preflight_ready',
                COALESCE((resolve_preflight->>'ready')::boolean, false),
            'resolve_lock_ready',
                COALESCE((resolve_lock->>'ready')::boolean, false),
            'resolve_lock_matched_rows',
                COALESCE((resolve_lock->>'matched_rows')::int4, 0),
            'c_index_am_posting_ingestion_attached', false,
            'next_c_migration_step',
                'direct_native_semantic_posting_ingestion'
        ),
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_ingestion_apply_merge_from_encoded(
    regclass,
    jsonb,
    jsonb,
    int4
) IS
$ii42_comment$
Apply a bounded A210 native semantic append/merge batch from pre-encoded atom
rows. This is the worker-facing data-plane variant of native append/merge page
storage: it validates the native tail and encoded rows, writes the merged
EATMH002 tail plus tombstone pages, resolves the consumed SQL debt rows, and
syncs native counters without running the SQL row-by-row encoder.
Callers must already hold the per-index maintenance lock.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_tail_fold_build_payload(
    base_generation bytea,
    native_payload bytea,
    native_doc_map jsonb,
    native_tombstones jsonb,
    impact_head_size int4 DEFAULT 128
)
RETURNS TABLE(
    generation bytea,
    generation_validation text,
    base_rows int4,
    base_rows_kept int4,
    base_doc_id_missing_rows int4,
    base_duplicate_doc_ids int4,
    native_rows int4,
    tombstone_rows int4,
    payload_rows int4
)
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    doc_ids text[];
    atom_names text[];
    atom_sources int2[];
    doc_starts int4[];
    doc_atom_ids int4[];
    doc_impacts real[];
    head_starts int4[];
    head_doc_ords int4[];
    head_impacts real[];
    max_atom_id int4 := -1;
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic tail fold impact_head_size must be positive';
    END IF;

    generation := NULL;
    generation_validation := NULL;
    base_rows := 0;
    base_rows_kept := 0;
    base_doc_id_missing_rows := 0;
    base_duplicate_doc_ids := 0;
    native_rows := 0;
    tombstone_rows := 0;
    payload_rows := 0;

    SELECT
        count(*)::int4,
        count(*) FILTER (
            WHERE NULLIF(doc_id, '') IS NULL
        )::int4,
        (
            count(*) FILTER (
                WHERE NULLIF(doc_id, '') IS NOT NULL
            )
            - count(DISTINCT doc_id) FILTER (
                WHERE NULLIF(doc_id, '') IS NOT NULL
            )
        )::int4
    INTO base_rows, base_doc_id_missing_rows, base_duplicate_doc_ids
    FROM ii42_evidence_atom_dump_docs_with_ids(base_generation);

    IF base_doc_id_missing_rows > 0 OR base_duplicate_doc_ids > 0 THEN
        RETURN NEXT;
        RETURN;
    END IF;

    WITH raw_tombstones AS (
        SELECT
            entry.value->>'doc_key' AS doc_key,
            NULLIF(entry.value->>'base_doc_ord', '')::int4 AS base_doc_ord,
            COALESCE(entry.value->>'source_kind', 'native_tombstone')
                AS source_kind,
            0 AS source_priority
        FROM jsonb_array_elements(
            COALESCE(native_tombstones, '[]'::jsonb)
        ) AS entry(value)
        WHERE NULLIF(entry.value->>'doc_key', '') IS NOT NULL
        UNION ALL
        SELECT
            map_entry.value->>'doc_key' AS doc_key,
            NULLIF(map_entry.value->>'base_doc_ord', '')::int4 AS base_doc_ord,
            'native_tail_replacement' AS source_kind,
            1 AS source_priority
        FROM jsonb_array_elements(COALESCE(native_doc_map, '[]'::jsonb))
            AS map_entry(value)
        WHERE NULLIF(map_entry.value->>'doc_key', '') IS NOT NULL
            AND NULLIF(map_entry.value->>'base_doc_ord', '') IS NOT NULL
    ),
    tombstones AS (
        SELECT DISTINCT ON (doc_key)
            doc_key,
            base_doc_ord,
            source_kind
        FROM raw_tombstones
        ORDER BY doc_key, source_priority DESC
    ),
    base_docs AS (
        SELECT
            dump.doc_id AS doc_key,
            dump.doc_ord AS base_doc_ord,
            'base_generation' AS source_kind,
            dump.atom_ids,
            dump.atom_weights
        FROM ii42_evidence_atom_dump_docs_with_ids(base_generation) AS dump
        WHERE NULLIF(dump.doc_id, '') IS NOT NULL
            AND NOT EXISTS (
                SELECT 1
                FROM tombstones AS tomb
                WHERE tomb.doc_key = dump.doc_id
                    OR tomb.base_doc_ord = dump.doc_ord
            )
    ),
    native_docs AS (
        SELECT
            map_entry.value->>'doc_key' AS doc_key,
            NULLIF(map_entry.value->>'base_doc_ord', '')::int4
                AS base_doc_ord,
            'native_semantic_tail' AS source_kind,
            dump.atom_ids,
            dump.atom_weights
        FROM ii42_evidence_atom_dump_docs(native_payload) AS dump
        JOIN jsonb_array_elements(COALESCE(native_doc_map, '[]'::jsonb))
            AS map_entry(value)
            ON (map_entry.value->>'doc_ord')::int4 = dump.doc_ord
        WHERE NULLIF(map_entry.value->>'doc_key', '') IS NOT NULL
    ),
    candidate_docs AS (
        SELECT
            0 AS source_priority,
            doc_key,
            base_doc_ord,
            source_kind,
            atom_ids,
            atom_weights
        FROM base_docs
        UNION ALL
        SELECT
            1 AS source_priority,
            doc_key,
            base_doc_ord,
            source_kind,
            atom_ids,
            atom_weights
        FROM native_docs
    ),
    merged_docs AS (
        SELECT DISTINCT ON (doc_key)
            doc_key,
            base_doc_ord,
            source_kind,
            atom_ids,
            atom_weights
        FROM candidate_docs
        ORDER BY doc_key, source_priority DESC
    ),
    ordered_docs AS (
        SELECT
            (row_number() OVER (ORDER BY doc_key) - 1)::int4 AS doc_ord,
            doc_key,
            base_doc_ord,
            source_kind,
            atom_ids,
            atom_weights
        FROM merged_docs
    ),
    doc_bounds AS (
        SELECT
            doc_ord,
            doc_key,
            sum(cardinality(atom_ids)) OVER (ORDER BY doc_ord)::int4
                AS end_pos
        FROM ordered_docs
    ),
    postings AS (
        SELECT
            docs.doc_ord::int4,
            p.ord::int4,
            p.atom_id::int4,
            impacts.impact::real
        FROM ordered_docs AS docs
        JOIN LATERAL unnest(docs.atom_ids) WITH ORDINALITY
            AS p(atom_id, ord) ON true
        JOIN LATERAL unnest(docs.atom_weights) WITH ORDINALITY
            AS impacts(impact, ord) ON impacts.ord = p.ord
    ),
    max_atom AS (
        SELECT COALESCE(max(atom_id), -1)::int4 AS atom_id
        FROM postings
    ),
    heads AS (
        SELECT atom_id, doc_ord, impact
        FROM (
            SELECT
                atom_id,
                doc_ord,
                impact,
                row_number() OVER (
                    PARTITION BY atom_id
                    ORDER BY impact DESC, doc_ord
                ) AS rank
            FROM postings
        ) AS ranked
        WHERE rank <= impact_head_size
    ),
    head_counts AS (
        SELECT
            atom.atom_id,
            COALESCE(count(heads.doc_ord), 0)::int4 AS count
        FROM max_atom
        CROSS JOIN generate_series(0, max_atom.atom_id) AS atom(atom_id)
        LEFT JOIN heads ON heads.atom_id = atom.atom_id
        GROUP BY atom.atom_id
    ),
    head_bounds AS (
        SELECT
            atom_id,
            sum(count) OVER (ORDER BY atom_id)::int4 AS end_pos
        FROM head_counts
    )
    SELECT
        (SELECT count(*)::int4 FROM base_docs),
        (SELECT count(*)::int4 FROM native_docs),
        (SELECT count(*)::int4 FROM tombstones),
        (SELECT count(*)::int4 FROM merged_docs),
        (SELECT array_agg(doc_key ORDER BY doc_ord) FROM ordered_docs),
        (
            SELECT ARRAY[0]::int4[] || array_agg(end_pos ORDER BY doc_ord)
            FROM doc_bounds
        ),
        (SELECT array_agg(atom_id ORDER BY doc_ord, ord) FROM postings),
        (SELECT array_agg(impact ORDER BY doc_ord, ord) FROM postings),
        (SELECT atom_id FROM max_atom),
        (
            SELECT array_agg(format('atom:%s', atom.atom_id) ORDER BY atom.atom_id)
            FROM max_atom
            CROSS JOIN generate_series(0, max_atom.atom_id) AS atom(atom_id)
        ),
        (
            SELECT array_agg(1::int2 ORDER BY atom.atom_id)
            FROM max_atom
            CROSS JOIN generate_series(0, max_atom.atom_id) AS atom(atom_id)
        ),
        (
            SELECT ARRAY[0]::int4[] || array_agg(end_pos ORDER BY atom_id)
            FROM head_bounds
        ),
        (
            SELECT COALESCE(
                array_agg(doc_ord ORDER BY atom_id, impact DESC, doc_ord),
                ARRAY[]::int4[]
            )
            FROM heads
        ),
        (
            SELECT COALESCE(
                array_agg(impact ORDER BY atom_id, impact DESC, doc_ord),
                ARRAY[]::real[]
            )
            FROM heads
        )
    INTO
        base_rows_kept,
        native_rows,
        tombstone_rows,
        payload_rows,
        doc_ids,
        doc_starts,
        doc_atom_ids,
        doc_impacts,
        max_atom_id,
        atom_names,
        atom_sources,
        head_starts,
        head_doc_ords,
        head_impacts;

    IF native_rows = 0 OR payload_rows = 0 OR max_atom_id < 0 THEN
        RETURN NEXT;
        RETURN;
    END IF;

    generation := ii42_evidence_atom_build_generation(
        impact_head_size,
        doc_ids,
        atom_names,
        atom_sources,
        doc_starts,
        doc_atom_ids,
        doc_impacts,
        head_starts,
        head_doc_ords,
        head_impacts
    );
    generation_validation := ii42_evidence_atom_validate(generation);
    RETURN NEXT;
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_tail_fold_build_payload(
    bytea,
    bytea,
    jsonb,
    jsonb,
    int4
) IS
$ii42_comment$
Build the A210 native semantic tail-fold EATMH001 payload without temporary
tables. This legacy SQL/CTE plus C-builder helper is kept as a parity bridge;
the active maintenance fold path uses
ii42_model_semantic_native_tail_fold_build_payload_c(...) and reports
legacy_sql_cte_fold_builder_active=false in its native execution profile.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_tail_fold_build_payload_c(
    base_generation bytea,
    native_payload bytea,
    native_doc_map jsonb,
    native_tombstones jsonb,
    impact_head_size int4 DEFAULT 128
)
RETURNS TABLE(
    generation bytea,
    generation_validation text,
    base_rows int4,
    base_rows_kept int4,
    base_doc_id_missing_rows int4,
    base_duplicate_doc_ids int4,
    native_rows int4,
    tombstone_rows int4,
    payload_rows int4
)
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    native_doc_ords int4[] := ARRAY[]::int4[];
    native_doc_keys text[] := ARRAY[]::text[];
    native_base_doc_ords int4[] := ARRAY[]::int4[];
    tombstone_doc_keys text[] := ARRAY[]::text[];
    tombstone_base_doc_ords int4[] := ARRAY[]::int4[];
BEGIN
    IF impact_head_size IS NULL OR impact_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic tail fold impact_head_size must be positive';
    END IF;

    SELECT
        COALESCE(array_agg(doc_ord ORDER BY doc_ord), ARRAY[]::int4[]),
        COALESCE(array_agg(doc_key ORDER BY doc_ord), ARRAY[]::text[]),
        COALESCE(array_agg(base_doc_ord ORDER BY doc_ord), ARRAY[]::int4[])
    INTO native_doc_ords, native_doc_keys, native_base_doc_ords
    FROM (
        SELECT
            NULLIF(entry.value->>'doc_ord', '')::int4 AS doc_ord,
            entry.value->>'doc_key' AS doc_key,
            COALESCE(
                NULLIF(entry.value->>'base_doc_ord', '')::int4,
                -1
            ) AS base_doc_ord
        FROM jsonb_array_elements(COALESCE(native_doc_map, '[]'::jsonb))
            AS entry(value)
        WHERE NULLIF(entry.value->>'doc_key', '') IS NOT NULL
            AND NULLIF(entry.value->>'doc_ord', '') IS NOT NULL
    ) AS native_entries;

    SELECT
        COALESCE(array_agg(doc_key ORDER BY doc_key), ARRAY[]::text[]),
        COALESCE(array_agg(base_doc_ord ORDER BY doc_key), ARRAY[]::int4[])
    INTO tombstone_doc_keys, tombstone_base_doc_ords
    FROM (
        SELECT
            entry.value->>'doc_key' AS doc_key,
            COALESCE(
                NULLIF(entry.value->>'base_doc_ord', '')::int4,
                -1
            ) AS base_doc_ord
        FROM jsonb_array_elements(COALESCE(native_tombstones, '[]'::jsonb))
            AS entry(value)
        WHERE NULLIF(entry.value->>'doc_key', '') IS NOT NULL
    ) AS tombstone_entries;

    SELECT
        fold.generation,
        CASE
            WHEN fold.generation IS NULL THEN NULL
            ELSE ii42_evidence_atom_validate(fold.generation)
        END,
        fold.base_rows,
        fold.base_rows_kept,
        fold.base_doc_id_missing_rows,
        fold.base_duplicate_doc_ids,
        fold.native_rows,
        fold.tombstone_rows,
        fold.payload_rows
    INTO
        generation,
        generation_validation,
        base_rows,
        base_rows_kept,
        base_doc_id_missing_rows,
        base_duplicate_doc_ids,
        native_rows,
        tombstone_rows,
        payload_rows
    FROM ii42_evidence_atom_fold_generation(
        impact_head_size,
        base_generation,
        native_payload,
        native_doc_ords,
        native_doc_keys,
        native_base_doc_ords,
        tombstone_doc_keys,
        tombstone_base_doc_ords
    ) AS fold;

    RETURN NEXT;
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_tail_fold_build_payload_c(
    bytea,
    bytea,
    jsonb,
    jsonb,
    int4
) IS
$ii42_comment$
Build the A210 native semantic tail-fold EATMH001 payload through the C
`ii42_evidence_atom_fold_generation` merge/build helper. SQL still projects the
native doc-map and tombstone JSONB into typed arrays, but base/native/tombstone
deduplication, document ordering, impact-head rebuild, and payload encoding now
run in C instead of the legacy SQL CTE builder.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_tail_fold_plan(
    index_name regclass,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    generation_info jsonb;
    options jsonb;
    debt_table regclass;
    generation_table regclass;
    generation_id text;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    base_generation bytea;
    base_generation_profile jsonb := '{}'::jsonb;
    base_metadata jsonb := '{}'::jsonb;
    native_status text;
    native_validation text;
    native_tombstone_status text;
    native_tombstone_validation text;
    native_tail_payload_bundle bytea;
    native_tail_payload_metadata jsonb := '{}'::jsonb;
    native_bytes bytea;
    native_metadata jsonb := '{}'::jsonb;
    native_payload bytea;
    native_payload_profile jsonb := '{}'::jsonb;
    native_payload_validation text;
    native_doc_map jsonb := '[]'::jsonb;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_source text := 'none';
    native_payload_checksum_valid boolean := false;
    debt_status jsonb := '{}'::jsonb;
    debt_log_consistency jsonb := '{}'::jsonb;
    debt_log_consistent boolean := true;
    pending_total int8 := 0;
    failed_rows int8 := 0;
    base_rows int4 := 0;
    base_rows_kept int4 := 0;
    base_doc_id_missing_rows int4 := 0;
    base_duplicate_doc_ids int4 := 0;
    native_rows int4 := 0;
    tombstone_rows int4 := 0;
    payload_rows int4 := 0;
    generation bytea;
    generation_validation text;
    fold_manifest jsonb := '{}'::jsonb;
    fold_manifest_sha256 text;
    blocker text := 'none';
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic tail fold impact_head_size must be positive';
    END IF;

    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        blocker := 'semantic_debt_table_missing';
    ELSE
        debt_table := (options->>'semantic_debt_table')::regclass;
        debt_status := ii42_model_semantic_debt_status(debt_table, index_name);
        pending_total := COALESCE(
            (debt_status->>'pending_total_tuples')::int8,
            0
        );
        failed_rows := COALESCE((debt_status->>'failed_tuples')::int8, 0);
        debt_log_consistency :=
            ii42_model_semantic_debt_native_log_consistency(
                debt_table,
                index_name
            );
        debt_log_consistent := COALESCE(
            (
                debt_log_consistency
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean,
            false
        );
    END IF;

    IF blocker = 'none' THEN
        generation_info := ii42_model_generation_options(index_name);
        generation_table := (generation_info->>'generation_table')::regclass;
        generation_id := generation_info->>'generation_id';
        EXECUTE format(
            'SELECT generation, metadata FROM %s WHERE generation_id = $1',
            generation_table
        )
        INTO base_generation, base_metadata
        USING generation_id;

        IF base_generation IS NULL THEN
            blocker := 'base_generation_missing';
        ELSE
            SELECT to_jsonb(profile)
            INTO base_generation_profile
            FROM ii42_evidence_atom_profile(base_generation) AS profile;
        END IF;
    END IF;

    native_status := ii42_index_native_semantic_delta_status(index_name);
    native_validation := ii42_index_native_semantic_delta_validate(index_name);
    native_tombstone_status :=
        ii42_index_native_semantic_tombstone_status(index_name);
    native_tombstone_validation :=
        ii42_index_native_semantic_tombstone_validate(index_name);

    IF blocker = 'none' THEN
        IF native_status NOT LIKE '%present=true%' THEN
            blocker := 'native_semantic_tail_empty';
        ELSIF native_validation NOT LIKE '%valid=true%' THEN
            blocker := 'native_semantic_tail_invalid';
        ELSIF pending_total <> 0 OR failed_rows <> 0 THEN
            blocker := 'semantic_debt_not_converged';
        ELSIF debt_log_consistent IS DISTINCT FROM true THEN
            blocker := 'native_semantic_debt_log_not_converged';
        ELSE
            BEGIN
                native_tail_payload_bundle :=
                    ii42_index_native_semantic_tail_payload_load(
                    index_name
                );
                native_tail_payload_metadata :=
                    ii42_native_semantic_tail_metadata(
                        native_tail_payload_bundle
                    );
                native_bytes := ii42_native_semantic_tail_delta_payload(
                    native_tail_payload_bundle
                );
                native_metadata := ii42_native_semantic_delta_metadata(
                    native_bytes
                );
                native_payload := ii42_native_semantic_delta_payload(
                    native_bytes
                );
                native_payload_validation :=
                    ii42_evidence_atom_validate(native_payload);
                SELECT to_jsonb(profile)
                INTO native_payload_profile
                FROM ii42_evidence_atom_profile(native_payload) AS profile;
                native_payload_checksum_valid :=
                    native_metadata->>'native_payload_sha256' IS NOT NULL
                    AND native_metadata->>'native_payload_sha256'
                        = ii42_bytea_sha256(native_payload);
                native_doc_map := COALESCE(
                    native_metadata->'native_doc_map',
                    '[]'::jsonb
                );
                native_tombstones := COALESCE(
                    native_metadata->'native_tombstones',
                    '[]'::jsonb
                );
                IF COALESCE(native_metadata->>'role', '') <> 'semantic_delta'
                    OR COALESCE(
                        native_metadata->>'native_doc_map_format',
                        ''
                    ) <> 'A210.doc_ord_doc_key_heap_tid_v1'
                    OR jsonb_typeof(native_doc_map) <> 'array'
                    OR jsonb_array_length(native_doc_map) = 0
                    OR native_payload_validation NOT LIKE '%valid=true%'
                    OR native_payload_checksum_valid IS DISTINCT FROM true THEN
                    blocker := 'native_semantic_tail_not_foldable';
                END IF;
            EXCEPTION WHEN others THEN
                blocker := 'native_semantic_tail_load_failed';
            END;
        END IF;
    END IF;

    IF blocker = 'none' THEN
        IF native_tombstone_status LIKE '%present=true%' THEN
            IF native_tombstone_validation NOT LIKE '%valid=true%' THEN
                blocker := 'native_semantic_tombstone_invalid';
            ELSE
                BEGIN
                    native_tombstones := convert_from(
                        ii42_native_semantic_tail_tombstone_payload(
                            native_tail_payload_bundle
                        ),
                        'UTF8'
                    )::jsonb;
                    native_tombstone_source := 'native_tombstone_pages';
                EXCEPTION WHEN others THEN
                    blocker := 'native_semantic_tombstone_load_failed';
                END;
            END IF;
        ELSE
            native_tombstone_source := 'native_delta_metadata';
        END IF;
    END IF;

    IF blocker = 'none'
        AND jsonb_typeof(native_tombstones) IS DISTINCT FROM 'array' THEN
        blocker := 'native_semantic_tombstone_not_array';
    END IF;

    IF blocker = 'none' THEN
        SELECT
            payload.generation,
            payload.generation_validation,
            payload.base_rows,
            payload.base_rows_kept,
            payload.base_doc_id_missing_rows,
            payload.base_duplicate_doc_ids,
            payload.native_rows,
            payload.tombstone_rows,
            payload.payload_rows
        INTO
            generation,
            generation_validation,
            base_rows,
            base_rows_kept,
            base_doc_id_missing_rows,
            base_duplicate_doc_ids,
            native_rows,
            tombstone_rows,
            payload_rows
        FROM ii42_model_semantic_native_tail_fold_build_payload_c(
            base_generation,
            native_payload,
            native_doc_map,
            native_tombstones,
            effective_head_size
        ) AS payload;

        IF base_doc_id_missing_rows > 0 THEN
            blocker := 'base_generation_doc_ids_unavailable';
        ELSIF base_duplicate_doc_ids > 0 THEN
            blocker := 'base_generation_doc_ids_duplicate';
        ELSIF native_rows = 0 THEN
            blocker := 'native_doc_map_unavailable';
        ELSIF payload_rows = 0 THEN
            blocker := 'fold_payload_empty';
        ELSIF generation_validation NOT LIKE '%valid=true%' THEN
            blocker := 'fold_generation_invalid';
        ELSE
            fold_manifest := jsonb_build_object(
                'format', 'A210.native_tail_fold_manifest.v1',
                'manifest_hash_scope',
                    'A210.native_tail_fold_manifest_without_manifest_sha256',
                'index_oid', index_name::oid,
                'generation_id', generation_id,
                'impact_head_size', effective_head_size,
                'base_generation_sha256', ii42_bytea_sha256(base_generation),
                'base_generation_bytes', octet_length(base_generation),
                'base_generation_profile', base_generation_profile,
                'native_tail_bundle_sha256',
                    native_tail_payload_metadata
                        ->>'native_tail_bundle_sha256',
                'native_tail_bundle_bytes',
                    (
                        native_tail_payload_metadata
                        ->>'native_tail_bundle_bytes'
                    )::int8,
                'native_bundle_sha256', ii42_bytea_sha256(native_bytes),
                'native_payload_sha256', ii42_bytea_sha256(native_payload),
                'native_payload_profile', native_payload_profile,
                'native_metadata_payload_sha256',
                    native_metadata->>'native_payload_sha256',
                'native_doc_map_sha256',
                    ii42_bytea_sha256(convert_to(native_doc_map::text, 'UTF8')),
                'native_tombstone_source', native_tombstone_source,
                'native_tombstone_sha256',
                    ii42_bytea_sha256(convert_to(native_tombstones::text, 'UTF8')),
                'debt_log_snapshot_sha256',
                    ii42_bytea_sha256(
                        convert_to(
                            COALESCE(
                                debt_log_consistency->'loaded_snapshot',
                                'null'::jsonb
                            )::text,
                            'UTF8'
                        )
                    ),
                'base_rows', base_rows,
                'base_rows_kept', base_rows_kept,
                'native_rows', native_rows,
                'tombstone_rows', tombstone_rows,
                'payload_rows', payload_rows,
                'payload_bytes', octet_length(generation),
                'payload_sha256', ii42_bytea_sha256(generation),
                'payload_validation', generation_validation
            );
            fold_manifest_sha256 :=
                ii42_bytea_sha256(convert_to(fold_manifest::text, 'UTF8'));
            fold_manifest := fold_manifest || jsonb_build_object(
                'manifest_sha256', fold_manifest_sha256
            );
        END IF;
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_tail_fold_plan',
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'generation_id', generation_id,
        'impact_head_size', effective_head_size,
        'fold_ready', blocker = 'none',
        'fold_blocker', blocker,
        'base_rows', base_rows,
        'base_rows_kept', base_rows_kept,
        'base_doc_id_missing_rows', base_doc_id_missing_rows,
        'base_duplicate_doc_ids', base_duplicate_doc_ids,
        'native_rows', native_rows,
        'tombstone_rows', tombstone_rows,
        'payload_rows', payload_rows,
        'payload_format', CASE WHEN generation IS NULL THEN NULL ELSE 'EATMH001' END,
        'payload_bytes', CASE
            WHEN generation IS NULL THEN 0
            ELSE octet_length(generation)
        END,
        'payload_sha256', CASE
            WHEN generation IS NULL THEN NULL
            ELSE ii42_bytea_sha256(generation)
        END,
        'payload_validation', generation_validation,
        'native_status', native_status,
        'native_validation', native_validation,
        'native_payload_validation', native_payload_validation,
        'native_payload_checksum_valid', native_payload_checksum_valid,
        'native_tombstone_status', native_tombstone_status,
        'native_tombstone_validation', native_tombstone_validation,
        'native_tombstone_source', native_tombstone_source,
        'semantic_debt', debt_status,
        'native_debt_log_consistency', debt_log_consistency,
        'native_tail_fold_manifest', fold_manifest,
        'single_call_c_index_am_tail_fold_attached', false,
        'single_call_c_index_am_tail_fold_blocker',
            'single_call_c_index_am_tail_fold_not_attached',
        'tail_fold_contract_gap',
            'single_call_c_index_am_tail_fold_not_attached',
        'final_tail_fold_migration_target',
            'single_c_index_am_base_native_tombstone_fold',
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_tail_fold',
            'source', 'native_semantic_tail_plus_tombstones_plus_base_generation',
            'target', 'active_base_generation',
            'base_rows', base_rows,
            'base_rows_kept', base_rows_kept,
            'native_rows', native_rows,
            'tombstone_rows', tombstone_rows,
            'payload_rows', payload_rows,
            'payload_bytes', CASE
                WHEN generation IS NULL THEN 0
                ELSE octet_length(generation)
            END,
            'tail_payload_bundle_bytes',
                COALESCE(
                    native_tail_payload_metadata
                        ->>'native_tail_bundle_bytes',
                    '0'
                )::int8,
            'tail_payload_bundle_sha256',
                native_tail_payload_metadata
                    ->>'native_tail_bundle_sha256',
            'native_tombstone_source', native_tombstone_source,
            'native_debt_log_consistent', debt_log_consistent,
            'fold_manifest_format',
                fold_manifest->>'format',
            'fold_manifest_sha256',
                fold_manifest->>'manifest_sha256',
            'fold_input_profile_route', 'c_evidence_atom_profile',
            'base_generation_profile', base_generation_profile,
            'native_payload_profile', native_payload_profile,
            'uses_sql_temp_tables', false,
            'legacy_sql_cte_fold_builder_active', false,
            'fold_visibility_merge_route',
                'c_evidence_atom_fold_generation',
            'sql_projection_scope',
                'jsonb_doc_map_tombstones_to_typed_arrays_only',
            'fold_payload_builder', 'c_evidence_atom_fold_generation_builder',
            'tail_payload_load_route', 'c_native_semantic_tail_payload_load',
            'heap_scan_required', false,
            'c_index_am_fold_attached', false,
            'single_call_c_index_am_tail_fold_attached', false,
            'single_call_c_index_am_tail_fold_blocker',
                'single_call_c_index_am_tail_fold_not_attached',
            'tail_fold_contract_gap',
                'single_call_c_index_am_tail_fold_not_attached',
            'final_tail_fold_migration_target',
                'single_c_index_am_base_native_tombstone_fold',
            'next_c_migration_step',
                'single_call_c_index_am_base_native_tombstone_fold'
        ),
        'base_metadata', base_metadata,
        'base_generation_profile', base_generation_profile,
        'native_payload_profile', native_payload_profile,
        'native_metadata', native_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_tail_fold_plan(
    regclass,
    int4
) IS
$ii42_comment$
Plan an A210 native semantic tail fold. The fold is intentionally strict: it
only becomes ready when semantic debt has converged, native semantic/tombstone
pages validate, and the base generation exposes stable document ids.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_tail_fold(
    index_name regclass,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    generation_info jsonb;
    options jsonb;
    debt_table regclass;
    overlay_table regclass;
    generation_table regclass;
    generation_id text;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    base_generation bytea;
    base_generation_profile jsonb := '{}'::jsonb;
    base_metadata jsonb := '{}'::jsonb;
    native_status_before text;
    native_status_after text;
    native_validation text;
    native_tombstone_status_before text;
    native_tombstone_status_after text;
    native_tombstone_validation text;
    native_debt_log_status_after text;
    native_tail_payload_bundle bytea;
    native_tail_payload_metadata jsonb := '{}'::jsonb;
    native_bytes bytea;
    native_metadata jsonb := '{}'::jsonb;
    native_payload bytea;
    native_payload_profile jsonb := '{}'::jsonb;
    native_payload_validation text;
    native_doc_map jsonb := '[]'::jsonb;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_source text := 'none';
    native_payload_checksum_valid boolean := false;
    debt_status jsonb := '{}'::jsonb;
    debt_log_consistency jsonb := '{}'::jsonb;
    debt_log_consistent boolean := true;
    pending_total int8 := 0;
    failed_rows int8 := 0;
    base_rows int4 := 0;
    base_rows_kept int4 := 0;
    base_doc_id_missing_rows int4 := 0;
    base_duplicate_doc_ids int4 := 0;
    native_rows int4 := 0;
    tombstone_rows int4 := 0;
    payload_rows int4 := 0;
    generation bytea;
    generation_validation text;
    fold_manifest jsonb := '{}'::jsonb;
    fold_manifest_sha256 text;
    publish_metadata jsonb;
    blocker text := 'none';
    after_delta_status jsonb := '{}'::jsonb;
    overlay_deleted int8 := 0;
    debt_deleted int8 := 0;
    native_counter_sync jsonb := '{}'::jsonb;
    native_tail_clear_route text :=
        'c_native_semantic_tail_clear_via_model_generation_upsert';
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic tail fold impact_head_size must be positive';
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 native semantic tail fold requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the native tail-fold mutator, or use '
                || 'ii42_index_try_maintain(index).';
    END IF;

    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        overlay_table := (options->>'semantic_overlay_table')::regclass;
    END IF;

    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        blocker := 'semantic_debt_table_missing';
    ELSE
        debt_table := (options->>'semantic_debt_table')::regclass;
        debt_status := ii42_model_semantic_debt_status(debt_table, index_name);
        pending_total := COALESCE(
            (debt_status->>'pending_total_tuples')::int8,
            0
        );
        failed_rows := COALESCE((debt_status->>'failed_tuples')::int8, 0);
        debt_log_consistency :=
            ii42_model_semantic_debt_native_log_consistency(
                debt_table,
                index_name
            );
        debt_log_consistent := COALESCE(
            (
                debt_log_consistency
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean,
            false
        );
    END IF;

    IF blocker = 'none' THEN
        generation_info := ii42_model_generation_options(index_name);
        generation_table := (generation_info->>'generation_table')::regclass;
        generation_id := generation_info->>'generation_id';
        EXECUTE format(
            'SELECT generation, metadata FROM %s WHERE generation_id = $1',
            generation_table
        )
        INTO base_generation, base_metadata
        USING generation_id;

        IF base_generation IS NULL THEN
            blocker := 'base_generation_missing';
        ELSE
            SELECT to_jsonb(profile)
            INTO base_generation_profile
            FROM ii42_evidence_atom_profile(base_generation) AS profile;
        END IF;
    END IF;

    native_status_before := ii42_index_native_semantic_delta_status(index_name);
    native_validation := ii42_index_native_semantic_delta_validate(index_name);
    native_tombstone_status_before :=
        ii42_index_native_semantic_tombstone_status(index_name);
    native_tombstone_validation :=
        ii42_index_native_semantic_tombstone_validate(index_name);

    IF blocker = 'none' THEN
        IF native_status_before NOT LIKE '%present=true%' THEN
            blocker := 'native_semantic_tail_empty';
        ELSIF native_validation NOT LIKE '%valid=true%' THEN
            blocker := 'native_semantic_tail_invalid';
        ELSIF pending_total <> 0 OR failed_rows <> 0 THEN
            blocker := 'semantic_debt_not_converged';
        ELSIF debt_log_consistent IS DISTINCT FROM true THEN
            blocker := 'native_semantic_debt_log_not_converged';
        ELSE
            BEGIN
                native_tail_payload_bundle :=
                    ii42_index_native_semantic_tail_payload_load(
                    index_name
                );
                native_tail_payload_metadata :=
                    ii42_native_semantic_tail_metadata(
                        native_tail_payload_bundle
                    );
                native_bytes := ii42_native_semantic_tail_delta_payload(
                    native_tail_payload_bundle
                );
                native_metadata := ii42_native_semantic_delta_metadata(
                    native_bytes
                );
                native_payload := ii42_native_semantic_delta_payload(
                    native_bytes
                );
                native_payload_validation :=
                    ii42_evidence_atom_validate(native_payload);
                SELECT to_jsonb(profile)
                INTO native_payload_profile
                FROM ii42_evidence_atom_profile(native_payload) AS profile;
                native_payload_checksum_valid :=
                    native_metadata->>'native_payload_sha256' IS NOT NULL
                    AND native_metadata->>'native_payload_sha256'
                        = ii42_bytea_sha256(native_payload);
                native_doc_map := COALESCE(
                    native_metadata->'native_doc_map',
                    '[]'::jsonb
                );
                native_tombstones := COALESCE(
                    native_metadata->'native_tombstones',
                    '[]'::jsonb
                );
                IF COALESCE(native_metadata->>'role', '') <> 'semantic_delta'
                    OR COALESCE(
                        native_metadata->>'native_doc_map_format',
                        ''
                    ) <> 'A210.doc_ord_doc_key_heap_tid_v1'
                    OR jsonb_typeof(native_doc_map) <> 'array'
                    OR jsonb_array_length(native_doc_map) = 0
                    OR native_payload_validation NOT LIKE '%valid=true%'
                    OR native_payload_checksum_valid IS DISTINCT FROM true THEN
                    blocker := 'native_semantic_tail_not_foldable';
                END IF;
            EXCEPTION WHEN others THEN
                blocker := 'native_semantic_tail_load_failed';
            END;
        END IF;
    END IF;

    IF blocker = 'none' THEN
        IF native_tombstone_status_before LIKE '%present=true%' THEN
            IF native_tombstone_validation NOT LIKE '%valid=true%' THEN
                blocker := 'native_semantic_tombstone_invalid';
            ELSE
                BEGIN
                    native_tombstones := convert_from(
                        ii42_native_semantic_tail_tombstone_payload(
                            native_tail_payload_bundle
                        ),
                        'UTF8'
                    )::jsonb;
                    native_tombstone_source := 'native_tombstone_pages';
                EXCEPTION WHEN others THEN
                    blocker := 'native_semantic_tombstone_load_failed';
                END;
            END IF;
        ELSE
            native_tombstone_source := 'native_delta_metadata';
        END IF;
    END IF;

    IF blocker = 'none'
        AND jsonb_typeof(native_tombstones) IS DISTINCT FROM 'array' THEN
        blocker := 'native_semantic_tombstone_not_array';
    END IF;

    IF blocker = 'none' THEN
        SELECT
            payload.generation,
            payload.generation_validation,
            payload.base_rows,
            payload.base_rows_kept,
            payload.base_doc_id_missing_rows,
            payload.base_duplicate_doc_ids,
            payload.native_rows,
            payload.tombstone_rows,
            payload.payload_rows
        INTO
            generation,
            generation_validation,
            base_rows,
            base_rows_kept,
            base_doc_id_missing_rows,
            base_duplicate_doc_ids,
            native_rows,
            tombstone_rows,
            payload_rows
        FROM ii42_model_semantic_native_tail_fold_build_payload_c(
            base_generation,
            native_payload,
            native_doc_map,
            native_tombstones,
            effective_head_size
        ) AS payload;

        IF base_doc_id_missing_rows > 0 THEN
            blocker := 'base_generation_doc_ids_unavailable';
        ELSIF base_duplicate_doc_ids > 0 THEN
            blocker := 'base_generation_doc_ids_duplicate';
        ELSIF native_rows = 0 THEN
            blocker := 'native_doc_map_unavailable';
        ELSIF payload_rows = 0 THEN
            blocker := 'fold_payload_empty';
        ELSIF generation_validation NOT LIKE '%valid=true%' THEN
            blocker := 'fold_generation_invalid';
        ELSE
            fold_manifest := jsonb_build_object(
                'format', 'A210.native_tail_fold_manifest.v1',
                'manifest_hash_scope',
                    'A210.native_tail_fold_manifest_without_manifest_sha256',
                'index_oid', index_name::oid,
                'generation_id', generation_id,
                'impact_head_size', effective_head_size,
                'base_generation_sha256', ii42_bytea_sha256(base_generation),
                'base_generation_bytes', octet_length(base_generation),
                'base_generation_profile', base_generation_profile,
                'native_tail_bundle_sha256',
                    native_tail_payload_metadata
                        ->>'native_tail_bundle_sha256',
                'native_tail_bundle_bytes',
                    (
                        native_tail_payload_metadata
                        ->>'native_tail_bundle_bytes'
                    )::int8,
                'native_bundle_sha256', ii42_bytea_sha256(native_bytes),
                'native_payload_sha256', ii42_bytea_sha256(native_payload),
                'native_payload_profile', native_payload_profile,
                'native_metadata_payload_sha256',
                    native_metadata->>'native_payload_sha256',
                'native_doc_map_sha256',
                    ii42_bytea_sha256(convert_to(native_doc_map::text, 'UTF8')),
                'native_tombstone_source', native_tombstone_source,
                'native_tombstone_sha256',
                    ii42_bytea_sha256(convert_to(native_tombstones::text, 'UTF8')),
                'debt_log_snapshot_sha256',
                    ii42_bytea_sha256(
                        convert_to(
                            COALESCE(
                                debt_log_consistency->'loaded_snapshot',
                                'null'::jsonb
                            )::text,
                            'UTF8'
                        )
                    ),
                'base_rows', base_rows,
                'base_rows_kept', base_rows_kept,
                'native_rows', native_rows,
                'tombstone_rows', tombstone_rows,
                'payload_rows', payload_rows,
                'payload_bytes', octet_length(generation),
                'payload_sha256', ii42_bytea_sha256(generation),
                'payload_validation', generation_validation
            );
            fold_manifest_sha256 :=
                ii42_bytea_sha256(convert_to(fold_manifest::text, 'UTF8'));
            fold_manifest := fold_manifest || jsonb_build_object(
                'manifest_sha256', fold_manifest_sha256
            );
        END IF;
    END IF;

    IF blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_tail_fold',
            'index_name', index_name::text,
            'applied', false,
            'fold_blocker', blocker,
            'generation_table', generation_table::text,
            'generation_id', generation_id,
            'base_rows', base_rows,
            'native_rows', native_rows,
            'tombstone_rows', tombstone_rows,
            'payload_rows', payload_rows,
            'native_status_before', native_status_before,
            'native_validation', native_validation,
            'native_tombstone_status_before', native_tombstone_status_before,
            'native_tombstone_validation', native_tombstone_validation,
            'native_debt_log_consistency', debt_log_consistency,
            'native_execution_profile', jsonb_build_object(
                'route', 'plpgsql_native_tail_fold',
                'source',
                    'native_semantic_tail_plus_tombstones_plus_base_generation',
                'target', 'active_base_generation',
                'base_rows', base_rows,
                'base_rows_kept', base_rows_kept,
                'native_rows', native_rows,
                'tombstone_rows', tombstone_rows,
                'payload_rows', payload_rows,
                'payload_bytes', 0,
                'tail_payload_bundle_bytes',
                    COALESCE(
                        native_tail_payload_metadata
                            ->>'native_tail_bundle_bytes',
                        '0'
                    )::int8,
                'tail_payload_bundle_sha256',
                    native_tail_payload_metadata
                        ->>'native_tail_bundle_sha256',
                'native_tombstone_source', native_tombstone_source,
                'native_debt_log_consistent', debt_log_consistent,
                'fold_input_profile_route', 'c_evidence_atom_profile',
                'base_generation_profile', base_generation_profile,
                'native_payload_profile', native_payload_profile,
                'uses_sql_temp_tables', false,
                'legacy_sql_cte_fold_builder_active', false,
                'fold_visibility_merge_route',
                    'c_evidence_atom_fold_generation',
                'sql_projection_scope',
                    'jsonb_doc_map_tombstones_to_typed_arrays_only',
                'fold_payload_builder',
                    'c_evidence_atom_fold_generation_builder',
                'tail_payload_load_route',
                    'c_native_semantic_tail_payload_load',
                'heap_scan_required', false,
                'c_index_am_fold_attached', false,
                'single_call_c_index_am_tail_fold_attached', false,
                'single_call_c_index_am_tail_fold_blocker',
                    'single_call_c_index_am_tail_fold_not_attached',
                'tail_fold_contract_gap',
                    'single_call_c_index_am_tail_fold_not_attached',
                'final_tail_fold_migration_target',
                    'single_c_index_am_base_native_tombstone_fold',
                'next_c_migration_step',
                    'single_call_c_index_am_base_native_tombstone_fold'
            ),
            'semantic_debt', debt_status,
            'single_call_c_index_am_tail_fold_attached', false,
            'single_call_c_index_am_tail_fold_blocker',
                'single_call_c_index_am_tail_fold_not_attached',
            'tail_fold_contract_gap',
                'single_call_c_index_am_tail_fold_not_attached',
            'final_tail_fold_migration_target',
                'single_c_index_am_base_native_tombstone_fold'
        );
    END IF;

    publish_metadata := jsonb_build_object(
        'role', 'base_generation',
        'api_version', 'A210',
        'builder', 'ii42_model_semantic_native_tail_fold',
        'payload_format', 'EATMH001',
        'compact_payload', false,
        'folded_native_semantic_tail', true,
        'native_tombstone_source', native_tombstone_source,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'base_generation_id', generation_id,
        'impact_head_size', effective_head_size,
        'base_rows_before', base_rows,
        'base_rows_kept', base_rows_kept,
        'native_rows_folded', native_rows,
        'tombstone_rows_folded', tombstone_rows,
        'payload_rows', payload_rows,
        'generation_bytes', octet_length(generation),
        'native_tail_fold_manifest', fold_manifest,
        'previous_base_metadata', base_metadata,
        'base_generation_profile', base_generation_profile,
        'native_payload_profile', native_payload_profile,
        'previous_native_metadata', native_metadata
    );

    PERFORM ii42_model_generation_upsert(
        index_name,
        generation,
        publish_metadata
    );

    IF overlay_table IS NOT NULL THEN
        EXECUTE format(
            'DELETE FROM %s WHERE index_oid = $1 AND generation_id = $2',
            overlay_table
        )
        USING index_name::oid, generation_id;
        GET DIAGNOSTICS overlay_deleted = ROW_COUNT;
    END IF;
    IF debt_table IS NOT NULL THEN
        EXECUTE format(
            'DELETE FROM %s WHERE index_oid = $1 AND generation_id = $2',
            debt_table
        )
        USING index_name::oid, generation_id;
        GET DIAGNOSTICS debt_deleted = ROW_COUNT;
    END IF;

    native_status_after := ii42_index_native_semantic_delta_status(index_name);
    native_tombstone_status_after :=
        ii42_index_native_semantic_tombstone_status(index_name);
    native_debt_log_status_after :=
        ii42_index_native_semantic_debt_log_status(index_name);
    native_counter_sync :=
        ii42_model_semantic_debt_sync_configured_native_counters(index_name);
    after_delta_status := ii42_model_mutable_semantic_delta_status(index_name);

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_tail_fold',
        'index_name', index_name::text,
        'applied', true,
        'fold_blocker', 'none',
        'generation_table', generation_table::text,
        'generation_id', generation_id,
        'impact_head_size', effective_head_size,
        'base_rows', base_rows,
        'base_rows_kept', base_rows_kept,
        'native_rows', native_rows,
        'tombstone_rows', tombstone_rows,
        'payload_rows', payload_rows,
        'payload_format', 'EATMH001',
        'payload_bytes', octet_length(generation),
        'payload_sha256', ii42_bytea_sha256(generation),
        'payload_validation', generation_validation,
        'native_status_before', native_status_before,
        'native_status_after', native_status_after,
        'native_tail_clear_route', native_tail_clear_route,
        'native_tombstone_status_before', native_tombstone_status_before,
        'native_tombstone_status_after', native_tombstone_status_after,
        'native_debt_log_status_after', native_debt_log_status_after,
        'native_debt_log_consistency_before', debt_log_consistency,
        'native_tail_fold_manifest', fold_manifest,
        'single_call_c_index_am_tail_fold_attached', false,
        'single_call_c_index_am_tail_fold_blocker',
            'single_call_c_index_am_tail_fold_not_attached',
        'tail_fold_contract_gap',
            'single_call_c_index_am_tail_fold_not_attached',
        'final_tail_fold_migration_target',
            'single_c_index_am_base_native_tombstone_fold',
        'overlay_rows_deleted', overlay_deleted,
        'debt_rows_deleted', debt_deleted,
        'native_counter_sync', native_counter_sync,
        'semantic_delta_status', after_delta_status,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_tail_fold',
            'source', 'native_semantic_tail_plus_tombstones_plus_base_generation',
            'target', 'active_base_generation',
            'base_rows', base_rows,
            'base_rows_kept', base_rows_kept,
            'native_rows', native_rows,
            'tombstone_rows', tombstone_rows,
            'payload_rows', payload_rows,
            'payload_bytes', octet_length(generation),
            'tail_payload_bundle_bytes',
                COALESCE(
                    native_tail_payload_metadata
                        ->>'native_tail_bundle_bytes',
                    '0'
                )::int8,
            'tail_payload_bundle_sha256',
                native_tail_payload_metadata
                    ->>'native_tail_bundle_sha256',
            'native_tombstone_source', native_tombstone_source,
            'native_debt_log_consistent', debt_log_consistent,
            'fold_manifest_format',
                fold_manifest->>'format',
            'fold_manifest_sha256',
                fold_manifest->>'manifest_sha256',
            'fold_input_profile_route', 'c_evidence_atom_profile',
            'base_generation_profile', base_generation_profile,
            'native_payload_profile', native_payload_profile,
            'uses_sql_temp_tables', false,
            'legacy_sql_cte_fold_builder_active', false,
            'fold_visibility_merge_route',
                'c_evidence_atom_fold_generation',
            'sql_projection_scope',
                'jsonb_doc_map_tombstones_to_typed_arrays_only',
            'fold_payload_builder', 'c_evidence_atom_fold_generation_builder',
            'tail_payload_load_route', 'c_native_semantic_tail_payload_load',
            'heap_scan_required', false,
            'tail_clear_route', native_tail_clear_route,
            'c_index_am_fold_attached', false,
            'single_call_c_index_am_tail_fold_attached', false,
            'single_call_c_index_am_tail_fold_blocker',
                'single_call_c_index_am_tail_fold_not_attached',
            'tail_fold_contract_gap',
                'single_call_c_index_am_tail_fold_not_attached',
            'final_tail_fold_migration_target',
                'single_c_index_am_base_native_tombstone_fold',
            'next_c_migration_step',
                'single_call_c_index_am_base_native_tombstone_fold'
        ),
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_tail_fold(
    regclass,
    int4
) IS
$ii42_comment$
Fold a converged native semantic tail and native tombstone segment into the
active model base generation. This is the active-generation compaction step for
mutable BM25+SAE indexes: after success, foreground queries no longer need the
native semantic tail or tombstone side pages for the folded generation.
Callers must already hold the per-index maintenance lock; ordinary callers
should use ii42_index_try_maintain(index) instead of invoking this mutator
directly.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_tail_fold_apply_locked(
    index_name regclass,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_native_tail_fold_apply_locked'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_semantic_native_tail_fold_apply_locked(
    regclass,
    int4
) IS
$ii42_comment$
Run the A210 native semantic tail-fold apply path while the caller already owns
the per-index maintenance lock. This is a C/SPI lifecycle seam around the
existing C-builder/native-page primitives: it keeps the direct fold result
shape, adds wrapper/manifest diagnostics, and keeps the final single C/index-AM
tail-fold implementation explicitly unattached.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_tail_fold_manifest_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_table regclass;
    generation_id text;
    generation bytea;
    metadata jsonb := '{}'::jsonb;
    manifest jsonb := '{}'::jsonb;
    payload_profile jsonb := '{}'::jsonb;
    payload_validation text;
    payload_sha256 text;
    payload_bytes int8 := 0;
    computed_manifest_sha256 text;
    manifest_payload_rows int4;
    manifest_payload_bytes int8;
    manifest_index_oid oid;
    manifest_present boolean := false;
    format_valid boolean := false;
    hash_scope_valid boolean := false;
    manifest_hash_valid boolean := false;
    index_oid_valid boolean := false;
    generation_id_valid boolean := false;
    payload_hash_valid boolean := false;
    payload_bytes_valid boolean := false;
    payload_rows_valid boolean := false;
    payload_validation_valid boolean := false;
    manifest_valid boolean := false;
    validation_reason text := 'native_tail_fold_manifest_missing';
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'generation_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_table option',
            index_name;
    END IF;
    IF NULLIF(options->>'generation_id', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    generation_table := (options->>'generation_table')::regclass;
    generation_id := options->>'generation_id';
    EXECUTE format(
        'SELECT generation, metadata FROM %s WHERE generation_id = $1',
        generation_table
    )
    INTO generation, metadata
    USING generation_id;
    metadata := COALESCE(metadata, '{}'::jsonb);

    IF generation IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_tail_fold_manifest_status',
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'generation_id', generation_id,
            'manifest_present', false,
            'manifest_valid', false,
            'validation_reason', 'base_generation_missing'
        );
    END IF;

    manifest := COALESCE(metadata->'native_tail_fold_manifest', '{}'::jsonb);
    manifest_present := jsonb_typeof(manifest) = 'object'
        AND manifest <> '{}'::jsonb;
    payload_bytes := octet_length(generation);
    payload_sha256 := ii42_bytea_sha256(generation);
    payload_validation := ii42_evidence_atom_validate(generation);
    SELECT to_jsonb(profile)
    INTO payload_profile
    FROM ii42_evidence_atom_profile(generation) AS profile;

    IF manifest_present THEN
        computed_manifest_sha256 :=
            ii42_bytea_sha256(
                convert_to((manifest - 'manifest_sha256')::text, 'UTF8')
            );
        manifest_payload_rows := CASE
            WHEN COALESCE(manifest->>'payload_rows', '') ~ '^[0-9]+$'
            THEN (manifest->>'payload_rows')::int4
            ELSE NULL
        END;
        manifest_payload_bytes := CASE
            WHEN COALESCE(manifest->>'payload_bytes', '') ~ '^[0-9]+$'
            THEN (manifest->>'payload_bytes')::int8
            ELSE NULL
        END;
        manifest_index_oid := CASE
            WHEN COALESCE(manifest->>'index_oid', '') ~ '^[0-9]+$'
            THEN (manifest->>'index_oid')::oid
            ELSE NULL
        END;

        format_valid := COALESCE(
            manifest->>'format' = 'A210.native_tail_fold_manifest.v1',
            false
        );
        hash_scope_valid := COALESCE(
            manifest->>'manifest_hash_scope' =
                'A210.native_tail_fold_manifest_without_manifest_sha256',
            false
        );
        manifest_hash_valid :=
            NULLIF(manifest->>'manifest_sha256', '') IS NOT NULL
            AND manifest->>'manifest_sha256' = computed_manifest_sha256;
        index_oid_valid := COALESCE(
            manifest_index_oid = index_name::oid,
            false
        );
        generation_id_valid := COALESCE(
            manifest->>'generation_id' = generation_id,
            false
        );
        payload_hash_valid := COALESCE(
            manifest->>'payload_sha256' = payload_sha256,
            false
        );
        payload_bytes_valid := COALESCE(
            manifest_payload_bytes = payload_bytes,
            false
        );
        payload_rows_valid := COALESCE(
            manifest_payload_rows =
                COALESCE((payload_profile->>'doc_count')::int4, -1),
            false
        );
        payload_validation_valid := COALESCE(
            manifest->>'payload_validation' = payload_validation
            AND payload_validation LIKE '%valid=true%',
            false
        );
    END IF;

    manifest_valid := manifest_present
        AND format_valid
        AND hash_scope_valid
        AND manifest_hash_valid
        AND index_oid_valid
        AND generation_id_valid
        AND payload_hash_valid
        AND payload_bytes_valid
        AND payload_rows_valid
        AND payload_validation_valid;

    validation_reason := CASE
        WHEN manifest_valid THEN 'ok'
        WHEN NOT manifest_present THEN 'native_tail_fold_manifest_missing'
        WHEN NOT format_valid THEN 'native_tail_fold_manifest_format_invalid'
        WHEN NOT hash_scope_valid THEN 'native_tail_fold_manifest_hash_scope_invalid'
        WHEN NOT manifest_hash_valid THEN 'native_tail_fold_manifest_hash_mismatch'
        WHEN NOT index_oid_valid THEN 'native_tail_fold_manifest_index_mismatch'
        WHEN NOT generation_id_valid THEN 'native_tail_fold_manifest_generation_mismatch'
        WHEN NOT payload_hash_valid THEN 'native_tail_fold_payload_hash_mismatch'
        WHEN NOT payload_bytes_valid THEN 'native_tail_fold_payload_bytes_mismatch'
        WHEN NOT payload_rows_valid THEN 'native_tail_fold_payload_rows_mismatch'
        WHEN NOT payload_validation_valid THEN 'native_tail_fold_payload_invalid'
        ELSE 'native_tail_fold_manifest_invalid'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_tail_fold_manifest_status',
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'generation_id', generation_id,
        'manifest_present', manifest_present,
        'manifest_valid', manifest_valid,
        'validation_reason', validation_reason,
        'manifest_sha256', manifest->>'manifest_sha256',
        'computed_manifest_sha256', computed_manifest_sha256,
        'manifest_hash_valid', manifest_hash_valid,
        'format_valid', format_valid,
        'hash_scope_valid', hash_scope_valid,
        'index_oid_valid', index_oid_valid,
        'generation_id_valid', generation_id_valid,
        'payload_hash_valid', payload_hash_valid,
        'payload_bytes_valid', payload_bytes_valid,
        'payload_rows_valid', payload_rows_valid,
        'payload_validation_valid', payload_validation_valid,
        'payload_sha256', payload_sha256,
        'payload_bytes', payload_bytes,
        'payload_validation', payload_validation,
        'payload_profile', payload_profile,
        'native_tail_fold_manifest', manifest
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_tail_fold_manifest_status(
    regclass
) IS
$ii42_comment$
Validate the persisted A210 native tail-fold manifest on the active model base
generation. This is the post-fold lifecycle check that remains available after
native semantic/tombstone/debt-log side pages have been cleared.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded(
    index_name regclass,
    batch_plan jsonb,
    encoded_records jsonb,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    debt_table regclass;
    generation_id text;
    overlay_status jsonb;
    native_status_before text;
    native_status_after text;
    semantic_delta_status jsonb := '{}'::jsonb;
    native_counter_sync jsonb := '{}'::jsonb;
    record_info jsonb;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    pending_total int4 := 0;
    batch_rows int4 := 0;
    encoded_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
    resolved_rows int4 := 0;
    generation bytea;
    generation_validation text;
    payload_rows int4 := 0;
    native_doc_map jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    publish_metadata jsonb;
    apply_blocker text := 'none';
    resolve_batch jsonb := '{}'::jsonb;
    resolve_preflight jsonb := '{}'::jsonb;
    resolve_lock jsonb := '{}'::jsonb;
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic ingestion impact_head_size must be positive';
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 encoded native semantic empty-tail apply requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the encoded native empty-tail mutator, or use '
                || 'ii42_index_try_maintain(index).';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL
        OR NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic overlay/debt reloptions',
            index_name;
    END IF;

    overlay_table := (options->>'semantic_overlay_table')::regclass;
    debt_table := (options->>'semantic_debt_table')::regclass;
    overlay_status := ii42_model_mutable_overlay_status(
        overlay_table,
        index_name
    );
    native_status_before := ii42_index_native_semantic_delta_status(index_name);

    pending_total := COALESCE(
        (
            batch_plan
            #>>'{ingestion_plan,record_stream_pending_total_tuples}'
        )::int4,
        0
    );
    batch_rows := COALESCE((batch_plan->>'batch_row_count')::int4, 0);

    apply_blocker := CASE
        WHEN COALESCE(batch_plan->>'operation', '')
            <> 'semantic_native_ingestion_batch_plan'
            THEN 'invalid_batch_plan'
        WHEN COALESCE(batch_plan->>'index_name', '') <> index_name::text
            THEN 'batch_index_mismatch'
        WHEN COALESCE((overlay_status->>'delta_rows')::int4, 0) > 0
            OR COALESCE((overlay_status->>'tombstone_rows')::int4, 0) > 0
            THEN 'sql_overlay_not_empty'
        WHEN native_status_before LIKE '%present=true%'
            THEN 'native_semantic_tail_not_empty'
        WHEN COALESCE(
            (batch_plan->>'record_stream_batch_ready')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        WHEN pending_total = 0 OR batch_rows = 0
            THEN 'no_native_records'
        WHEN batch_rows <> pending_total
            THEN 'partial_batch_not_safe_for_empty_tail_apply'
        WHEN COALESCE((batch_plan->>'delete_rows')::int4, 0) > 0
            THEN 'delete_records_require_native_tombstone_layout'
        WHEN COALESCE((batch_plan->>'replace_rows')::int4, 0) > 0
            THEN 'replace_records_require_native_tombstone_layout'
        ELSE 'none'
    END;

    IF apply_blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_empty_tail_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker', apply_blocker,
            'direct_empty_tail_apply_attached', true,
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'batch_plan', batch_plan
        );
    END IF;

    resolve_preflight :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            false
        );
    IF COALESCE(
        (resolve_preflight->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_empty_tail_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_preflight->>'blocker',
                    'semantic_debt_resolve_preflight_failed'
                ),
            'direct_empty_tail_apply_attached', true,
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'resolve_preflight', resolve_preflight,
            'batch_plan', batch_plan
        );
    END IF;

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.encoded_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.native_doc_map,
        payload.native_doc_map_records
    INTO
        generation,
        generation_validation,
        encoded_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map,
        native_doc_map_records
    FROM ii42_model_semantic_native_ingestion_build_payload_from_encoded(
        index_name,
        batch_plan,
        encoded_records,
        effective_head_size,
        false
    ) AS payload;

    IF encoded_rows <> batch_rows THEN
        RAISE EXCEPTION
            'ii42 encoded native apply had % rows but batch expected % rows',
            encoded_rows,
            batch_rows;
    END IF;
    IF delete_rows > 0 OR replace_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 encoded empty-tail apply received delete/replace rows: %/%',
            delete_rows,
            replace_rows;
    END IF;
    IF generation IS NULL OR generation_validation NOT LIKE '%valid=true%' THEN
        RAISE EXCEPTION
            'ii42 encoded native apply built invalid payload: %',
            generation_validation;
    END IF;
    IF payload_rows <> encoded_rows THEN
        RAISE EXCEPTION
            'ii42 encoded native apply payload has % rows but encoded % rows',
            payload_rows,
            encoded_rows;
    END IF;
    IF native_doc_map_records <> encoded_rows THEN
        RAISE EXCEPTION
            'ii42 encoded native apply doc map has % rows but encoded % rows',
            native_doc_map_records,
            encoded_rows;
    END IF;

    resolve_lock :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            true
        );
    IF COALESCE(
        (resolve_lock->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation',
                'semantic_native_ingestion_apply_empty_tail_from_encoded',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_lock->>'blocker',
                    'semantic_debt_resolve_lock_failed'
                ),
            'direct_empty_tail_apply_attached', true,
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'payload_validation', generation_validation,
            'payload_rows', payload_rows,
            'resolve_preflight', resolve_preflight,
            'resolve_lock', resolve_lock,
            'resolve_batch', resolve_batch,
            'batch_plan', batch_plan
        );
    END IF;

    publish_metadata := jsonb_build_object(
        'role', 'semantic_delta',
        'api_version', 'A210',
        'builder',
            'ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded',
        'payload_format', 'EATMH002',
        'compact_payload', true,
        'materialization_source',
            'native_semantic_ingestion_encoded_records',
        'native_direct_semantic_ingestion', true,
        'native_empty_tail_apply', true,
        'native_empty_tail_apply_from_encoded', true,
        'native_doc_map_format', 'A210.doc_ord_doc_key_heap_tid_v1',
        'native_doc_map', native_doc_map,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'base_generation_id', generation_id,
        'delta_generation_id',
            ii42_model_mutable_semantic_delta_generation_id(index_name),
        'impact_head_size', effective_head_size,
        'generation_bytes', octet_length(generation),
        'native_bundle_format', 'II42NSB1',
        'source_batch',
            (batch_plan - 'records') || jsonb_build_object(
                'resolve_preflight', resolve_preflight,
                'resolve_lock', resolve_lock,
                'encoded_input_contract',
                    'A210.native_ingestion_encoded_records.v1'
            )
    );

    native_status_after := ii42_index_native_semantic_delta_store(
        index_name,
        ii42_native_semantic_delta_bundle(generation, publish_metadata),
        encoded_rows
    );

    resolve_batch := ii42_model_semantic_native_ingestion_resolve_batch(
        debt_table,
        index_name,
        batch_plan,
        'ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded',
        jsonb_build_object(
            'native_empty_tail_apply',
                true,
            'native_empty_tail_apply_from_encoded',
                true
        )
    );
    resolved_rows := COALESCE((resolve_batch->>'resolved_rows')::int4, 0);
    IF COALESCE((resolve_batch->>'ready')::boolean, false)
        IS DISTINCT FROM true
        OR resolved_rows <> batch_rows THEN
        RAISE EXCEPTION
            'ii42 encoded native empty-tail apply batch resolve failed: %',
            resolve_batch;
    END IF;

    native_counter_sync := ii42_model_semantic_debt_sync_native_counters(
        debt_table,
        index_name
    );
    semantic_delta_status := ii42_model_mutable_semantic_delta_status(
        index_name
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_apply_empty_tail_from_encoded',
        'index_name', index_name::text,
        'applied', true,
        'apply_blocker', 'none',
        'direct_empty_tail_apply_attached', true,
        'encoded_input_contract',
            'A210.native_ingestion_encoded_records.v1',
        'worker_handoff_contract',
            'A210.encoded_native_page_apply.v1',
        'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
        'encoded_rows', encoded_rows,
        'resolved_rows', resolved_rows,
        'payload_bytes', octet_length(generation),
        'payload_sha256', ii42_bytea_sha256(generation),
        'payload_validation', generation_validation,
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map,
        'native_status_before', native_status_before,
        'native_status_after', native_status_after,
        'native_counter_sync', native_counter_sync,
        'semantic_delta_status', semantic_delta_status,
        'resolve_preflight', resolve_preflight,
        'resolve_lock', resolve_lock,
        'resolve_batch', resolve_batch,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_empty_tail_apply_from_encoded',
            'worker_handoff_contract',
                'A210.encoded_native_page_apply.v1',
            'source', 'pre_encoded_native_semantic_debt_log_batch_state',
            'target', 'native_semantic_pages',
            'batch_manifest_sha256', batch_plan->>'batch_manifest_sha256',
            'encoded_input_contract',
                'A210.native_ingestion_encoded_records.v1',
            'encoded_rows', encoded_rows,
            'resolved_rows', resolved_rows,
            'resolve_route', 'c_semantic_debt_resolve_batch',
            'resolve_batch_ready',
                COALESCE((resolve_batch->>'ready')::boolean, false),
            'resolve_batch_resolved_rows',
                COALESCE((resolve_batch->>'resolved_rows')::int4, 0),
            'payload_rows', payload_rows,
            'payload_bytes', octet_length(generation),
            'native_doc_map_records', native_doc_map_records,
            'tail_store_route', 'c_native_semantic_delta_store',
            'uses_sql_temp_tables', false,
            'empty_tail_payload_builder',
                'c_native_ingestion_compact_generation_builder',
            'heap_scan_required', false,
            'encoded_worker_data_plane_attached', true,
            'resolve_preflight_ready',
                COALESCE((resolve_preflight->>'ready')::boolean, false),
            'resolve_lock_ready',
                COALESCE((resolve_lock->>'ready')::boolean, false),
            'resolve_lock_matched_rows',
                COALESCE((resolve_lock->>'matched_rows')::int4, 0),
            'c_index_am_posting_ingestion_attached', false,
            'next_c_migration_step',
                'direct_native_semantic_posting_ingestion'
        ),
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_native_ingestion_apply_empty_tail_from_encoded(
    regclass,
    jsonb,
    jsonb,
    int4
) IS
$ii42_comment$
Apply a bounded empty-tail A210 native semantic ingestion batch from
pre-encoded atom rows. This is the worker-facing data-plane variant of guarded
empty-tail native page storage: it validates the encoded rows against the batch
manifest, stores an EATMH002 native semantic tail, resolves the consumed debt
rows, and syncs native debt counters without running the SQL row-by-row encoder.
Callers must already hold the per-index maintenance lock.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_native_ingestion_apply_empty_tail(
    index_name regclass,
    max_rows int4 DEFAULT NULL,
    impact_head_size int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    debt_table regclass;
    generation_id text;
    overlay_status jsonb;
    batch_plan jsonb;
    native_status_before text;
    native_status_after text;
    semantic_delta_status jsonb := '{}'::jsonb;
    native_counter_sync jsonb := '{}'::jsonb;
    record_info jsonb;
    effective_head_size int4 := COALESCE(impact_head_size, 128);
    pending_total int4 := 0;
    batch_rows int4 := 0;
    encoded_rows int4 := 0;
    encode_failed_rows int4 := 0;
    delete_rows int4 := 0;
    replace_rows int4 := 0;
    resolved_rows int4 := 0;
    generation bytea;
    generation_validation text;
    payload_rows int4 := 0;
    native_doc_map jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    publish_metadata jsonb;
    apply_blocker text := 'none';
    resolve_batch jsonb := '{}'::jsonb;
    resolve_preflight jsonb := '{}'::jsonb;
    resolve_lock jsonb := '{}'::jsonb;
BEGIN
    IF effective_head_size <= 0 THEN
        RAISE EXCEPTION
            'ii42 native semantic ingestion impact_head_size must be positive';
    END IF;
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 native semantic empty-tail apply requires caller-owned maintenance lock'
            USING HINT =
                'Acquire ii42_index_try_maintenance_lock(index) before calling '
                || 'the native empty-tail mutator, or use '
                || 'ii42_index_try_maintain(index).';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL
        OR NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic overlay/debt reloptions',
            index_name;
    END IF;

    overlay_table := (options->>'semantic_overlay_table')::regclass;
    debt_table := (options->>'semantic_debt_table')::regclass;
    overlay_status := ii42_model_mutable_overlay_status(
        overlay_table,
        index_name
    );
    native_status_before := ii42_index_native_semantic_delta_status(index_name);
    batch_plan := ii42_model_semantic_native_ingestion_batch(
        index_name,
        max_rows
    );

    pending_total := COALESCE(
        (
            batch_plan
            #>>'{ingestion_plan,record_stream_pending_total_tuples}'
        )::int4,
        0
    );
    batch_rows := COALESCE((batch_plan->>'batch_row_count')::int4, 0);

    apply_blocker := CASE
        WHEN COALESCE((overlay_status->>'delta_rows')::int4, 0) > 0
            OR COALESCE((overlay_status->>'tombstone_rows')::int4, 0) > 0
            THEN 'sql_overlay_not_empty'
        WHEN native_status_before LIKE '%present=true%'
            THEN 'native_semantic_tail_not_empty'
        WHEN COALESCE(
            (batch_plan->>'record_stream_batch_ready')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN COALESCE(batch_plan->>'batch_blocker', 'batch_not_ready')
        WHEN pending_total = 0 OR batch_rows = 0
            THEN 'no_native_records'
        WHEN batch_rows <> pending_total
            THEN 'partial_batch_not_safe_for_empty_tail_apply'
        WHEN COALESCE((batch_plan->>'delete_rows')::int4, 0) > 0
            THEN 'delete_records_require_native_tombstone_layout'
        WHEN COALESCE((batch_plan->>'replace_rows')::int4, 0) > 0
            THEN 'replace_records_require_native_tombstone_layout'
        WHEN COALESCE(
            (batch_plan->>'all_encode_inputs_present')::boolean,
            false
        ) IS DISTINCT FROM true
            THEN 'missing_encode_input'
        ELSE 'none'
    END;

    IF apply_blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_empty_tail',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker', apply_blocker,
            'direct_empty_tail_apply_attached', true,
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'batch_plan', batch_plan
        );
    END IF;

    resolve_preflight :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            false
        );
    IF COALESCE(
        (resolve_preflight->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_empty_tail',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_preflight->>'blocker',
                    'semantic_debt_resolve_preflight_failed'
                ),
            'direct_empty_tail_apply_attached', true,
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'resolve_preflight', resolve_preflight,
            'batch_plan', batch_plan
        );
    END IF;

    SELECT
        payload.generation,
        payload.generation_validation,
        payload.encoded_rows,
        payload.encode_failed_rows,
        payload.delete_rows,
        payload.replace_rows,
        payload.payload_rows,
        payload.native_doc_map,
        payload.native_doc_map_records
    INTO
        generation,
        generation_validation,
        encoded_rows,
        encode_failed_rows,
        delete_rows,
        replace_rows,
        payload_rows,
        native_doc_map,
        native_doc_map_records
    FROM ii42_model_semantic_native_ingestion_build_payload(
        index_name,
        batch_plan,
        effective_head_size,
        true
    ) AS payload;

    IF encoded_rows <> batch_rows THEN
        RAISE EXCEPTION
            'ii42 native apply encoded % rows but batch expected % rows',
            encoded_rows,
            batch_rows;
    END IF;
    IF encode_failed_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 native apply had % encode failures',
            encode_failed_rows;
    END IF;
    IF delete_rows > 0 OR replace_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 empty-tail apply received delete/replace rows: %/%',
            delete_rows,
            replace_rows;
    END IF;
    IF generation IS NULL OR generation_validation NOT LIKE '%valid=true%' THEN
        RAISE EXCEPTION
            'ii42 native apply built invalid payload: %',
            generation_validation;
    END IF;
    IF payload_rows <> encoded_rows THEN
        RAISE EXCEPTION
            'ii42 native apply payload has % rows but encoded % rows',
            payload_rows,
            encoded_rows;
    END IF;

    IF native_doc_map_records <> encoded_rows THEN
        RAISE EXCEPTION
            'ii42 native apply doc map has % rows but encoded % rows',
            native_doc_map_records,
            encoded_rows;
    END IF;

    resolve_lock :=
        ii42_model_semantic_native_ingestion_resolve_preflight(
            debt_table,
            index_name,
            batch_plan,
            true
        );
    IF COALESCE(
        (resolve_lock->>'ready')::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_apply_empty_tail',
            'index_name', index_name::text,
            'applied', false,
            'apply_blocker',
                COALESCE(
                    resolve_lock->>'blocker',
                    'semantic_debt_resolve_lock_failed'
                ),
            'direct_empty_tail_apply_attached', true,
            'overlay_status', overlay_status,
            'native_status_before', native_status_before,
            'payload_validation', generation_validation,
            'payload_rows', payload_rows,
            'resolve_preflight', resolve_preflight,
            'resolve_lock', resolve_lock,
            'resolve_batch', resolve_batch,
            'batch_plan', batch_plan
        );
    END IF;

    publish_metadata := jsonb_build_object(
        'role', 'semantic_delta',
        'api_version', 'A210',
        'builder', 'ii42_model_semantic_native_ingestion_apply_empty_tail',
        'payload_format', 'EATMH002',
        'compact_payload', true,
        'materialization_source', 'native_semantic_ingestion_payload_plan',
        'native_direct_semantic_ingestion', true,
        'native_empty_tail_apply', true,
        'native_doc_map_format', 'A210.doc_ord_doc_key_heap_tid_v1',
        'native_doc_map', native_doc_map,
        'index_name', index_name::text,
        'index_oid', index_name::oid,
        'base_generation_id', generation_id,
        'delta_generation_id',
            ii42_model_mutable_semantic_delta_generation_id(index_name),
        'impact_head_size', effective_head_size,
        'generation_bytes', octet_length(generation),
        'native_bundle_format', 'II42NSB1',
        'source_batch',
            (batch_plan - 'records') || jsonb_build_object(
                'resolve_preflight', resolve_preflight,
                'resolve_lock', resolve_lock
            )
    );

    native_status_after := ii42_index_native_semantic_delta_store(
        index_name,
        ii42_native_semantic_delta_bundle(generation, publish_metadata),
        encoded_rows
    );

    resolve_batch := ii42_model_semantic_native_ingestion_resolve_batch(
        debt_table,
        index_name,
        batch_plan,
        'ii42_model_semantic_native_ingestion_apply_empty_tail',
        jsonb_build_object('native_empty_tail_apply', true)
    );
    resolved_rows := COALESCE((resolve_batch->>'resolved_rows')::int4, 0);
    IF COALESCE((resolve_batch->>'ready')::boolean, false)
        IS DISTINCT FROM true
        OR resolved_rows <> batch_rows THEN
        RAISE EXCEPTION
            'ii42 native empty-tail apply batch resolve failed: %',
            resolve_batch;
    END IF;

    native_counter_sync := ii42_model_semantic_debt_sync_native_counters(
        debt_table,
        index_name
    );
    semantic_delta_status := ii42_model_mutable_semantic_delta_status(
        index_name
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_native_ingestion_apply_empty_tail',
        'index_name', index_name::text,
        'applied', true,
        'apply_blocker', 'none',
        'direct_empty_tail_apply_attached', true,
        'encoded_rows', encoded_rows,
        'resolved_rows', resolved_rows,
        'payload_bytes', octet_length(generation),
        'payload_sha256', ii42_bytea_sha256(generation),
        'payload_validation', generation_validation,
        'native_doc_map_records', native_doc_map_records,
        'native_doc_map', native_doc_map,
        'native_status_before', native_status_before,
        'native_status_after', native_status_after,
        'native_counter_sync', native_counter_sync,
        'semantic_delta_status', semantic_delta_status,
        'resolve_preflight', resolve_preflight,
        'resolve_lock', resolve_lock,
        'resolve_batch', resolve_batch,
        'native_execution_profile', jsonb_build_object(
            'route', 'plpgsql_native_empty_tail_apply',
            'source', 'native_semantic_debt_log_batch_state',
            'target', 'native_semantic_pages',
            'encoded_rows', encoded_rows,
            'resolved_rows', resolved_rows,
            'resolve_route', 'c_semantic_debt_resolve_batch',
            'resolve_batch_ready',
                COALESCE((resolve_batch->>'ready')::boolean, false),
            'resolve_batch_resolved_rows',
                COALESCE((resolve_batch->>'resolved_rows')::int4, 0),
            'payload_rows', payload_rows,
            'payload_bytes', octet_length(generation),
            'native_doc_map_records', native_doc_map_records,
            'tail_store_route', 'c_native_semantic_delta_store',
            'uses_sql_temp_tables', false,
            'empty_tail_payload_builder',
                'c_native_ingestion_compact_generation_builder',
            'heap_scan_required', false,
            'c_index_am_posting_ingestion_attached', false,
            'next_c_migration_step',
                'direct_native_semantic_posting_ingestion'
        ),
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_native_ingestion_apply_empty_tail(
    regclass,
    int4,
    int4
) IS
$ii42_comment$
Apply a bounded native semantic ingestion batch directly into native semantic
pages only when the SQL overlay is empty, the native semantic tail is empty, and
the whole pending batch contains encode records only. This is the first guarded
direct native write path; it now shares the temp-table-free native ingestion
payload builder with the non-mutating readiness plan. It intentionally refuses
partial batches, replace records, and delete/tombstone records until native
append/merge-fold storage is available.
Callers must already hold the per-index maintenance lock.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_sync_native_counters(
    debt_table regclass,
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    debt_snapshot jsonb := '{}'::jsonb;
    debt_snapshot_bytes bytea := ''::bytea;
    debt_snapshot_byte_count int8 := 0;
    pending_total int8 := 0;
    pending_record_count int4 := 0;
    native_status text;
    native_log_status text;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    debt_snapshot := ii42_model_semantic_debt_native_log_snapshot(
        debt_table,
        index_name
    );
    pending_total := COALESCE(
        (debt_snapshot->>'pending_total_tuples')::int8,
        0
    );
    pending_record_count := CASE
        WHEN pending_total > 2147483647 THEN 2147483647
        ELSE pending_total::int4
    END;

    IF pending_total > 0 THEN
        debt_snapshot_bytes := convert_to(debt_snapshot::text, 'UTF8');
        debt_snapshot_byte_count := length(debt_snapshot_bytes);
        native_log_status := ii42_index_native_semantic_debt_log_store(
            index_name,
            debt_snapshot_bytes,
            pending_record_count
        );
    ELSE
        native_log_status := ii42_index_native_semantic_debt_log_clear(
            index_name
        );
    END IF;

    native_status := ii42_index_native_semantic_debt_set(
        index_name,
        CASE
            WHEN COALESCE(
                (debt_snapshot->>'pending_encode_tuples')::int8,
                0
            ) > 2147483647
                THEN 2147483647
            ELSE COALESCE(
                (debt_snapshot->>'pending_encode_tuples')::int8,
                0
            )::int4
        END,
        CASE
            WHEN COALESCE(
                (debt_snapshot->>'pending_replace_tuples')::int8,
                0
            ) > 2147483647
                THEN 2147483647
            ELSE COALESCE(
                (debt_snapshot->>'pending_replace_tuples')::int8,
                0
            )::int4
        END,
        CASE
            WHEN COALESCE(
                (debt_snapshot->>'pending_delete_tuples')::int8,
                0
            ) > 2147483647
                THEN 2147483647
            ELSE COALESCE(
                (debt_snapshot->>'pending_delete_tuples')::int8,
                0
            )::int4
        END,
        CASE
            WHEN COALESCE((debt_snapshot->>'failed_tuples')::int8, 0)
                > 2147483647
                THEN 2147483647
            ELSE COALESCE((debt_snapshot->>'failed_tuples')::int8, 0)::int4
        END,
        COALESCE(
            (debt_snapshot->>'pending_encode_bytes_estimate')::int8,
            0
        )
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_debt_sync_native_counters',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'native_index_am_counters_attached', true,
        'native_semantic_debt_counter_mirror_attached', true,
        'native_semantic_debt_ingestion_attached', false,
        'native_semantic_debt_log_synced', true,
        'native_semantic_debt_log_record_count', pending_record_count,
        'native_semantic_debt_log_bytes', debt_snapshot_byte_count,
        'native_semantic_debt_log_status', native_log_status,
        'pending_encode_tuples',
            COALESCE((debt_snapshot->>'pending_encode_tuples')::int8, 0),
        'pending_replace_tuples',
            COALESCE((debt_snapshot->>'pending_replace_tuples')::int8, 0),
        'pending_delete_tuples',
            COALESCE((debt_snapshot->>'pending_delete_tuples')::int8, 0),
        'pending_total_tuples', pending_total,
        'pending_encode_bytes_estimate',
            COALESCE(
                (debt_snapshot->>'pending_encode_bytes_estimate')::int8,
                0
            ),
        'failed_tuples',
            COALESCE((debt_snapshot->>'failed_tuples')::int8, 0),
        'expected_snapshot', debt_snapshot,
        'native_status', native_status
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_sync_native_counters(
    regclass,
    regclass
) IS
$ii42_comment$
Synchronize the SQL semantic debt ledger into the A210 native index-AM counter
mirror and deterministic native debt-log snapshot. This does not ingest semantic
postings natively; SQL ledger rows are still authoritative while the native log
keeps page storage, fold, and lifecycle behavior aligned with the existing
worker scheduler.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_sync_configured_native_counters(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    native_status text;
    native_log_status text;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        native_status := ii42_index_native_semantic_debt_set(
            index_name,
            0,
            0,
            0,
            0,
            0
        );
        native_log_status := ii42_index_native_semantic_debt_log_clear(
            index_name
        );
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_debt_sync_configured_native_counters',
            'index_name', index_name::text,
            'debt_table_configured', false,
            'native_index_am_counters_attached', true,
            'native_semantic_debt_counter_mirror_attached', true,
            'native_semantic_debt_ingestion_attached', false,
            'native_semantic_debt_log_synced', true,
            'native_semantic_debt_log_record_count', 0,
            'native_semantic_debt_log_bytes', 0,
            'native_semantic_debt_log_status', native_log_status,
            'pending_total_tuples', 0,
            'failed_tuples', 0,
            'native_status', native_status
        );
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    RETURN ii42_model_semantic_debt_sync_native_counters(
        debt_table,
        index_name
    ) || jsonb_build_object(
        'operation', 'semantic_debt_sync_configured_native_counters',
        'debt_table_configured', true
    );
END;
$$;

COMMENT ON FUNCTION
ii42_model_semantic_debt_sync_configured_native_counters(regclass) IS
$ii42_comment$
Synchronize or clear the native semantic debt counter mirror according to the
index reloptions. Lifecycle operations use this single helper after publishing,
deleting, or finalizing generations so the native metapage mirror cannot remain
stale after SQL overlay/debt rows change.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_record(
    debt_table regclass,
    index_name regclass,
    doc_key text,
    operation text DEFAULT 'encode',
    doc_ctid tid DEFAULT NULL,
    input_text text DEFAULT NULL,
    base_doc_ord int4 DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    resolved_base_doc_ord int4 := base_doc_ord;
    input_bytes int8 := 0;
    input_hash text;
    row_count int8;
    native_counter_sync jsonb;
BEGIN
    IF NULLIF(doc_key, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 semantic debt doc_key must not be empty';
    END IF;
    IF operation NOT IN ('encode', 'replace', 'delete') THEN
        RAISE EXCEPTION 'unsupported ii42 semantic debt operation: %',
            operation;
    END IF;
    IF operation IN ('encode', 'replace')
        AND NULLIF(input_text, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 semantic debt operation % requires input_text',
            operation;
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF resolved_base_doc_ord IS NULL AND doc_key LIKE 'base_doc_ord:%' THEN
        resolved_base_doc_ord :=
            substring(doc_key FROM '^base_doc_ord:([0-9]+)$')::int4;
    END IF;
    IF input_text IS NOT NULL THEN
        input_bytes := octet_length(input_text);
        input_hash := md5(input_text);
    END IF;

    EXECUTE format(
        'INSERT INTO %s ('
        || 'index_oid, index_name, generation_id, doc_key, heap_tid, '
        || 'base_doc_ord, operation, state, input_text, input_text_hash, '
        || 'input_bytes, metadata, updated_at'
        || ') VALUES ('
        || '$1, $2, $3, $4, $5, $6, $7, ''pending'', $8, $9, $10, '
        || 'COALESCE($11, ''{}''::jsonb), now()'
        || ') ON CONFLICT (index_oid, generation_id, doc_key) DO UPDATE SET '
        || 'index_name = EXCLUDED.index_name, '
        || 'heap_tid = EXCLUDED.heap_tid, '
        || 'base_doc_ord = EXCLUDED.base_doc_ord, '
        || 'operation = EXCLUDED.operation, '
        || 'state = ''pending'', '
        || 'input_text = EXCLUDED.input_text, '
        || 'input_text_hash = EXCLUDED.input_text_hash, '
        || 'input_bytes = EXCLUDED.input_bytes, '
        || 'last_error = NULL, '
        || 'metadata = EXCLUDED.metadata, '
        || 'updated_at = now(), '
        || 'resolved_at = NULL',
        debt_table
    )
    USING
        index_name::oid,
        index_name::text,
        generation_id,
        doc_key,
        doc_ctid,
        resolved_base_doc_ord,
        operation,
        input_text,
        input_hash,
        input_bytes,
        metadata;
    GET DIAGNOSTICS row_count = ROW_COUNT;
    native_counter_sync := jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_debt_sync_native_counters',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'native_semantic_debt_log_synced', false,
        'native_index_am_counters_attached', true,
        'native_semantic_debt_counter_mirror_attached', true,
        'sql_ledger_authoritative', true,
        'sync_deferred', true,
        'reason', 'deferred_until_post_commit_maintenance'
    );

    RETURN jsonb_build_object(
        'api_version', 'A200c',
        'operation', 'semantic_debt_record',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'doc_key', doc_key,
        'debt_operation', operation,
        'state', 'pending',
        'base_doc_ord', resolved_base_doc_ord,
        'input_bytes', input_bytes,
        'rows_affected', row_count,
        'native_counter_sync', native_counter_sync
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_record(
    regclass,
    regclass,
    text,
    text,
    tid,
    text,
    int4,
    jsonb
) IS
$ii42_comment$
Record or replace one A200c semantic debt row for a model-backed ii42 index.
This helper is intentionally SQL-ledger-only: it must not publish native
debt-log page bytes from the caller's transaction, because those native page
writes are not MVCC rollback-aware. Existing ii42 maintenance workers repair the
native debt-log mirror after commit while they hold the per-index maintenance
lock.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_resolve_c(
    debt_table regclass,
    index_name regclass,
    generation_id text,
    doc_key text,
    new_state text,
    error_message text,
    metadata jsonb
)
RETURNS jsonb
AS 'MODULE_PATHNAME',
    'ii42_model_semantic_debt_resolve_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_semantic_debt_resolve_c(
    regclass,
    regclass,
    text,
    text,
    text,
    text,
    jsonb
) IS
$ii42_comment$
C/SPI implementation of the A200d semantic debt state transition. The public
SQL wrapper validates state and resolves model options, while this helper owns
the guarded row update, attempt/error accounting, and native counter sync.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_resolve(
    debt_table regclass,
    index_name regclass,
    doc_key text DEFAULT NULL,
    new_state text DEFAULT 'encoded',
    error_message text DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
BEGIN
    IF new_state NOT IN ('encoded', 'failed', 'cleared') THEN
        RAISE EXCEPTION 'unsupported ii42 semantic debt resolved state: %',
            new_state;
    END IF;
    IF new_state = 'failed' AND NULLIF(error_message, '') IS NULL THEN
        RAISE EXCEPTION 'failed semantic debt resolution requires error_message';
    END IF;

    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    RETURN ii42_model_semantic_debt_resolve_c(
        debt_table,
        index_name,
        generation_id,
        doc_key,
        new_state,
        error_message,
        COALESCE(metadata, '{}'::jsonb)
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_resolve(
    regclass,
    regclass,
    text,
    text,
    text,
    jsonb
) IS
$ii42_comment$
Resolve pending A200c semantic debt rows as encoded, cleared, or failed. This
is the worker-facing state transition used by A200d/A200e semantic maintenance
and native semantic lifecycle apply paths. Callers may pass
`expected_debt_id`, `expected_operation`, `expected_input_text_hash`, or
`expected_base_doc_ord` in metadata to make a native/debt-log consumer resolve
only the exact row it consumed. The guarded update and native counter sync are
implemented by the C/SPI helper.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_status(
    debt_table regclass,
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    generation_id text;
    stats record;
    native_counter_state jsonb := '{}'::jsonb;
    native_counter_consistent boolean := false;
    native_log_consistency jsonb := '{}'::jsonb;
    native_log_snapshot_consistent boolean := false;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    EXECUTE format(
        'SELECT '
        || 'count(*) FILTER (WHERE state = ''pending'') AS pending_rows, '
        || 'count(*) FILTER (WHERE state = ''failed'') AS failed_rows, '
        || 'count(*) FILTER (WHERE state = ''encoded'') AS encoded_rows, '
        || 'count(*) FILTER (WHERE state = ''cleared'') AS cleared_rows, '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND operation = ''encode'''
        || ') AS pending_encode_rows, '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND operation = ''replace'''
        || ') AS pending_replace_rows, '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND operation = ''delete'''
        || ') AS pending_delete_rows, '
        || 'COALESCE(sum(input_bytes) '
        || 'FILTER (WHERE state = ''pending''), 0) '
        || 'AS pending_bytes_estimate, '
        || 'max(updated_at) AS latest_update, '
        || 'max(last_error) FILTER (WHERE state = ''failed'') '
        || 'AS latest_error '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2',
        debt_table
    )
    INTO stats
    USING index_name::oid, generation_id;

    BEGIN
        native_counter_state :=
            ii42_generation_cache_state_json(index_name)->'native_semantic_debt';
    EXCEPTION WHEN others THEN
        native_counter_state := jsonb_build_object(
            'counter_mirror_attached', false,
            'error', SQLERRM
        );
    END;
    native_counter_consistent :=
        COALESCE(
            (native_counter_state->>'counter_mirror_attached')::boolean,
            false
        )
        AND COALESCE(
            (native_counter_state->>'pending_encode_tuples')::int8,
            -1
        ) = COALESCE(stats.pending_encode_rows, 0)
        AND COALESCE(
            (native_counter_state->>'pending_replace_tuples')::int8,
            -1
        ) = COALESCE(stats.pending_replace_rows, 0)
        AND COALESCE(
            (native_counter_state->>'pending_delete_tuples')::int8,
            -1
        ) = COALESCE(stats.pending_delete_rows, 0)
        AND COALESCE(
            (native_counter_state->>'pending_total_tuples')::int8,
            -1
        ) = COALESCE(stats.pending_rows, 0)
        AND COALESCE(
            (native_counter_state->>'failed_tuples')::int8,
            -1
        ) = COALESCE(stats.failed_rows, 0)
        AND COALESCE(
            (native_counter_state->>'pending_encode_bytes_estimate')::int8,
            -1
        ) = COALESCE(stats.pending_bytes_estimate, 0);

    BEGIN
        native_log_consistency :=
            ii42_model_semantic_debt_native_log_consistency(
                debt_table,
                index_name
            );
        native_log_snapshot_consistent := COALESCE(
            (
                native_log_consistency
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean,
            false
        );
    EXCEPTION WHEN others THEN
        native_log_consistency := jsonb_build_object(
            'error',
                SQLERRM,
            'native_semantic_debt_log_snapshot_consistent',
                false
        );
        native_log_snapshot_consistent := false;
    END;

    RETURN jsonb_build_object(
        'api_version', 'A200c',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'debt_ledger_attached', true,
        'native_index_am_counters_attached', true,
        'native_semantic_debt_counter_mirror_attached', true,
        'native_semantic_debt_counter_mirror_consistent',
            native_counter_consistent,
        'native_semantic_page_storage_available', true,
        'native_semantic_page_storage_role',
            'materialized_semantic_delta_mirror_and_debt_log',
        'native_semantic_debt_log_pages_available', true,
        'native_semantic_debt_log_pages_attached',
            COALESCE(
                (native_counter_state->>'log_pages_attached')::boolean,
                false
            ),
        'native_semantic_debt_log_present',
            COALESCE(
                (native_counter_state->>'log_present')::boolean,
                false
            ),
        'native_semantic_debt_log_valid',
            COALESCE(
                (native_counter_state->>'log_valid')::boolean,
                true
            ),
        'native_semantic_debt_log_snapshot_consistent',
            native_log_snapshot_consistent,
        'native_semantic_debt_log_consistency',
            native_log_consistency,
        'native_semantic_debt_log_bytes',
            COALESCE((native_counter_state->>'log_bytes')::int8, 0),
        'native_semantic_debt_ingestion_attached', false,
        'semantic_debt_ingestion_source',
            'sql_debt_ledger_to_native_counter_mirror_to_overlay_then_native_mirror',
        'native_counter_mirror', native_counter_state,
        'pending_encode_tuples', COALESCE(stats.pending_encode_rows, 0),
        'pending_replace_tuples', COALESCE(stats.pending_replace_rows, 0),
        'pending_delete_tuples', COALESCE(stats.pending_delete_rows, 0),
        'pending_total_tuples', COALESCE(stats.pending_rows, 0),
        'pending_encode_bytes_estimate',
            COALESCE(stats.pending_bytes_estimate, 0),
        'failed_tuples', COALESCE(stats.failed_rows, 0),
        'encoded_tuples', COALESCE(stats.encoded_rows, 0),
        'cleared_tuples', COALESCE(stats.cleared_rows, 0),
        'semantic_stale',
            COALESCE(stats.pending_rows, 0) > 0
            OR COALESCE(stats.failed_rows, 0) > 0,
        'latest_update', stats.latest_update,
        'last_semantic_encode_error', stats.latest_error,
        'next_implementation_step', 'native_semantic_index_am_ingestion'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_status(regclass, regclass) IS
$ii42_comment$
Return A200c semantic debt ledger counters for a model-backed ii42 index. The
ledger is index-owned by OID/generation and is designed to be consumed by the
existing ii42 maintenance worker path in A200d.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_maintenance_plan(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    details_json jsonb;
    debt_status jsonb;
    overlay_status jsonb;
    semantic_delta_status jsonb;
    overlay_table regclass;
    debt_table regclass;
    detail_error text;
    debt_error text;
    overlay_error text;
    semantic_delta_error text;
    overlay_wal_backed boolean := false;
    debt_wal_backed boolean := false;
    pending_total int8 := 0;
    pending_encode_total int8 := 0;
    pending_replace_total int8 := 0;
    pending_delete_total int8 := 0;
    pending_bytes int8 := 0;
    failed_rows int8 := 0;
    native_debt_log_repair_due boolean := false;
    native_semantic_repair_or_clear_due boolean := false;
    native_direct_apply_due boolean := false;
    native_direct_apply_mode text := 'none';
    native_direct_apply_blocker text := 'none';
    native_tail_present boolean := false;
    native_tail_valid boolean := false;
    native_tail_doc_map_ready boolean := false;
    native_tail_rows int8 := 0;
    native_tail_tombstone_rows int8 := 0;
    native_tail_bytes int8 := 0;
    native_tail_fold_due boolean := false;
    delta_rows int8 := 0;
    tombstone_rows int8 := 0;
    delta_bytes int8 := 0;
    lexical_doc_threshold int4;
    lexical_delta_threshold int4;
    semantic_doc_threshold int4;
    semantic_delta_threshold int4;
    worker_max_rows int4;
    native_only_semantic_delta_maintenance boolean := false;
    maintenance_due boolean;
    materialized_delta_needs_publish boolean := false;
    materialized_delta_needs_delete boolean := false;
    materialized_delta_shared_publish_due boolean := false;
    urgent_due boolean;
    compaction_due boolean;
    reason text;
BEGIN
    options := ii42_index_model_options(index_name);

    BEGIN
        SELECT to_jsonb(details)
        INTO details_json
        FROM ii42_index_details(index_name) AS details;
    EXCEPTION WHEN others THEN
        detail_error := SQLERRM;
    END;

    lexical_doc_threshold := COALESCE(
        NULLIF((details_json->>'auto_rebuild_threshold')::int4, 0),
        1000
    );
    lexical_delta_threshold := COALESCE(
        NULLIF((details_json->>'auto_rebuild_delta_bytes')::int4, 0),
        16777216
    );
    semantic_doc_threshold := COALESCE(
        NULLIF((options->>'auto_rebuild_semantic_pending_docs')::int4, 0),
        lexical_doc_threshold,
        1000
    );
    semantic_delta_threshold := COALESCE(
        NULLIF((options->>'auto_rebuild_semantic_delta_bytes')::int4, 0),
        lexical_delta_threshold,
        16777216
    );
    worker_max_rows := COALESCE(
        NULLIF((options->>'semantic_maintenance_max_rows')::int4, 0),
        32
    );
    native_only_semantic_delta_maintenance := COALESCE(
        (options->>'native_semantic_delta_maintenance')::boolean,
        false
    );

    IF NULLIF(options->>'semantic_debt_table', '') IS NOT NULL THEN
        debt_table := (options->>'semantic_debt_table')::regclass;
        BEGIN
            debt_status := ii42_model_semantic_debt_status(
                debt_table,
                index_name
            );
            pending_total := COALESCE(
                (debt_status->>'pending_total_tuples')::int8,
                0
            );
            pending_encode_total := COALESCE(
                (debt_status->>'pending_encode_tuples')::int8,
                0
            );
            pending_replace_total := COALESCE(
                (debt_status->>'pending_replace_tuples')::int8,
                0
            );
            pending_delete_total := COALESCE(
                (debt_status->>'pending_delete_tuples')::int8,
                0
            );
            pending_bytes := COALESCE(
                (debt_status->>'pending_encode_bytes_estimate')::int8,
                0
            );
            failed_rows := COALESCE(
                (debt_status->>'failed_tuples')::int8,
                0
            );
            native_debt_log_repair_due := NOT COALESCE(
                (
                    debt_status
                    ->>'native_semantic_debt_log_snapshot_consistent'
                )::boolean,
                true
            );
        EXCEPTION WHEN others THEN
            debt_error := SQLERRM;
        END;

        SELECT c.relpersistence = 'p'
        INTO debt_wal_backed
        FROM pg_catalog.pg_class c
        WHERE c.oid = debt_table;
    END IF;

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        overlay_table := (options->>'semantic_overlay_table')::regclass;
        BEGIN
            overlay_status := ii42_model_mutable_overlay_status(
                overlay_table,
                index_name
            );
            delta_rows := COALESCE(
                (overlay_status->>'delta_rows')::int8,
                0
            );
            tombstone_rows := COALESCE(
                (overlay_status->>'tombstone_rows')::int8,
                0
            );
            delta_bytes := COALESCE(
                (overlay_status->>'semantic_delta_bytes')::int8,
                0
            );
        EXCEPTION WHEN others THEN
            overlay_error := SQLERRM;
        END;

        BEGIN
            semantic_delta_status :=
                ii42_model_mutable_semantic_delta_status(index_name);
            materialized_delta_needs_publish := COALESCE(
                (semantic_delta_status->>'needs_publish')::boolean,
                false
            );
            materialized_delta_needs_delete := COALESCE(
                (
                    semantic_delta_status
                    ->>'safe_to_delete_materialized_delta'
                )::boolean,
                false
            );
            materialized_delta_shared_publish_due := COALESCE(
                (
                    semantic_delta_status
                    ->>'shared_resident_publish_due'
                )::boolean,
                false
            );
            native_tail_rows := COALESCE(
                (semantic_delta_status->>'native_doc_map_records')::int8,
                0
            );
            native_tail_present := COALESCE(
                (
                    semantic_delta_status
                    ->>'native_semantic_delta_present'
                )::boolean,
                false
            );
            native_tail_valid := COALESCE(
                (
                    semantic_delta_status
                    ->>'native_semantic_delta_valid'
                )::boolean,
                false
            );
            native_tail_doc_map_ready := COALESCE(
                (
                    semantic_delta_status
                    ->>'native_doc_map_ready'
                )::boolean,
                false
            );
            native_tail_tombstone_rows := COALESCE(
                (semantic_delta_status->>'native_tombstone_records')::int8,
                0
            );
            native_tail_bytes := COALESCE(
                (semantic_delta_status->>'native_generation_bytes')::int8,
                0
            );
            native_semantic_repair_or_clear_due := COALESCE(
                (
                    semantic_delta_status
                    ->>'native_semantic_delta_repair_due'
                )::boolean,
                false
            )
            OR COALESCE(
                (
                    semantic_delta_status
                    ->>'native_semantic_delta_clear_due'
                )::boolean,
                false
            );
        EXCEPTION WHEN others THEN
            semantic_delta_error := SQLERRM;
        END;

        SELECT c.relpersistence = 'p'
        INTO overlay_wal_backed
        FROM pg_catalog.pg_class c
        WHERE c.oid = overlay_table;
    END IF;

    maintenance_due :=
        pending_total > 0
        OR native_debt_log_repair_due
        OR materialized_delta_needs_publish
        OR materialized_delta_needs_delete
        OR materialized_delta_shared_publish_due;
    urgent_due :=
        pending_total >= semantic_doc_threshold
        OR pending_bytes >= semantic_delta_threshold
        OR delta_bytes >= semantic_delta_threshold;
    compaction_due :=
        delta_rows > 0
        AND (
            delta_rows >= semantic_doc_threshold
            OR delta_bytes >= semantic_delta_threshold
        );
    native_tail_fold_due :=
        COALESCE(
            (
                semantic_delta_status
                ->>'native_direct_materialized_current'
            )::boolean,
            false
        )
        AND pending_total = 0
        AND failed_rows = 0
        AND (
            native_tail_rows >= semantic_doc_threshold
            OR native_tail_tombstone_rows >= semantic_doc_threshold
            OR native_tail_bytes >= semantic_delta_threshold
        );
    IF NOT native_only_semantic_delta_maintenance THEN
        native_direct_apply_blocker :=
            'native_semantic_delta_maintenance_disabled';
    ELSIF pending_total = 0 THEN
        native_direct_apply_blocker := 'no_pending_semantic_debt';
    ELSIF failed_rows > 0 THEN
        native_direct_apply_blocker := 'failed_semantic_debt_present';
    ELSIF native_debt_log_repair_due THEN
        native_direct_apply_blocker := 'native_semantic_debt_log_repair_due';
    ELSIF native_semantic_repair_or_clear_due THEN
        native_direct_apply_blocker := 'native_semantic_repair_or_clear_due';
    ELSIF native_tail_present
        AND native_tail_valid
        AND native_tail_doc_map_ready
    THEN
        native_direct_apply_due := true;
        native_direct_apply_mode := 'native_semantic_append_merge_apply';
        native_direct_apply_blocker := 'none';
    ELSIF NOT native_tail_present
        AND pending_encode_total = pending_total
        AND pending_replace_total = 0
        AND pending_delete_total = 0
        AND pending_total <= worker_max_rows
    THEN
        native_direct_apply_due := true;
        native_direct_apply_mode := 'native_semantic_empty_tail_apply';
        native_direct_apply_blocker := 'none';
    ELSIF pending_encode_total <> pending_total
        OR pending_replace_total > 0
        OR pending_delete_total > 0
    THEN
        native_direct_apply_blocker :=
            'empty_tail_requires_encode_only_full_batch';
    ELSIF pending_total > worker_max_rows THEN
        native_direct_apply_blocker :=
            'empty_tail_requires_full_pending_batch';
    ELSIF native_tail_present AND NOT native_tail_valid THEN
        native_direct_apply_blocker := 'native_semantic_tail_invalid';
    ELSIF native_tail_present AND NOT native_tail_doc_map_ready THEN
        native_direct_apply_blocker := 'native_doc_map_unavailable';
    ELSE
        native_direct_apply_blocker := 'native_semantic_direct_apply_blocked';
    END IF;
    maintenance_due := maintenance_due OR native_tail_fold_due;
    compaction_due := compaction_due OR native_tail_fold_due;

    reason := CASE
        WHEN overlay_table IS NULL OR debt_table IS NULL
            THEN 'semantic_overlay_or_debt_unconfigured'
        WHEN failed_rows > 0 AND pending_total = 0
            THEN 'failed_semantic_debt'
        WHEN native_debt_log_repair_due
            THEN 'native_semantic_debt_log_repair_due'
        WHEN native_direct_apply_due
            THEN 'native_semantic_direct_apply_due'
        WHEN native_tail_fold_due
            THEN 'native_semantic_tail_fold_due'
        WHEN compaction_due
            THEN 'semantic_compaction_due'
        WHEN materialized_delta_needs_publish
            THEN 'semantic_delta_generation_publish_due'
        WHEN materialized_delta_shared_publish_due
            THEN 'semantic_delta_shared_resident_publish_due'
        WHEN materialized_delta_needs_delete
            THEN 'semantic_delta_generation_delete_due'
        WHEN pending_total > 0 AND urgent_due
            THEN 'semantic_threshold_due'
        WHEN pending_total > 0
            THEN 'pending_semantic_debt'
        ELSE 'no_pending'
    END;

    RETURN jsonb_build_object(
        'api_version', 'A200e',
        'operation', 'semantic_maintenance_plan',
        'index_name', index_name::text,
        'maintenance_due', maintenance_due,
        'urgent_due', urgent_due,
        'compaction_due', compaction_due,
        'native_semantic_tail_fold_due', native_tail_fold_due,
        'reason', reason,
        'maintenance_priority', jsonb_build_object(
            'shared_resident_repair',
                materialized_delta_shared_publish_due,
            'native_semantic_repair_or_clear',
                native_semantic_repair_or_clear_due,
            'native_semantic_debt_log_repair',
                native_debt_log_repair_due,
            'native_semantic_direct_apply',
                native_direct_apply_due,
            'native_semantic_tail_fold',
                native_tail_fold_due,
            'urgent', urgent_due,
            'stale_lexical_debt',
                COALESCE((details_json->>'stale')::boolean, false),
            'hot_shared_preload_candidate',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_preload_resident'
                    )::boolean,
                    false
                ),
            'ordering',
                ARRAY[
                    'shared_resident_repair',
                    'native_semantic_repair_or_clear',
                    'native_semantic_debt_log_repair',
                    'native_semantic_direct_apply',
                    'native_semantic_tail_fold',
                    'lexical_delta_publish_due',
                    'tombstone_delta_publish_due',
                    'covered_delta_fold_due',
                    'urgent',
                    'stale',
                    'hot',
                    'auto_preload_active',
                    'semantic_delta_publish_or_delete',
                    'lexical_debt',
                    'semantic_debt',
                    'debt_bytes',
                    'preload_priority',
                    'relation_size',
                    'oid'
                ]::text[],
            'matches_c_worker_comparator', true,
            'matches_sql_due_helper', true
        ),
        'worker_batch_rows',
            GREATEST(1, LEAST(worker_max_rows, GREATEST(pending_total, 1))::int4),
        'maintenance_policy', jsonb_build_object(
            'native_only_semantic_delta_maintenance',
                native_only_semantic_delta_maintenance,
            'native_semantic_delta_maintenance_reloption',
                'native_semantic_delta_maintenance',
            'default_worker_route',
                CASE
                    WHEN native_only_semantic_delta_maintenance
                        THEN 'native_semantic_pages_only'
                    ELSE 'generation_table_bridge'
                END,
            'default_preserves_hot_shared_resident_policy',
                NOT native_only_semantic_delta_maintenance
        ),
        'thresholds', jsonb_build_object(
            'semantic_maintenance_max_rows', worker_max_rows,
            'auto_rebuild_semantic_pending_docs', semantic_doc_threshold,
            'auto_rebuild_semantic_delta_bytes', semantic_delta_threshold,
            'derived_from_lexical_auto_rebuild_threshold',
                NULLIF(options->>'auto_rebuild_semantic_pending_docs', '')
                    IS NULL,
            'derived_from_lexical_auto_rebuild_delta_bytes',
                NULLIF(options->>'auto_rebuild_semantic_delta_bytes', '')
                    IS NULL
        ),
        'semantic_debt', COALESCE(
            debt_status,
            jsonb_build_object(
                'debt_ledger_attached', debt_table IS NOT NULL,
                'pending_total_tuples', pending_total,
                'failed_tuples', failed_rows
            )
        ),
        'semantic_overlay', COALESCE(
            overlay_status,
            jsonb_build_object(
                'semantic_delta_overlay_attached', overlay_table IS NOT NULL,
                'delta_rows', delta_rows,
                'tombstone_rows', tombstone_rows,
                'semantic_delta_bytes', delta_bytes
            )
        ),
        'native_semantic_tail_fold', jsonb_build_object(
            'due', native_tail_fold_due,
            'native_direct_materialized_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_direct_materialized_current'
                    )::boolean,
                    false
                ),
            'native_doc_map_records', native_tail_rows,
            'native_tombstone_records', native_tail_tombstone_rows,
            'native_generation_bytes', native_tail_bytes,
            'semantic_doc_threshold', semantic_doc_threshold,
            'semantic_delta_threshold', semantic_delta_threshold,
            'requires_debt_converged', true,
            'pending_total_tuples', pending_total,
            'failed_tuples', failed_rows,
            'tail_fold_apply_locked_attached',
                to_regprocedure(
                    'ii42_model_semantic_native_tail_fold_apply_locked'
                    || '(regclass,int4)'
                ) IS NOT NULL,
            'tail_fold_apply_contract',
                CASE
                    WHEN to_regprocedure(
                        'ii42_model_semantic_native_tail_fold_apply_locked'
                        || '(regclass,int4)'
                    ) IS NOT NULL
                    THEN 'A210.native_tail_fold_apply_locked.v1'
                    ELSE NULL
                END,
            'execution_route',
                CASE
                    WHEN to_regprocedure(
                        'ii42_model_semantic_native_tail_fold_apply_locked'
                        || '(regclass,int4)'
                    ) IS NOT NULL
                    THEN 'ii42_model_semantic_native_tail_fold_apply_locked'
                    ELSE 'ii42_model_semantic_native_tail_fold'
                END,
            'single_call_c_index_am_tail_fold_attached', false,
            'single_call_c_index_am_tail_fold_blocker',
                'single_call_c_index_am_tail_fold_not_attached',
            'tail_fold_contract_gap',
                'single_call_c_index_am_tail_fold_not_attached',
            'final_tail_fold_migration_target',
                'single_c_index_am_base_native_tombstone_fold',
            'next_implementation_step',
                CASE
                    WHEN native_tail_fold_due
                        THEN 'run_native_semantic_tail_fold'
                    ELSE 'none'
                END
        ),
        'semantic_delta_generation', COALESCE(
            semantic_delta_status,
            jsonb_build_object(
                'api_version', 'A210',
                'semantic_delta_generation_available', false,
                'materialized_generation_current', false,
                'needs_publish', materialized_delta_needs_publish,
                'shared_resident_publish_due',
                    materialized_delta_shared_publish_due,
                'reason', COALESCE(
                    semantic_delta_error,
                    'semantic_delta_status_unavailable'
                )
            )
        ),
        'hardening', jsonb_build_object(
            'wal_backed_debt_table', debt_wal_backed,
            'wal_backed_overlay_table', overlay_wal_backed,
            'vacuum_safe_overlay_contract', true,
            'failed_encode_keeps_previous_generation_queryable', true,
            'delete_uses_tombstone_until_compaction', true,
            'native_index_am_semantic_pages_attached', true,
            'native_semantic_delta_maintenance_enabled',
                native_only_semantic_delta_maintenance,
            'native_semantic_direct_apply_due',
                native_direct_apply_due,
            'native_semantic_direct_apply_mode',
                native_direct_apply_mode,
            'native_semantic_missing_pages_trigger_republish', true,
            'native_semantic_orphan_pages_trigger_clear', true
        ),
        'native_semantic_direct_apply', jsonb_build_object(
            'due', native_direct_apply_due,
            'mode', native_direct_apply_mode,
            'blocker', native_direct_apply_blocker,
            'native_only_semantic_delta_maintenance',
                native_only_semantic_delta_maintenance,
            'pending_total_tuples', pending_total,
            'pending_encode_tuples', pending_encode_total,
            'pending_replace_tuples', pending_replace_total,
            'pending_delete_tuples', pending_delete_total,
            'failed_tuples', failed_rows,
            'worker_batch_rows', worker_max_rows,
            'debt_log_repair_blocker_clear',
                NOT native_debt_log_repair_due,
            'native_semantic_repair_blocker_clear',
                NOT native_semantic_repair_or_clear_due,
            'native_direct_materialized_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_direct_materialized_current'
                    )::boolean,
                    false
                ),
            'execution_route',
                'ii42_model_semantic_debt_maintain_internal',
            'next_implementation_step',
                CASE
                    WHEN native_direct_apply_due
                        THEN 'run_' || native_direct_apply_mode
                    ELSE 'none'
                END
        ),
        'raw', jsonb_build_object(
            'index_details', details_json,
            'model_options', options
        ),
        'errors', jsonb_build_object(
            'index_details_error', detail_error,
            'semantic_debt_error', debt_error,
            'semantic_overlay_error', overlay_error,
            'semantic_delta_error', semantic_delta_error
        )
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_maintenance_plan(regclass) IS
$ii42_comment$
Return the A200e semantic maintenance plan for a model-backed ii42 index. The
plan derives worker batch size and semantic debt/delta pressure from reloptions
without adding a separate SAE scheduler.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_record_index(
    index_name regclass,
    doc_key text,
    operation text DEFAULT 'encode',
    doc_ctid tid DEFAULT NULL,
    input_text text DEFAULT NULL,
    base_doc_ord int4 DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    result jsonb;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_debt_table option',
            index_name;
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    result := ii42_model_semantic_debt_record(
        debt_table,
        index_name,
        doc_key,
        operation,
        doc_ctid,
        input_text,
        base_doc_ord,
        jsonb_build_object(
                'recorded_by',
                'ii42_model_semantic_debt_record_index'
            )
            || COALESCE(metadata, '{}'::jsonb)
    );

    RETURN result || jsonb_build_object(
        'api_version', 'A200f',
        'configured_debt_table', debt_table::text,
        'foreground_dml_bridge', true
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_record_index(
    regclass,
    text,
    text,
    tid,
    text,
    int4,
    jsonb
) IS
$ii42_comment$
Record semantic debt through the index's configured debt-table reloption. This
A200f bridge is the foreground DML-facing SQL contract before native index-AM
semantic debt pages are attached.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_record_index_batch(
    index_name regclass,
    doc_keys text[],
    operation text DEFAULT 'encode',
    doc_ctids tid[] DEFAULT NULL,
    input_texts text[] DEFAULT NULL,
    base_doc_ords int4[] DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    debt_table regclass;
    generation_id text;
    requested_rows int4 := 0;
    row_count int8 := 0;
    native_counter_sync jsonb;
BEGIN
    requested_rows := COALESCE(cardinality(doc_keys), 0);
    IF requested_rows = 0 THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_debt_record_index_batch',
            'index_name', index_name::text,
            'requested_rows', 0,
            'rows_affected', 0,
            'state', 'empty'
        );
    END IF;
    IF operation NOT IN ('encode', 'replace', 'delete') THEN
        RAISE EXCEPTION 'unsupported ii42 semantic debt operation: %',
            operation;
    END IF;
    IF EXISTS (
        SELECT 1
        FROM unnest(doc_keys) AS doc_key
        WHERE NULLIF(doc_key, '') IS NULL
    ) THEN
        RAISE EXCEPTION 'ii42 semantic debt doc_key must not be empty';
    END IF;
    IF doc_ctids IS NOT NULL
        AND cardinality(doc_ctids) <> requested_rows THEN
        RAISE EXCEPTION
            'ii42 semantic debt doc_ctids length % does not match doc_keys length %',
            cardinality(doc_ctids),
            requested_rows;
    END IF;
    IF input_texts IS NOT NULL
        AND cardinality(input_texts) <> requested_rows THEN
        RAISE EXCEPTION
            'ii42 semantic debt input_texts length % does not match doc_keys length %',
            cardinality(input_texts),
            requested_rows;
    END IF;
    IF base_doc_ords IS NOT NULL
        AND cardinality(base_doc_ords) <> requested_rows THEN
        RAISE EXCEPTION
            'ii42 semantic debt base_doc_ords length % does not match doc_keys length %',
            cardinality(base_doc_ords),
            requested_rows;
    END IF;
    IF operation IN ('encode', 'replace') AND input_texts IS NULL THEN
        RAISE EXCEPTION
            'ii42 semantic debt operation % requires input_texts',
            operation;
    END IF;

    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_debt_table option',
            index_name;
    END IF;
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    EXECUTE format(
        'WITH rows AS ('
        || '    SELECT '
        || '        u.ordinality, '
        || '        u.doc_key, '
        || '        CASE WHEN $6 IS NULL THEN NULL::tid '
        || '             ELSE $6[u.ordinality] END AS doc_ctid, '
        || '        CASE WHEN $7 IS NULL THEN NULL::text '
        || '             ELSE $7[u.ordinality] END AS input_text, '
        || '        CASE WHEN $8 IS NULL THEN NULL::int4 '
        || '             ELSE $8[u.ordinality] END AS base_doc_ord '
        || '    FROM unnest($5::text[]) WITH ORDINALITY '
        || '        AS u(doc_key, ordinality)'
        || '), normalized AS ('
        || '    SELECT '
        || '        doc_key, '
        || '        doc_ctid, '
        || '        COALESCE('
        || '            base_doc_ord, '
        || '            CASE WHEN doc_key LIKE ''base_doc_ord:%%'' '
        || '                THEN substring('
        || '                    doc_key FROM ''^base_doc_ord:([0-9]+)$'''
        || '                )::int4 '
        || '            END'
        || '        ) AS base_doc_ord, '
        || '        input_text '
        || '    FROM rows'
        || ') '
        || 'INSERT INTO %s ('
        || '    index_oid, index_name, generation_id, doc_key, heap_tid, '
        || '    base_doc_ord, operation, state, input_text, '
        || '    input_text_hash, input_bytes, metadata, updated_at'
        || ') '
        || 'SELECT '
        || '    $1, $2, $3, doc_key, doc_ctid, base_doc_ord, $4, '
        || '    ''pending'', input_text, '
        || '    CASE WHEN input_text IS NULL THEN NULL ELSE md5(input_text) END, '
        || '    COALESCE(octet_length(input_text), 0), '
        || '    COALESCE($9, ''{}''::jsonb), now() '
        || 'FROM normalized '
        || 'ON CONFLICT (index_oid, generation_id, doc_key) DO UPDATE SET '
        || '    index_name = EXCLUDED.index_name, '
        || '    heap_tid = EXCLUDED.heap_tid, '
        || '    base_doc_ord = EXCLUDED.base_doc_ord, '
        || '    operation = EXCLUDED.operation, '
        || '    state = ''pending'', '
        || '    input_text = EXCLUDED.input_text, '
        || '    input_text_hash = EXCLUDED.input_text_hash, '
        || '    input_bytes = EXCLUDED.input_bytes, '
        || '    last_error = NULL, '
        || '    metadata = EXCLUDED.metadata, '
        || '    updated_at = now(), '
        || '    resolved_at = NULL',
        debt_table
    )
    USING
        index_name::oid,
        index_name::text,
        generation_id,
        operation,
        doc_keys,
        doc_ctids,
        input_texts,
        base_doc_ords,
        metadata;
    GET DIAGNOSTICS row_count = ROW_COUNT;

    native_counter_sync := jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_debt_sync_native_counters',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'native_semantic_debt_log_synced', false,
        'native_index_am_counters_attached', true,
        'native_semantic_debt_counter_mirror_attached', true,
        'sql_ledger_authoritative', true,
        'sync_deferred', true,
        'reason', 'deferred_until_post_commit_maintenance'
    );

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'semantic_debt_record_index_batch',
        'index_name', index_name::text,
        'configured_debt_table', debt_table::text,
        'generation_id', generation_id,
        'debt_operation', operation,
        'state', 'pending',
        'requested_rows', requested_rows,
        'rows_affected', row_count,
        'foreground_dml_bridge', true,
        'native_counter_sync', native_counter_sync
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_record_index_batch(
    regclass,
    text[],
    text,
    tid[],
    text[],
    int4[],
    jsonb
) IS
$ii42_comment$
Record or replace a batch of semantic debt rows through the index's configured
debt-table reloption. A210 uses this from VACUUM exact-delete callbacks so one
bulk-delete pass can record all semantic delete debt while preserving the SQL
ledger as the current authority. Native debt-log sync is deferred to the normal
maintenance path so foreground index-AM callbacks never publish non-MVCC page
state from a transaction that can still roll back.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_compaction_plan(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    maintenance_plan jsonb;
    debt_status jsonb;
    overlay_status jsonb;
    pending_total int8 := 0;
    failed_rows int8 := 0;
    delta_rows int8 := 0;
    tombstone_rows int8 := 0;
    active_generation_id text;
    semantic_delta_status jsonb;
    native_semantic_clear_due boolean := false;
BEGIN
    options := ii42_index_model_options(index_name);
    active_generation_id := options->>'generation_id';
    maintenance_plan := ii42_model_semantic_maintenance_plan(index_name);
    debt_status := maintenance_plan->'semantic_debt';
    overlay_status := maintenance_plan->'semantic_overlay';
    semantic_delta_status := maintenance_plan->'semantic_delta_generation';
    pending_total := COALESCE(
        (debt_status->>'pending_total_tuples')::int8,
        0
    );
    failed_rows := COALESCE((debt_status->>'failed_tuples')::int8, 0);
    delta_rows := COALESCE((overlay_status->>'delta_rows')::int8, 0);
    tombstone_rows := COALESCE(
        (overlay_status->>'tombstone_rows')::int8,
        0
    );
    native_semantic_clear_due := COALESCE(
        (semantic_delta_status->>'native_semantic_delta_clear_due')::boolean,
        false
    );

    RETURN jsonb_build_object(
        'api_version', 'A200f',
        'operation', 'mutable_compaction_plan',
        'index_name', index_name::text,
        'active_generation_id', active_generation_id,
        'physical_storage_state', 'sql_overlay_native_bridge',
        'native_index_am_semantic_pages_attached', true,
        'configured_foreground_debt_bridge', true,
        'retired_generation_finalizer_available', true,
        'native_semantic_tail_clear_due', native_semantic_clear_due,
        'finalize_clears_orphan_native_semantic_tail', true,
        'requires_new_generation_publish',
            delta_rows > 0 OR tombstone_rows > 0,
        'can_compact_active_generation_in_sql',
            pending_total = 0
            AND failed_rows = 0
            AND (delta_rows > 0 OR tombstone_rows > 0),
        'active_generation_compaction_method',
            'offline rebuild/publish, then finalize retired overlay rows',
        'can_finalize_retired_generations',
            NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL
            OR NULLIF(options->>'semantic_debt_table', '') IS NOT NULL,
        'semantic_debt', COALESCE(debt_status, '{}'::jsonb),
        'semantic_overlay', COALESCE(overlay_status, '{}'::jsonb),
        'maintenance_plan', maintenance_plan
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_compaction_plan(regclass) IS
$ii42_comment$
Return the A200f/A200g compaction plan for mutable model-backed indexes. Active
generation compaction still requires publishing a rebuilt generation; this
function exposes whether the SQL overlay/debt state is ready for that step,
whether retired generation rows can be finalized, and whether finalize can clear
an orphan native semantic tail after the active generation has no semantic
delta overlay.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_compaction_finalize(
    index_name regclass,
    retired_generation_id text DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    debt_table regclass;
    active_generation_id text;
    overlay_deleted int8 := 0;
    debt_deleted int8 := 0;
    semantic_delta_status jsonb := '{}'::jsonb;
    semantic_delta_finalize jsonb := '{}'::jsonb;
    semantic_delta_finalize_error text;
    native_semantic_tail_cleared boolean := false;
    native_counter_sync jsonb := '{}'::jsonb;
BEGIN
    options := ii42_index_model_options(index_name);
    active_generation_id := options->>'generation_id';
    IF NULLIF(active_generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;
    IF retired_generation_id = active_generation_id THEN
        RAISE EXCEPTION
            'cannot finalize active ii42 generation % for index %',
            active_generation_id,
            index_name
            USING HINT =
                'Publish or select a new active generation before finalizing old overlay rows.';
    END IF;

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        overlay_table := (options->>'semantic_overlay_table')::regclass;
        EXECUTE format(
            'DELETE FROM %s '
            || 'WHERE index_oid = $1 '
            || 'AND (($2 IS NULL AND generation_id <> $3) '
            || 'OR ($2 IS NOT NULL AND generation_id = $2))',
            overlay_table
        )
        USING index_name::oid, retired_generation_id, active_generation_id;
        GET DIAGNOSTICS overlay_deleted = ROW_COUNT;
    END IF;

    IF NULLIF(options->>'semantic_debt_table', '') IS NOT NULL THEN
        debt_table := (options->>'semantic_debt_table')::regclass;
        EXECUTE format(
            'DELETE FROM %s '
            || 'WHERE index_oid = $1 '
            || 'AND (($2 IS NULL AND generation_id <> $3) '
            || 'OR ($2 IS NOT NULL AND generation_id = $2))',
            debt_table
        )
        USING index_name::oid, retired_generation_id, active_generation_id;
        GET DIAGNOSTICS debt_deleted = ROW_COUNT;
    END IF;

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL
        AND NULLIF(options->>'generation_table', '') IS NOT NULL THEN
        BEGIN
            semantic_delta_status :=
                ii42_model_mutable_semantic_delta_status(index_name);
            IF COALESCE(
                (
                    semantic_delta_status
                    ->>'safe_to_delete_materialized_delta'
                )::boolean,
                false
            ) THEN
                /*
                 * Use the single semantic-delta publish/delete path for native
                 * tail cleanup. That keeps generation-table deletion, native
                 * page clearing, and status semantics in one place.
                 */
                semantic_delta_finalize :=
                    ii42_model_mutable_semantic_delta_publish(index_name);
                native_semantic_tail_cleared :=
                    COALESCE(
                        semantic_delta_finalize->>'native_semantic_status',
                        ''
                    ) LIKE '%present=false%';
            END IF;
        EXCEPTION WHEN others THEN
            semantic_delta_finalize_error := SQLERRM;
            semantic_delta_finalize := jsonb_build_object(
                'api_version', 'A210',
                'operation', 'semantic_delta_finalize',
                'cleared', false,
                'error', semantic_delta_finalize_error
            );
        END;
    END IF;

    native_counter_sync :=
        ii42_model_semantic_debt_sync_configured_native_counters(index_name);

    RETURN jsonb_build_object(
        'api_version', 'A200f',
        'operation', 'mutable_compaction_finalize',
        'index_name', index_name::text,
        'active_generation_id', active_generation_id,
        'retired_generation_id', retired_generation_id,
        'overlay_table', overlay_table::text,
        'debt_table', debt_table::text,
        'overlay_rows_deleted', overlay_deleted,
        'debt_rows_deleted', debt_deleted,
        'native_semantic_tail_cleared', native_semantic_tail_cleared,
        'native_counter_sync', native_counter_sync,
        'semantic_delta_finalize', semantic_delta_finalize,
        'semantic_delta_finalize_error', semantic_delta_finalize_error,
        'metadata', COALESCE(metadata, '{}'::jsonb),
        'active_generation_preserved', true
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_compaction_finalize(
    regclass,
    text,
    jsonb
) IS
$ii42_comment$
Finalize A200f SQL overlay/debt rows for retired semantic generations after an
operator or worker has published a rebuilt active generation. The helper refuses
to clear rows for the current active generation. A200g also lets the finalizer
clear an orphan native semantic tail through the existing semantic-delta
publish/delete path when the active generation has no semantic overlay left.
A210 additionally resynchronizes the native semantic debt counter mirror after
retired debt rows are deleted.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_maintain_internal(
    index_name regclass,
    max_rows int4 DEFAULT NULL,
    native_only_semantic_delta boolean DEFAULT false
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
    debt_table regclass;
    generation_id text;
    debt record;
    encoded jsonb;
    atom_ids int4[];
    atom_weights real[];
    atom_sources int2[];
    processed_rows int4 := 0;
    encoded_rows int4 := 0;
    tombstone_rows int4 := 0;
    failed_rows int4 := 0;
    effective_max_rows int4;
    maintenance_plan jsonb;
    semantic_delta_publish jsonb := '{}'::jsonb;
    semantic_delta_converged boolean := false;
    semantic_delta_error text;
    failures jsonb := '[]'::jsonb;
    row_error text;
    native_counter_sync jsonb := '{}'::jsonb;
    native_debt_log_repair_sync jsonb := '{}'::jsonb;
    native_debt_log_repaired_before_consume boolean := false;
    semantic_debt_input_source text := 'sql_debt_ledger';
    native_maintenance_batch_state jsonb := '{}'::jsonb;
    native_maintenance_batch_state_refreshed boolean := false;
    direct_empty_tail_plan jsonb := '{}'::jsonb;
    direct_empty_tail_apply jsonb := '{}'::jsonb;
    direct_empty_tail_apply_error text;
    direct_merge_plan jsonb := '{}'::jsonb;
    direct_merge_apply jsonb := '{}'::jsonb;
    direct_merge_apply_error text;
    native_tail_fold_plan jsonb := '{}'::jsonb;
    native_tail_fold_apply jsonb := '{}'::jsonb;
    native_tail_fold_error text;
BEGIN
    IF ii42_index_maintenance_lock_held(index_name) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 semantic debt maintain internal requires caller-owned maintenance lock'
            USING HINT =
                'Use ii42_model_semantic_debt_maintain(index) or '
                || 'ii42_index_try_maintain(index) instead of calling the '
                || 'internal mutator directly.';
    END IF;

    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL
        OR NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'A200e',
            'operation', 'semantic_debt_maintain',
            'index_name', index_name::text,
            'maintained', false,
            'reason', 'semantic_overlay_or_debt_unconfigured',
            'processed_rows', 0,
            'encoded_rows', 0,
            'tombstone_rows', 0,
            'failed_rows', 0,
            'native_only_semantic_delta', native_only_semantic_delta,
            'worker_consumes_semantic_debt', true
        );
    END IF;

    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    overlay_table := (options->>'semantic_overlay_table')::regclass;
    debt_table := (options->>'semantic_debt_table')::regclass;
    maintenance_plan := ii42_model_semantic_maintenance_plan(index_name);
    effective_max_rows := COALESCE(
        max_rows,
        (maintenance_plan->>'worker_batch_rows')::int4,
        32
    );
    IF effective_max_rows < 1 THEN
        RAISE EXCEPTION 'ii42 semantic debt maintain max_rows must be positive';
    END IF;

    semantic_debt_input_source := CASE
        WHEN native_only_semantic_delta
            THEN 'native_semantic_debt_log_batch_state'
        ELSE 'sql_debt_ledger'
    END;

    IF COALESCE(
            (
                maintenance_plan
                #>>'{maintenance_priority,native_semantic_debt_log_repair}'
            )::boolean,
            false
    ) THEN
        native_debt_log_repair_sync :=
            ii42_model_semantic_debt_sync_native_counters(
                debt_table,
                index_name
            );
        native_debt_log_repaired_before_consume := true;
        maintenance_plan := ii42_model_semantic_maintenance_plan(index_name);
    END IF;

    IF native_only_semantic_delta THEN
        BEGIN
            direct_empty_tail_plan :=
                ii42_model_semantic_native_ingestion_payload_plan(
                    index_name,
                    effective_max_rows,
                    NULL
                );
            IF COALESCE(
                (
                    direct_empty_tail_plan
                    ->>'direct_empty_tail_apply_ready'
                )::boolean,
                false
            ) THEN
                direct_empty_tail_apply :=
                    ii42_model_semantic_native_ingestion_apply_empty_tail(
                        index_name,
                        effective_max_rows,
                        NULL
                    );
                IF COALESCE(
                    (direct_empty_tail_apply->>'applied')::boolean,
                    false
                ) THEN
                    RETURN jsonb_build_object(
                        'api_version', 'A210',
                        'operation', 'semantic_debt_maintain',
                        'index_name', index_name::text,
                        'overlay_table', overlay_table::text,
                        'debt_table', debt_table::text,
                        'generation_id', generation_id,
                        'maintained', true,
                        'reason', 'native_empty_tail_apply_converged',
                        'processed_rows',
                            COALESCE(
                                (direct_empty_tail_apply->>'resolved_rows')
                                    ::int4,
                                0
                            ),
                        'encoded_rows',
                            COALESCE(
                                (direct_empty_tail_apply->>'encoded_rows')
                                    ::int4,
                                0
                            ),
                        'tombstone_rows', 0,
                        'failed_rows', 0,
                        'failures', '[]'::jsonb,
                        'effective_max_rows', effective_max_rows,
                        'native_only_semantic_delta', true,
                        'semantic_debt_input_source',
                            semantic_debt_input_source,
                        'native_semantic_debt_log_repaired_before_consume',
                            native_debt_log_repaired_before_consume,
                        'native_semantic_debt_log_repair_sync',
                            native_debt_log_repair_sync,
                        'native_semantic_debt_log_records_consumed', true,
                        'native_semantic_debt_log_batch_state_consumed',
                            true,
                        'direct_empty_tail_apply_attempted', true,
                        'direct_empty_tail_apply_used', true,
                        'direct_empty_tail_plan', direct_empty_tail_plan,
                        'direct_empty_tail_apply', direct_empty_tail_apply,
                        'semantic_delta_publish', direct_empty_tail_apply,
                        'semantic_delta_materialization_source',
                            'native_semantic_empty_tail_apply',
                        'native_counter_sync',
                            COALESCE(
                                direct_empty_tail_apply->'native_counter_sync',
                                '{}'::jsonb
                            ),
                        'native_semantic_delta_present_after_publish',
                            COALESCE(
                                (
                                    direct_empty_tail_apply
                                    ->>'native_status_after'
                                ) LIKE '%present=true%',
                                false
                            ),
                        'native_semantic_delta_cleared_after_publish', false,
                        'maintenance_plan', maintenance_plan
                    );
                END IF;
            END IF;
        EXCEPTION WHEN others THEN
            direct_empty_tail_apply_error := SQLERRM;
            direct_empty_tail_apply := jsonb_build_object(
                'api_version', 'A210',
                'operation', 'semantic_native_ingestion_apply_empty_tail',
                'applied', false,
                'apply_blocker', 'error',
                'error', direct_empty_tail_apply_error,
                'fallback_to_sql_overlay_path', true
            );
        END;

        BEGIN
            direct_merge_plan :=
                ii42_model_semantic_native_ingestion_merge_payload_plan(
                    index_name,
                    effective_max_rows,
                    NULL
                );
            IF COALESCE(
                (direct_merge_plan->>'merge_ready')::boolean,
                false
            ) THEN
                direct_merge_apply :=
                    ii42_model_semantic_native_ingestion_apply_merge(
                        index_name,
                        effective_max_rows,
                        NULL
                    );
                IF COALESCE(
                    (direct_merge_apply->>'applied')::boolean,
                    false
                ) THEN
                    RETURN jsonb_build_object(
                        'api_version', 'A210',
                        'operation', 'semantic_debt_maintain',
                        'index_name', index_name::text,
                        'overlay_table', overlay_table::text,
                        'debt_table', debt_table::text,
                        'generation_id', generation_id,
                        'maintained', true,
                        'reason', 'native_encode_merge_apply_converged',
                        'processed_rows',
                            COALESCE(
                                (direct_merge_apply->>'resolved_rows')::int4,
                                0
                            ),
                        'encoded_rows',
                            COALESCE(
                                (direct_merge_apply->>'encoded_rows')::int4,
                                0
                            ),
                        'tombstone_rows',
                            COALESCE(
                                (direct_merge_apply->>'delete_rows')::int4,
                                0
                            )
                            + COALESCE(
                                (direct_merge_apply->>'replace_rows')::int4,
                                0
                            ),
                        'failed_rows', 0,
                        'failures', '[]'::jsonb,
                        'effective_max_rows', effective_max_rows,
                        'native_only_semantic_delta', true,
                        'semantic_debt_input_source',
                            semantic_debt_input_source,
                        'native_semantic_debt_log_repaired_before_consume',
                            native_debt_log_repaired_before_consume,
                        'native_semantic_debt_log_repair_sync',
                            native_debt_log_repair_sync,
                        'native_semantic_debt_log_records_consumed', true,
                        'native_semantic_debt_log_batch_state_consumed',
                            true,
                        'direct_empty_tail_apply_attempted',
                            direct_empty_tail_plan <> '{}'::jsonb,
                        'direct_empty_tail_apply_used', false,
                        'direct_empty_tail_plan', direct_empty_tail_plan,
                        'direct_empty_tail_apply', direct_empty_tail_apply,
                        'direct_merge_apply_attempted', true,
                        'direct_merge_apply_used', true,
                        'direct_merge_plan', direct_merge_plan,
                        'direct_merge_apply', direct_merge_apply,
                        'native_execution_profile',
                            COALESCE(
                                direct_merge_apply->'native_execution_profile',
                                '{}'::jsonb
                            ),
                        'semantic_delta_publish', direct_merge_apply,
                        'semantic_delta_materialization_source',
                            'native_semantic_append_merge_apply',
                        'native_counter_sync',
                            COALESCE(
                                direct_merge_apply->'native_counter_sync',
                                '{}'::jsonb
                            ),
                        'native_semantic_delta_present_after_publish',
                            COALESCE(
                                (direct_merge_apply->>'native_status_after')
                                    LIKE '%present=true%',
                                false
                            ),
                        'native_semantic_delta_cleared_after_publish', false,
                        'maintenance_plan', maintenance_plan
                    );
                END IF;
            END IF;
        EXCEPTION WHEN others THEN
            direct_merge_apply_error := SQLERRM;
            direct_merge_apply := jsonb_build_object(
                'api_version', 'A210',
                'operation', 'semantic_native_ingestion_apply_merge',
                'applied', false,
                'apply_blocker', 'error',
                'error', direct_merge_apply_error,
                'fallback_to_sql_overlay_path', true
            );
        END;

        IF COALESCE(
            (
                maintenance_plan
                #>>'{maintenance_priority,native_semantic_tail_fold}'
            )::boolean,
            false
        ) THEN
            BEGIN
                native_tail_fold_plan :=
                    ii42_model_semantic_native_tail_fold_plan(
                        index_name,
                        NULL
                    );
                IF COALESCE(
                    (native_tail_fold_plan->>'fold_ready')::boolean,
                    false
                ) THEN
                    native_tail_fold_apply :=
                        ii42_model_semantic_native_tail_fold_apply_locked(
                            index_name,
                            NULL
                        );
                    IF COALESCE(
                        (native_tail_fold_apply->>'applied')::boolean,
                        false
                    ) THEN
                        RETURN jsonb_build_object(
                            'api_version', 'A210',
                            'operation', 'semantic_debt_maintain',
                            'index_name', index_name::text,
                            'overlay_table', overlay_table::text,
                            'debt_table', debt_table::text,
                            'generation_id', generation_id,
                            'maintained', true,
                            'reason',
                                'native_semantic_tail_fold_converged',
                            'processed_rows', 0,
                            'encoded_rows', 0,
                            'tombstone_rows', 0,
                            'failed_rows', 0,
                            'failures', '[]'::jsonb,
                            'effective_max_rows', effective_max_rows,
                            'native_only_semantic_delta', true,
                            'semantic_debt_input_source',
                                semantic_debt_input_source,
                            'native_semantic_debt_log_repaired_before_consume',
                                native_debt_log_repaired_before_consume,
                            'native_semantic_debt_log_repair_sync',
                                native_debt_log_repair_sync,
                            'native_semantic_debt_log_records_consumed',
                                false,
                            'native_semantic_debt_log_batch_state_consumed',
                                false,
                            'direct_empty_tail_apply_attempted',
                                direct_empty_tail_plan <> '{}'::jsonb,
                            'direct_empty_tail_apply_used', false,
                            'direct_empty_tail_plan',
                                direct_empty_tail_plan,
                            'direct_empty_tail_apply',
                                direct_empty_tail_apply,
                            'direct_merge_apply_attempted',
                                direct_merge_plan <> '{}'::jsonb,
                            'direct_merge_apply_used', false,
                            'direct_merge_plan', direct_merge_plan,
                            'direct_merge_apply', direct_merge_apply,
                            'native_tail_fold_attempted', true,
                            'native_tail_fold_used', true,
                            'native_tail_fold_plan', native_tail_fold_plan,
                            'native_tail_fold_apply', native_tail_fold_apply,
                            'native_execution_profile',
                                COALESCE(
                                    native_tail_fold_apply
                                    ->'native_execution_profile',
                                    '{}'::jsonb
                                ),
                            'semantic_delta_publish',
                                native_tail_fold_apply,
                            'semantic_delta_materialization_source',
                                'native_semantic_tail_fold',
                            'native_counter_sync',
                                COALESCE(
                                    native_tail_fold_apply
                                    ->'native_counter_sync',
                                    '{}'::jsonb
                                ),
                            'native_semantic_delta_present_after_publish',
                                COALESCE(
                                    (
                                        native_tail_fold_apply
                                        ->>'native_status_after'
                                    ) LIKE '%present=true%',
                                    false
                                ),
                            'native_semantic_delta_cleared_after_publish',
                                COALESCE(
                                    (
                                        native_tail_fold_apply
                                        ->>'native_status_after'
                                    ) LIKE '%present=false%',
                                    false
                                ),
                            'maintenance_plan', maintenance_plan
                        );
                    END IF;
                END IF;
            EXCEPTION WHEN others THEN
                native_tail_fold_error := SQLERRM;
                native_tail_fold_apply := jsonb_build_object(
                    'api_version', 'A210',
                    'operation', 'semantic_native_tail_fold',
                    'applied', false,
                    'fold_blocker', 'error',
                    'error', native_tail_fold_error,
                    'previous_generation_preserved', true
                );
            END;
        END IF;
    END IF;

    IF native_only_semantic_delta THEN
        native_maintenance_batch_state :=
            ii42_index_native_semantic_debt_log_batch_state(
                index_name,
                effective_max_rows
            );
        native_maintenance_batch_state_refreshed := true;
    END IF;

    FOR debt IN
        EXECUTE CASE
            WHEN native_only_semantic_delta THEN format(
                'WITH native_records AS ('
                || 'SELECT row_ordinal, doc_key, '
                || 'operation AS debt_operation, '
                || 'heap_tid, base_doc_ord, input_text_hash, input_text, '
                || 'metadata '
                || 'FROM jsonb_to_recordset('
                || 'COALESCE($5->''records'', ''[]''::jsonb)'
                || ') AS nr('
                || 'row_ordinal int4, '
                || 'doc_key text, '
                || 'operation text, '
                || 'heap_tid text, '
                || 'base_doc_ord int4, '
                || 'input_text_hash text, '
                || 'input_text text, '
                || 'input_bytes int8, '
                || 'attempt_count int4, '
                || 'metadata jsonb, '
                || 'created_at timestamptz, '
                || 'updated_at timestamptz'
                || ') '
                || 'ORDER BY row_ordinal LIMIT $4'
                || ') '
                || 'SELECT d.debt_id, nr.doc_key, '
                || 'NULLIF(COALESCE(d.heap_tid::text, nr.heap_tid), '''')'
                || '::tid AS heap_tid, '
                || 'COALESCE(nr.base_doc_ord, d.base_doc_ord) '
                || 'AS base_doc_ord, '
                || 'nr.debt_operation AS operation, '
                || 'COALESCE(nr.input_text_hash, d.input_text_hash) '
                || 'AS input_text_hash, '
                || 'COALESCE(nr.input_text, d.input_text) AS input_text, '
                || 'COALESCE(nr.metadata, d.metadata) AS metadata '
                || 'FROM native_records nr '
                || 'JOIN %s d ON d.doc_key = nr.doc_key '
                || 'WHERE d.index_oid = $2 '
                || 'AND d.generation_id = $3 '
                || 'AND d.state = ''pending'' '
                || 'AND d.operation = nr.debt_operation '
                || 'AND (d.operation = ''delete'' '
                || 'OR COALESCE(d.input_text_hash, '''') '
                || '= COALESCE(nr.input_text_hash, '''')) '
                || 'ORDER BY nr.row_ordinal '
                || 'FOR UPDATE OF d SKIP LOCKED',
                debt_table
            )
            ELSE format(
                'SELECT debt_id, doc_key, heap_tid, base_doc_ord, operation, '
                || 'input_text_hash, input_text, metadata '
                || 'FROM %s '
                || 'WHERE index_oid = $2 '
                || 'AND generation_id = $3 '
                || 'AND state = ''pending'' '
                || 'ORDER BY updated_at, debt_id '
                || 'LIMIT $4 '
                || 'FOR UPDATE SKIP LOCKED',
                debt_table
            )
        END
        USING index_name,
              index_name::oid,
              generation_id,
              effective_max_rows,
              native_maintenance_batch_state
    LOOP
        processed_rows := processed_rows + 1;

        BEGIN
            IF debt.operation = 'delete' THEN
                PERFORM ii42_model_mutable_tombstone(
                    overlay_table,
                    index_name,
                    debt.doc_key,
                    debt.base_doc_ord,
                    debt.heap_tid,
                        COALESCE(debt.metadata, '{}'::jsonb)
                            || jsonb_build_object(
                                'maintained_by', 'ii42_model_semantic_debt_maintain',
                                'debt_id', debt.debt_id,
                                'semantic_debt_input_source',
                                    semantic_debt_input_source
                            )
                );
                PERFORM ii42_model_semantic_debt_resolve(
                    debt_table,
                    index_name,
                    debt.doc_key,
                    'cleared',
                    NULL,
                    jsonb_build_object(
                        'maintained_by', 'ii42_model_semantic_debt_maintain',
                        'debt_id', debt.debt_id,
                        'expected_debt_id', debt.debt_id,
                        'expected_operation', debt.operation,
                        'expected_base_doc_ord', debt.base_doc_ord,
                        'semantic_debt_input_source',
                            semantic_debt_input_source
                    )
                );
                tombstone_rows := tombstone_rows + 1;
            ELSE
                encoded := ii42_model_encode_text(index_name, debt.input_text);

                SELECT array_agg(value::int4 ORDER BY ordinality)
                INTO atom_ids
                FROM jsonb_array_elements_text(encoded->'atoms')
                    WITH ORDINALITY AS atom(value, ordinality);

                SELECT array_agg(value::real ORDER BY ordinality)
                INTO atom_weights
                FROM jsonb_array_elements_text(encoded->'weights')
                    WITH ORDINALITY AS weight(value, ordinality);

                IF atom_ids IS NULL
                    OR atom_weights IS NULL
                    OR cardinality(atom_ids) = 0
                    OR cardinality(atom_ids) <> cardinality(atom_weights) THEN
                    RAISE EXCEPTION
                        'ii42 semantic encoder returned invalid atoms for %',
                        debt.doc_key;
                END IF;

                atom_sources := array_fill(
                    1::int2,
                    ARRAY[cardinality(atom_ids)]
                );

                IF debt.operation = 'replace'
                    AND debt.base_doc_ord IS NOT NULL
                    AND debt.doc_key IS DISTINCT FROM format(
                        'base_doc_ord:%s',
                        debt.base_doc_ord
                    ) THEN
                    PERFORM ii42_model_mutable_tombstone(
                        overlay_table,
                        index_name,
                        NULL,
                        debt.base_doc_ord,
                        debt.heap_tid,
                        COALESCE(debt.metadata, '{}'::jsonb)
                            || jsonb_build_object(
                                'maintained_by',
                                'ii42_model_semantic_debt_maintain',
                                'debt_id',
                                debt.debt_id,
                                'semantic_debt_input_source',
                                    semantic_debt_input_source,
                                'reason',
                                'replace_base_doc'
                            )
                    );
                END IF;

                PERFORM ii42_model_mutable_delta_upsert(
                    overlay_table,
                    index_name,
                    debt.doc_key,
                    atom_ids,
                    atom_weights,
                    debt.heap_tid,
                    atom_sources,
                    COALESCE(debt.metadata, '{}'::jsonb)
                        || jsonb_build_object(
                            'maintained_by', 'ii42_model_semantic_debt_maintain',
                            'debt_id', debt.debt_id,
                            'semantic_debt_input_source',
                                semantic_debt_input_source,
                            'runtime', encoded->>'runtime'
                        )
                );
                PERFORM ii42_model_semantic_debt_resolve(
                    debt_table,
                    index_name,
                    debt.doc_key,
                    'encoded',
                    NULL,
                    jsonb_build_object(
                        'maintained_by', 'ii42_model_semantic_debt_maintain',
                        'debt_id', debt.debt_id,
                        'expected_debt_id', debt.debt_id,
                        'expected_operation', debt.operation,
                        'expected_input_text_hash',
                            debt.input_text_hash,
                        'expected_base_doc_ord', debt.base_doc_ord,
                        'semantic_debt_input_source',
                            semantic_debt_input_source
                    )
                );
                encoded_rows := encoded_rows + 1;
            END IF;
        EXCEPTION WHEN others THEN
            row_error := SQLERRM;
            failed_rows := failed_rows + 1;
            failures := failures || jsonb_build_array(
                jsonb_build_object(
                    'debt_id', debt.debt_id,
                    'semantic_debt_input_source',
                        semantic_debt_input_source,
                    'doc_key', debt.doc_key,
                    'error', row_error
                )
            );
            PERFORM ii42_model_semantic_debt_resolve(
                debt_table,
                index_name,
                debt.doc_key,
                'failed',
                row_error,
                jsonb_build_object(
                    'maintained_by', 'ii42_model_semantic_debt_maintain',
                    'debt_id', debt.debt_id,
                    'expected_debt_id', debt.debt_id,
                    'expected_operation', debt.operation,
                    'expected_input_text_hash',
                        debt.input_text_hash,
                    'expected_base_doc_ord', debt.base_doc_ord,
                    'semantic_debt_input_source',
                        semantic_debt_input_source
                )
            );
        END;
    END LOOP;

    BEGIN
        IF encoded_rows + tombstone_rows > 0
            OR COALESCE(
                (
                    maintenance_plan
                    #>>'{semantic_delta_generation,needs_publish}'
                )::boolean,
                false
            )
            OR COALESCE(
                (
                    maintenance_plan
                    #>>'{semantic_delta_generation,safe_to_delete_materialized_delta}'
                )::boolean,
                false
            ) THEN
            IF native_only_semantic_delta THEN
                semantic_delta_publish :=
                    ii42_model_mutable_semantic_delta_publish_native(
                        index_name
                    );
            ELSE
                semantic_delta_publish :=
                    ii42_model_mutable_semantic_delta_publish(index_name);
            END IF;
        ELSIF NOT native_only_semantic_delta
            AND COALESCE(
            (
                maintenance_plan
                #>>'{semantic_delta_generation,shared_resident_publish_due}'
            )::boolean,
            false
        ) THEN
            semantic_delta_publish :=
                ii42_model_mutable_semantic_delta_publish_shared(index_name);
        END IF;
    EXCEPTION WHEN others THEN
        semantic_delta_error := SQLERRM;
        semantic_delta_publish := jsonb_build_object(
            'api_version', 'A210',
            'operation',
                CASE
                    WHEN native_only_semantic_delta
                        THEN 'semantic_delta_publish_native'
                    ELSE 'semantic_delta_publish'
                END,
            'published', false,
            'reason', 'semantic_delta_publish_failed',
            'error', semantic_delta_error,
            'previous_generation_preserved', true
        );
    END;
    semantic_delta_converged :=
        COALESCE((semantic_delta_publish->>'published')::boolean, false)
        OR COALESCE(
            (semantic_delta_publish->>'deleted_old_generation')::boolean,
            false
        );
    native_counter_sync := ii42_model_semantic_debt_sync_native_counters(
        debt_table,
        index_name
    );

    RETURN jsonb_build_object(
        'api_version', 'A200e',
        'operation', 'semantic_debt_maintain',
        'index_name', index_name::text,
        'overlay_table', overlay_table::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'maintained',
            (
                processed_rows > 0
                AND (encoded_rows + tombstone_rows) > 0
            )
            OR native_debt_log_repaired_before_consume
            OR semantic_delta_converged,
        'reason',
            CASE
                WHEN semantic_delta_converged
                    AND processed_rows = 0
                    AND semantic_delta_publish->>'operation'
                        = 'semantic_delta_publish_shared'
                    THEN 'semantic_delta_shared_resident_converged'
                WHEN semantic_delta_converged
                    AND processed_rows = 0
                    THEN 'semantic_delta_generation_converged'
                WHEN failed_rows > 0 AND encoded_rows + tombstone_rows = 0
                    THEN 'all_failed'
                WHEN failed_rows > 0 THEN 'partial_failure'
                WHEN semantic_delta_error IS NOT NULL
                    THEN 'semantic_delta_publish_failed'
                WHEN semantic_delta_converged
                    THEN 'semantic_debt_processed_and_delta_published'
                WHEN native_debt_log_repaired_before_consume
                    AND processed_rows = 0
                    THEN 'native_semantic_debt_log_repaired'
                WHEN processed_rows = 0 THEN 'no_pending'
                ELSE 'semantic_debt_processed'
            END,
        'processed_rows', processed_rows,
        'encoded_rows', encoded_rows,
        'tombstone_rows', tombstone_rows,
        'failed_rows', failed_rows,
        'failures', failures,
        'effective_max_rows', effective_max_rows,
        'native_only_semantic_delta', native_only_semantic_delta,
        'semantic_debt_input_source', semantic_debt_input_source,
        'native_semantic_debt_log_repaired_before_consume',
            native_debt_log_repaired_before_consume,
        'native_semantic_debt_log_repair_sync',
            native_debt_log_repair_sync,
        'native_semantic_debt_log_records_consumed',
            native_only_semantic_delta AND processed_rows > 0,
        'native_semantic_debt_log_batch_state_consumed',
            native_only_semantic_delta AND processed_rows > 0,
        'native_maintenance_batch_state_refreshed_before_apply',
            native_maintenance_batch_state_refreshed,
        'native_maintenance_batch_state', native_maintenance_batch_state,
        'direct_empty_tail_apply_attempted',
            native_only_semantic_delta
            AND direct_empty_tail_plan <> '{}'::jsonb,
        'direct_empty_tail_apply_used', false,
        'direct_empty_tail_apply_error', direct_empty_tail_apply_error,
        'direct_empty_tail_plan', direct_empty_tail_plan,
        'direct_empty_tail_apply', direct_empty_tail_apply,
        'direct_merge_apply_attempted',
            native_only_semantic_delta
            AND direct_merge_plan <> '{}'::jsonb,
        'direct_merge_apply_used', false,
        'direct_merge_apply_error', direct_merge_apply_error,
        'direct_merge_plan', direct_merge_plan,
        'direct_merge_apply', direct_merge_apply,
        'native_tail_fold_attempted',
            native_only_semantic_delta
            AND native_tail_fold_plan <> '{}'::jsonb,
        'native_tail_fold_used', false,
        'native_tail_fold_error', native_tail_fold_error,
        'native_tail_fold_plan', native_tail_fold_plan,
        'native_tail_fold_apply', native_tail_fold_apply,
        'maintenance_plan', maintenance_plan,
        'semantic_delta_publish', semantic_delta_publish,
        'semantic_delta_native_status',
            NULLIF(semantic_delta_publish->>'native_semantic_status', ''),
        'semantic_delta_native_publish_attempted',
            semantic_delta_publish ? 'native_semantic_status',
        'native_counter_sync', native_counter_sync,
        'native_semantic_delta_present_after_publish',
            COALESCE(
                (semantic_delta_publish->>'native_semantic_status')
                    LIKE '%present=true%',
                false
            ),
        'native_semantic_delta_cleared_after_publish',
            COALESCE(
                (semantic_delta_publish->>'native_semantic_status')
                    LIKE '%present=false%',
                false
            ),
        'semantic_delta_materialization_source',
            CASE
                WHEN semantic_delta_publish->>'operation'
                        = 'semantic_delta_publish_native'
                    AND COALESCE(
                        (semantic_delta_publish->>'published')::boolean,
                        false
                    )
                    THEN 'native_semantic_pages_only'
                WHEN COALESCE(
                    (semantic_delta_publish->>'shared_resident_published')
                        ::boolean,
                    false
                ) THEN 'shared_resident_and_native_pages'
                WHEN COALESCE(
                    (semantic_delta_publish->>'published')::boolean,
                    false
                ) AND semantic_delta_publish ? 'native_semantic_status'
                    THEN 'generation_table_and_native_pages'
                WHEN COALESCE(
                    (
                        semantic_delta_publish
                        ->>'deleted_old_generation'
                    )::boolean,
                    false
                ) THEN 'semantic_delta_cleared'
                WHEN semantic_delta_publish->>'operation'
                        = 'semantic_delta_publish_shared'
                    THEN 'shared_resident_only'
                ELSE 'none'
            END,
        'semantic_delta_error', semantic_delta_error,
        'worker_consumes_semantic_debt', true
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_maintain_internal(
    regclass,
    int4,
    boolean
) IS
$ii42_comment$
Internal A210 semantic-debt maintenance implementation shared by the default
generation-table bridge and the native-only semantic page materialization path.
The native-only mode consumes the validated native semantic debt-log record
stream for row selection, then locks/resolves the SQL ledger row while SQL
remains authoritative. Callers must already hold the per-index maintenance
lock; public maintenance entrypoints acquire it before delegating here. If the
native log is stale but structurally repairable,
maintenance first resynchronizes it from the authoritative SQL ledger before
consuming records. This is reported as maintained even when no semantic rows are
pending, so the default generation-table bridge and the native-only path both
converge native debt-log repair debt through the same C worker lifecycle while
the direct native semantic ingestion path is introduced in smaller slices.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_maintain(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    locked boolean := false;
    result jsonb;
    writer_result jsonb := '{}'::jsonb;
    native_route_enabled boolean := false;
BEGIN
    options := ii42_index_model_options(index_name);
    native_route_enabled := COALESCE(
        (options->>'native_semantic_delta_maintenance')::boolean,
        false
    );

    locked := ii42_index_try_maintenance_lock(index_name);
    IF locked IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_debt_maintain',
            'index_name', index_name::text,
            'maintained', false,
            'reason', 'maintenance_lock_busy',
            'maintenance_lock_acquired', false,
            'worker_consumes_semantic_debt', true
        );
    END IF;

    BEGIN
        IF native_route_enabled THEN
            writer_result := ii42_model_semantic_native_posting_writer_apply_locked(
                index_name,
                max_rows
            );
            result := COALESCE(
                writer_result->'maintain_result',
                '{}'::jsonb
            );
            result := result || jsonb_build_object(
                'native_posting_writer_route_used', true,
                'native_posting_writer_contract',
                    writer_result->>'writer_contract_version',
                'native_posting_writer_entrypoint',
                    writer_result->>'writer_entrypoint',
                'native_posting_writer_current_orchestration',
                    writer_result->>'current_orchestration',
                'native_posting_writer_target_orchestration',
                    writer_result->>'target_orchestration',
                'native_posting_writer_encoded_data_plane_attempted',
                    COALESCE(
                        (
                            writer_result
                            ->>'lock_owned_encoded_data_plane_attempted'
                        )::boolean,
                        false
                    ),
                'native_posting_writer_encoded_data_plane_used',
                    COALESCE(
                        (
                            writer_result
                            ->>'lock_owned_encoded_data_plane_used'
                        )::boolean,
                        false
                    ),
                'native_posting_writer_apply_locked',
                    writer_result
            );
        ELSE
            result := ii42_model_semantic_debt_maintain_internal(
                index_name,
                max_rows,
                false
            );
        END IF;
    EXCEPTION WHEN others THEN
        PERFORM ii42_index_maintenance_unlock(index_name);
        RAISE;
    END;

    PERFORM ii42_index_maintenance_unlock(index_name);
    RETURN result || jsonb_build_object(
        'maintenance_lock_acquired', true,
        'maintenance_lock_source', 'ii42_index_try_maintenance_lock'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_maintain(regclass, int4) IS
$ii42_comment$
Process pending A200c semantic debt for one model-backed ii42 index. This is the
A200e worker-facing semantic maintenance step: it derives batch sizing from the
configured semantic maintenance plan, first takes the same per-index
maintenance lock used by C workers, locks pending rows with SKIP LOCKED, encodes
text through the configured model runtime, and resolves debt without
introducing a separate SAE scheduler. It follows the index
`native_semantic_delta_maintenance` reloption: the default route writes the
generation-table bridge and native semantic page mirror, while native mode
materializes only native semantic pages and skips the reusable generation-table
row.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_maintain_native(
    index_name regclass,
    max_rows int4 DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    locked boolean := false;
    result jsonb;
    writer_result jsonb := '{}'::jsonb;
BEGIN
    locked := ii42_index_try_maintenance_lock(index_name);
    IF locked IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_debt_maintain_native',
            'index_name', index_name::text,
            'maintained', false,
            'reason', 'maintenance_lock_busy',
            'maintenance_lock_acquired', false,
            'worker_consumes_semantic_debt', true
        );
    END IF;

    BEGIN
        writer_result := ii42_model_semantic_native_posting_writer_apply_locked(
            index_name,
            max_rows
        );
        result := COALESCE(
            writer_result->'maintain_result',
            '{}'::jsonb
        );
        result := result || jsonb_build_object(
            'native_posting_writer_route_used', true,
            'native_posting_writer_contract',
                writer_result->>'writer_contract_version',
            'native_posting_writer_entrypoint',
                writer_result->>'writer_entrypoint',
            'native_posting_writer_current_orchestration',
                writer_result->>'current_orchestration',
            'native_posting_writer_target_orchestration',
                writer_result->>'target_orchestration',
            'native_posting_writer_encoded_data_plane_attempted',
                COALESCE(
                    (
                        writer_result
                        ->>'lock_owned_encoded_data_plane_attempted'
                    )::boolean,
                    false
                ),
            'native_posting_writer_encoded_data_plane_used',
                COALESCE(
                    (
                        writer_result
                        ->>'lock_owned_encoded_data_plane_used'
                    )::boolean,
                    false
                ),
            'native_posting_writer_apply_locked',
                writer_result
        );
    EXCEPTION WHEN others THEN
        PERFORM ii42_index_maintenance_unlock(index_name);
        RAISE;
    END;

    PERFORM ii42_index_maintenance_unlock(index_name);
    RETURN result || jsonb_build_object(
        'maintenance_lock_acquired', true,
        'maintenance_lock_source', 'ii42_index_try_maintenance_lock'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_maintain_native(
    regclass,
    int4
) IS
$ii42_comment$
Process pending semantic debt and materialize the resulting semantic delta only
into native semantic pages. This is an explicit A210 bridge for testing and
operators when native-only materialization must be forced independent of the
index reloption. It takes the same per-index maintenance lock as the default
semantic maintenance wrapper and C worker path.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_maintenance_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    details record;
    details_json jsonb;
    options jsonb;
    deployment_status jsonb;
    index_status jsonb;
    runtime_status jsonb;
    scoring_status jsonb;
    semantic_maintenance_plan jsonb;
    semantic_debt_status jsonb;
    overlay_status jsonb;
    semantic_delta_status jsonb;
    native_ingestion_plan jsonb;
    native_authority_handoff_plan jsonb;
    native_posting_writer_plan jsonb;
    native_tail_fold_manifest_status jsonb;
    query_encoder_status jsonb;
    generation_cache_status jsonb;
    detail_error text;
    options_error text;
    deployment_error text;
    query_encoder_error text;
    semantic_debt_error text;
    overlay_error text;
    semantic_delta_error text;
    native_authority_handoff_error text;
    native_posting_writer_error text;
    native_tail_fold_manifest_error text;
    generation_cache_error text;
    is_model_configured boolean := false;
    is_generation_configured boolean := false;
    semantic_bridge_configured boolean := false;
    consistency_policy text;
    generation_exists boolean := false;
    generation_ready boolean := false;
    text_query_ready boolean := false;
    pending_lexical_total int8 := 0;
    lexical_delta_records int8 := 0;
    lexical_delta_bytes int8 := 0;
    lexical_doc_count int8 := 0;
    lexical_rebuild_threshold int4 := 0;
    lexical_delta_bytes_threshold int4 := 0;
    lexical_churn_ratio_threshold float8 := 0.0;
    covered_delta_fold_due boolean := false;
    lexical_rebuild_due boolean := false;
    fold_payload_state jsonb;
    native_semantic_repair_or_clear_due boolean := false;
    native_debt_log_repair_due boolean := false;
    native_semantic_delta_valid_for_fold boolean := true;
    native_semantic_debt_log_valid_for_fold boolean := true;
    native_semantic_tombstone_valid_for_fold boolean := true;
    native_side_pages_valid_for_fold boolean := true;
    native_side_page_validation_blocker text := 'none';
    lightweight_fold_execution_ready boolean := false;
    lightweight_fold_blocker text := 'not_fold_due';
    folded_native_base_manifest_valid boolean := false;
    folded_native_base_manifest_present boolean := false;
    rebuild_required boolean := false;
    native_direct_route_enabled boolean := false;
    native_direct_record_stream_ready boolean := false;
    native_direct_empty_tail_attached boolean := false;
    native_direct_empty_tail_ready boolean := false;
    native_direct_append_merge_attached boolean := false;
    native_direct_tail_present boolean := false;
    native_direct_tail_valid boolean := false;
    native_direct_apply_candidate boolean := false;
    native_direct_apply_mode text := 'none';
    native_direct_apply_blocker text := 'semantic_bridge_unconfigured';
    native_direct_plan_due boolean := false;
    native_direct_plan_mode text := 'none';
    native_direct_plan_blocker text := 'semantic_bridge_unconfigured';
    native_debt_fallback_candidate boolean := false;
    current_semantic_materialization_strategy text := 'none';
    target_semantic_materialization_strategy text := 'none';
    next_semantic_materialization_step text := 'none';
    realtime_readiness_status jsonb;
    realtime_readiness_error text;
    semantic_pending_rows int8 := 0;
    realtime_semantic_query_ready boolean := true;
    realtime_semantic_query_blocker text := 'none';
BEGIN
    BEGIN
        SELECT *
        INTO details
        FROM ii42_index_details(index_name);

        details_json := to_jsonb(details);
        consistency_policy := details.consistency;
    EXCEPTION WHEN others THEN
        detail_error := SQLERRM;
    END;

    BEGIN
        options := ii42_index_model_options(index_name);
        is_model_configured := COALESCE(
            (options->>'is_model_configured')::boolean,
            false
        );
        is_generation_configured := COALESCE(
            (options->>'is_generation_configured')::boolean,
            false
        );
        semantic_bridge_configured :=
            NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL
            OR NULLIF(options->>'semantic_debt_table', '') IS NOT NULL;
    EXCEPTION WHEN others THEN
        options_error := SQLERRM;
    END;

    IF is_model_configured OR is_generation_configured THEN
        BEGIN
            deployment_status := ii42_model_deployment_status(index_name);
            index_status := deployment_status->'index_status';
            runtime_status := deployment_status->'runtime_status';
            scoring_status := deployment_status->'scoring_status';
            generation_exists := COALESCE(
                (index_status->>'generation_exists')::boolean,
                false
            );
            generation_ready := COALESCE(
                (deployment_status->>'generation_ready')::boolean,
                false
            );
            text_query_ready := COALESCE(
                (deployment_status->>'text_query_ready')::boolean,
                false
            );
        EXCEPTION WHEN others THEN
            deployment_error := SQLERRM;
        END;

        BEGIN
            query_encoder_status := ii42_model_query_encoder_status(index_name);
        EXCEPTION WHEN others THEN
            query_encoder_error := SQLERRM;
        END;
    ELSE
        index_status := jsonb_build_object(
            'api_version', 'A150',
            'index_name', index_name::text,
            'generation_exists', false,
            'generation_table', NULL,
            'generation_id', NULL,
            'reason', 'model_generation_unconfigured'
        );
        runtime_status := jsonb_build_object(
            'api_version', 'A170',
            'runtime_ready', false,
            'reason', 'model_runtime_unconfigured'
        );
        scoring_status := jsonb_build_object(
            'api_version', 'A180b',
            'scoring_ready', false,
            'reason', 'scoring_profile_unconfigured'
        );
        deployment_status := jsonb_build_object(
            'api_version', 'A170',
            'operation', 'model_deployment_status',
            'index_name', index_name::text,
            'generation_ready', false,
            'text_query_ready', false,
            'reason', 'model_generation_unconfigured',
            'index_status', index_status,
            'runtime_status', runtime_status,
            'scoring_status', scoring_status
        );
        query_encoder_status := jsonb_build_object(
            'api_version', 'A210',
            'operation', 'model_query_encoder_status',
            'index_name', index_name::text,
            'sql_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'model_generation_unconfigured',
            'sql_query_time_encoder_failure_accounting_attached', false,
            'index_am_query_time_encoder_invocation_attached', false,
            'index_am_query_time_encoder_invocation_blocker',
                'index_am_query_time_encoder_invocation_not_attached',
            'index_am_query_time_encoder_failure_accounting_attached',
                false,
            'index_am_query_time_encoder_failure_accounting_blocker',
                'index_am_query_time_encoder_failure_accounting_not_attached',
            'query_time_encoder_contract_gap',
                'index_am_query_time_encoder_not_attached',
            'product_query_model_holder', 'shared_runtime_service',
            'backend_local_model_session_allowed_for_product_query', false,
            'query_time_encoder_product_path_ready', false,
            'text_query_ready', false,
            'runtime_ready', false,
            'generation_ready', false,
            'atom_query_ready', false,
            'reason', 'model_generation_unconfigured'
        );
    END IF;

    IF semantic_bridge_configured THEN
        BEGIN
            semantic_maintenance_plan :=
                ii42_model_semantic_maintenance_plan(index_name);
            semantic_debt_status := semantic_maintenance_plan->'semantic_debt';
            overlay_status := semantic_maintenance_plan->'semantic_overlay';
            semantic_delta_status :=
                semantic_maintenance_plan->'semantic_delta_generation';
            native_ingestion_plan :=
                ii42_model_semantic_native_ingestion_plan(index_name);
            IF generation_exists THEN
                native_authority_handoff_plan :=
                    ii42_model_semantic_native_ingestion_authority_handoff_plan(
                        index_name,
                        NULL
                    );
                native_posting_writer_plan :=
                    ii42_model_semantic_native_posting_writer_plan(
                        index_name,
                        NULL
                    );
            ELSE
                native_authority_handoff_plan := jsonb_build_object(
                    'api_version', 'A210',
                    'operation', 'semantic_native_authority_handoff_plan',
                    'index_name', index_name::text,
                    'generation_id', index_status->>'generation_id',
                    'semantic_bridge_configured', true,
                    'native_debt_log_selection_ready', false,
                    'sql_ledger_preflight_ready', false,
                    'native_lifecycle_preconditions_ready', false,
                    'native_debt_lifecycle_authority_handoff_attached',
                        false,
                    'native_debt_lifecycle_authority_handoff_ready', false,
                    'maintenance_encoder_invocation_attached', false,
                    'maintenance_encoder_failure_accounting_attached',
                        false,
                    'query_time_encoder_invocation_attached', false,
                    'query_time_encoder_failure_accounting_attached',
                        false,
                    'encoder_failure_accounting_attached', false,
                    'final_c_index_am_posting_storage_attached', false,
                    'sql_ledger_authoritative', true,
                    'native_record_stream_is_authoritative', false,
                    'handoff_blocker', 'model_generation_unavailable'
                );
                native_posting_writer_plan := jsonb_build_object(
                    'api_version', 'A210',
                    'operation', 'semantic_native_posting_writer_plan',
                    'writer_contract_version',
                        'A210.native_posting_writer_plan.v1',
                    'index_name', index_name::text,
                    'semantic_bridge_configured', true,
                    'writer_ready', false,
                    'writer_blocker', 'model_generation_unavailable',
                    'current_c_primitives_attached', false,
                    'single_call_c_index_am_posting_writer_attached',
                        false,
                    'final_c_index_am_posting_writer_attached', false,
                    'final_c_index_am_posting_writer_blocker',
                        'model_generation_unavailable',
                    'writer_contract_gap',
                        'final_c_index_am_posting_writer_not_attached',
                    'final_writer_migration_target',
                        'single_c_index_am_posting_writer',
                    'native_semantic_c_index_am_posting_ingestion_attached',
                        false,
                    'direct_native_semantic_posting_ingestion_attached',
                        false,
                    'c_spi_query_time_encoder_invocation_attached', false,
                    'c_spi_query_time_encoder_invocation_scope',
                        'model_generation_unavailable',
                    'c_spi_query_time_encoder_failure_accounting_attached',
                        false
                );
            END IF;
        EXCEPTION WHEN others THEN
            semantic_debt_error := SQLERRM;
            overlay_error := SQLERRM;
            semantic_delta_error := SQLERRM;
            native_authority_handoff_error := SQLERRM;
            native_posting_writer_error := SQLERRM;
        END;
    ELSE
        semantic_maintenance_plan := jsonb_build_object(
            'api_version', 'A200e',
            'operation', 'semantic_maintenance_plan',
            'index_name', index_name::text,
            'maintenance_due', false,
            'urgent_due', false,
            'compaction_due', false,
            'reason', 'semantic_bridge_unconfigured',
            'worker_consumes_semantic_debt', true,
            'maintenance_priority', jsonb_build_object(
                'shared_resident_repair', false,
                'native_semantic_repair_or_clear', false,
                'urgent', false,
                'stale_lexical_debt',
                    COALESCE((details_json->>'stale')::boolean, false),
                'hot_shared_preload_candidate', false,
                'matches_c_worker_comparator', true,
                'matches_sql_due_helper', true
            ),
            'semantic_delta_generation', jsonb_build_object(
                'api_version', 'A210',
                'semantic_delta_generation_available', false,
                'materialized_generation_exists', false,
                'materialized_generation_current', false,
                'reason', 'semantic_bridge_unconfigured'
            )
        );
        semantic_delta_status :=
            semantic_maintenance_plan->'semantic_delta_generation';
        native_ingestion_plan := jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_ingestion_plan',
            'index_name', index_name::text,
            'semantic_bridge_configured', false,
            'native_debt_log_record_stream_available', false,
            'native_debt_log_record_stream_consistent', true,
            'native_debt_log_record_stream_can_drive_worker', false,
            'native_record_stream_is_authoritative', false,
            'sql_ledger_authoritative', true,
            'direct_native_semantic_posting_ingestion_attached', false,
            'direct_native_semantic_posting_ingestion_ready', false,
            'direct_native_semantic_empty_tail_apply_attached', false,
            'direct_native_semantic_empty_tail_apply_ready', false,
            'direct_native_semantic_append_merge_apply_attached', false,
            'native_semantic_encoded_worker_data_plane_attached', false,
            'native_semantic_encoded_worker_data_plane_scope',
                'semantic_bridge_unconfigured',
            'maintenance_encoder_invocation_attached', false,
            'maintenance_encoder_failure_accounting_attached', false,
            'query_time_encoder_invocation_attached', false,
            'query_time_encoder_failure_accounting_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'semantic_bridge_unconfigured',
            'direct_native_semantic_tail_fold_lifecycle_attached', false,
            'native_semantic_c_index_am_posting_ingestion_attached', false,
            'current_native_semantic_lifecycle_route',
                'semantic_bridge_unconfigured',
            'direct_native_semantic_empty_tail_apply_scope',
                'semantic_bridge_unconfigured',
            'current_worker_input_source', 'semantic_bridge_unconfigured',
            'semantic_posting_materialization_target',
                'semantic_bridge_unconfigured',
            'next_storage_step', 'configure_semantic_debt_bridge'
        );
        native_authority_handoff_plan := jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_authority_handoff_plan',
            'index_name', index_name::text,
            'semantic_bridge_configured', false,
            'native_debt_log_selection_ready', false,
            'sql_ledger_preflight_ready', false,
            'native_lifecycle_preconditions_ready', false,
            'native_debt_lifecycle_authority_handoff_attached', false,
            'native_debt_lifecycle_authority_handoff_ready', false,
            'maintenance_encoder_invocation_attached', false,
            'maintenance_encoder_failure_accounting_attached', false,
            'query_time_encoder_invocation_attached', false,
            'query_time_encoder_failure_accounting_attached', false,
            'encoder_failure_accounting_attached', false,
            'final_c_index_am_posting_storage_attached', false,
            'sql_ledger_authoritative', true,
            'native_record_stream_is_authoritative', false,
            'handoff_blocker', 'semantic_bridge_unconfigured'
        );
        native_posting_writer_plan := jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_posting_writer_plan',
            'writer_contract_version',
                'A210.native_posting_writer_plan.v1',
            'index_name', index_name::text,
            'semantic_bridge_configured', false,
            'writer_ready', false,
            'writer_blocker', 'semantic_bridge_unconfigured',
            'current_c_primitives_attached', false,
            'single_call_c_index_am_posting_writer_attached', false,
            'final_c_index_am_posting_writer_attached', false,
            'final_c_index_am_posting_writer_blocker',
                'semantic_bridge_unconfigured',
            'writer_contract_gap',
                'final_c_index_am_posting_writer_not_attached',
            'final_writer_migration_target',
                'single_c_index_am_posting_writer',
            'native_semantic_c_index_am_posting_ingestion_attached',
                false,
            'direct_native_semantic_posting_ingestion_attached', false,
            'c_spi_query_time_encoder_invocation_attached', false,
            'c_spi_query_time_encoder_invocation_scope',
                'semantic_bridge_unconfigured',
            'c_spi_query_time_encoder_failure_accounting_attached', false
        );
    END IF;

    IF semantic_bridge_configured THEN
        IF generation_exists THEN
            BEGIN
                native_tail_fold_manifest_status :=
                    ii42_model_semantic_native_tail_fold_manifest_status(
                        index_name
                    );
            EXCEPTION WHEN others THEN
                native_tail_fold_manifest_error := SQLERRM;
                native_tail_fold_manifest_status := jsonb_build_object(
                    'api_version', 'A210',
                    'operation',
                        'semantic_native_tail_fold_manifest_status',
                    'index_name', index_name::text,
                    'generation_table', index_status->>'generation_table',
                    'generation_id', index_status->>'generation_id',
                    'manifest_present', false,
                    'manifest_valid', false,
                    'validation_reason',
                        'native_tail_fold_manifest_status_unavailable',
                    'error', native_tail_fold_manifest_error
                );
            END;
        ELSE
            native_tail_fold_manifest_status := jsonb_build_object(
                'api_version', 'A210',
                'operation', 'semantic_native_tail_fold_manifest_status',
                'index_name', index_name::text,
                'generation_table', index_status->>'generation_table',
                'generation_id', index_status->>'generation_id',
                'manifest_present', false,
                'manifest_valid', false,
                'validation_reason', 'model_generation_unavailable'
            );
        END IF;
    ELSE
        native_tail_fold_manifest_status := jsonb_build_object(
            'api_version', 'A210',
            'operation', 'semantic_native_tail_fold_manifest_status',
            'index_name', index_name::text,
            'generation_table', index_status->>'generation_table',
            'generation_id', index_status->>'generation_id',
            'manifest_present', false,
            'manifest_valid', false,
            'validation_reason', 'semantic_bridge_unconfigured'
        );
    END IF;

    BEGIN
        generation_cache_status := ii42_generation_cache_state_json(index_name);
    EXCEPTION WHEN others THEN
        generation_cache_error := SQLERRM;
    END;

    pending_lexical_total :=
        COALESCE((details_json->>'pending_writes')::int8, 0) +
        COALESCE((details_json->>'pending_deletes')::int8, 0);
    lexical_delta_records :=
        COALESCE((details_json->>'delta_records')::int8, 0);
    lexical_delta_bytes :=
        COALESCE((details_json->>'delta_bytes')::int8, 0);
    lexical_doc_count :=
        COALESCE((details_json->>'docs')::int8, 0);
    lexical_rebuild_threshold :=
        COALESCE((details_json->>'auto_rebuild_threshold')::int4, 0);
    lexical_delta_bytes_threshold :=
        COALESCE((details_json->>'auto_rebuild_delta_bytes')::int4, 0);
    lexical_churn_ratio_threshold :=
        COALESCE((details_json->>'auto_rebuild_churn_ratio')::float8, 0.0);
    covered_delta_fold_due := COALESCE(
        (
            generation_cache_status
            #>>'{shared_holder_effective,covered_delta_fold_due}'
        )::boolean,
        false
    );
    rebuild_required := COALESCE(
        (details_json->>'rebuild_required')::boolean,
        false
    );
    lexical_rebuild_due :=
        COALESCE((details_json->>'stale')::boolean, false)
        OR rebuild_required
        OR (
            pending_lexical_total > 0
            AND lexical_rebuild_threshold > 0
            AND pending_lexical_total >= lexical_rebuild_threshold
        )
        OR (
            lexical_delta_bytes > 0
            AND lexical_delta_bytes_threshold > 0
            AND lexical_delta_bytes >= lexical_delta_bytes_threshold
        )
        OR (
            pending_lexical_total > 0
            AND lexical_churn_ratio_threshold > 0.0
            AND (
                lexical_doc_count = 0
                OR (
                    pending_lexical_total::float8
                    / lexical_doc_count::float8
                ) >= lexical_churn_ratio_threshold
            )
        );
    native_semantic_repair_or_clear_due := COALESCE(
        (
            semantic_delta_status
            ->>'native_semantic_delta_repair_due'
        )::boolean,
        false
    )
    OR COALESCE(
        (
            semantic_delta_status
            ->>'native_semantic_delta_clear_due'
        )::boolean,
        false
    );
    native_debt_log_repair_due := semantic_bridge_configured
        AND NOT COALESCE(
            (
                semantic_debt_status
                ->>'native_semantic_debt_log_snapshot_consistent'
            )::boolean,
            true
        );
    native_semantic_delta_valid_for_fold := COALESCE(
        (
            generation_cache_status
            #>>'{native_semantic_delta,valid}'
        )::boolean,
        true
    );
    native_semantic_debt_log_valid_for_fold := COALESCE(
        (
            generation_cache_status
            #>>'{native_semantic_debt,log_valid}'
        )::boolean,
        true
    );
    native_semantic_tombstone_valid_for_fold := COALESCE(
        (
            generation_cache_status
            #>>'{native_semantic_tombstone,valid}'
        )::boolean,
        true
    );
    native_side_pages_valid_for_fold :=
        native_semantic_delta_valid_for_fold
        AND native_semantic_debt_log_valid_for_fold
        AND native_semantic_tombstone_valid_for_fold;
    native_side_page_validation_blocker := CASE
        WHEN native_semantic_delta_valid_for_fold IS DISTINCT FROM true
            THEN 'native_semantic_delta_invalid'
        WHEN native_semantic_debt_log_valid_for_fold IS DISTINCT FROM true
            THEN 'native_semantic_debt_log_invalid'
        WHEN native_semantic_tombstone_valid_for_fold IS DISTINCT FROM true
            THEN 'native_semantic_tombstone_invalid'
        ELSE 'none'
    END;
    lightweight_fold_execution_ready :=
        covered_delta_fold_due
        AND NOT rebuild_required
        AND native_side_pages_valid_for_fold
        AND NOT native_semantic_repair_or_clear_due
        AND NOT native_debt_log_repair_due
        AND lexical_delta_records > 0
        AND lexical_delta_records = pending_lexical_total;
    lightweight_fold_blocker := CASE
        WHEN lightweight_fold_execution_ready THEN 'none'
        WHEN native_side_pages_valid_for_fold IS DISTINCT FROM true
            THEN native_side_page_validation_blocker
        WHEN native_semantic_repair_or_clear_due
            THEN 'native_semantic_repair_or_clear_due'
        WHEN native_debt_log_repair_due
            THEN 'native_semantic_debt_log_repair_due'
        WHEN rebuild_required THEN 'rebuild_required'
        WHEN pending_lexical_total > 0 AND lexical_delta_records = 0 THEN
            'counter_only_or_unrecorded_payload'
        WHEN lexical_delta_records > 0
            AND lexical_delta_records <> pending_lexical_total THEN
            'incomplete_delta_payload'
        WHEN NOT covered_delta_fold_due THEN 'not_fold_due'
        ELSE 'not_eligible'
    END;
    folded_native_base_manifest_present := COALESCE(
        (
            native_tail_fold_manifest_status
            ->>'manifest_present'
        )::boolean,
        false
    );
    folded_native_base_manifest_valid := COALESCE(
        (
            native_tail_fold_manifest_status
            ->>'manifest_valid'
        )::boolean,
        false
    );
    fold_payload_state := jsonb_build_object(
        'pending_total', pending_lexical_total,
        'pending_writes',
            COALESCE((details_json->>'pending_writes')::int8, 0),
        'pending_deletes',
            COALESCE((details_json->>'pending_deletes')::int8, 0),
        'delta_records', lexical_delta_records,
        'delta_bytes', lexical_delta_bytes,
        'payload_complete',
            lexical_delta_records > 0
            AND lexical_delta_records = pending_lexical_total,
        'counter_only_debt',
            pending_lexical_total > 0
            AND lexical_delta_records = 0,
        'incomplete_delta_payload',
            lexical_delta_records > 0
            AND lexical_delta_records <> pending_lexical_total,
        'covered_delta_fold_due', covered_delta_fold_due,
        'lexical_rebuild_due', lexical_rebuild_due,
        'native_side_pages_valid_for_lightweight_fold',
            native_side_pages_valid_for_fold,
        'native_side_page_validation_blocker',
            native_side_page_validation_blocker,
        'native_semantic_delta_valid_for_lightweight_fold',
            native_semantic_delta_valid_for_fold,
        'native_semantic_delta_validation_reason',
            COALESCE(
                generation_cache_status
                    #>>'{native_semantic_delta,validation_reason}',
                'unavailable'
            ),
        'native_semantic_debt_log_valid_for_lightweight_fold',
            native_semantic_debt_log_valid_for_fold,
        'native_semantic_debt_log_validation_reason',
            COALESCE(
                generation_cache_status
                    #>>'{native_semantic_debt,log_validation_reason}',
                'unavailable'
            ),
        'native_semantic_tombstone_valid_for_lightweight_fold',
            native_semantic_tombstone_valid_for_fold,
        'native_semantic_tombstone_validation_reason',
            COALESCE(
                generation_cache_status
                    #>>'{native_semantic_tombstone,validation_reason}',
                'unavailable'
            ),
        'auto_rebuild_threshold', lexical_rebuild_threshold,
        'auto_rebuild_delta_bytes', lexical_delta_bytes_threshold,
        'auto_rebuild_churn_ratio', lexical_churn_ratio_threshold
    );
    native_direct_route_enabled := COALESCE(
        (
            native_ingestion_plan
            ->>'native_semantic_delta_maintenance_enabled'
        )::boolean,
        false
    );
    native_direct_record_stream_ready := COALESCE(
        (
            native_ingestion_plan
            ->>'native_debt_log_record_stream_can_drive_worker'
        )::boolean,
        false
    );
    native_direct_empty_tail_attached := COALESCE(
        (
            native_ingestion_plan
            ->>'direct_native_semantic_empty_tail_apply_attached'
        )::boolean,
        false
    );
    native_direct_empty_tail_ready := COALESCE(
        (
            native_ingestion_plan
            ->>'direct_native_semantic_empty_tail_apply_ready'
        )::boolean,
        false
    );
    native_direct_append_merge_attached := COALESCE(
        (
            native_ingestion_plan
            ->>'direct_native_semantic_append_merge_apply_attached'
        )::boolean,
        false
    );
    native_direct_tail_present := COALESCE(
        (
            generation_cache_status
            #>>'{native_semantic_delta,present}'
        )::boolean,
        false
    );
    native_direct_tail_valid := COALESCE(
        (
            generation_cache_status
            #>>'{native_semantic_delta,valid}'
        )::boolean,
        false
    );
    native_direct_plan_due := COALESCE(
        (
            semantic_maintenance_plan
            #>>'{native_semantic_direct_apply,due}'
        )::boolean,
        false
    );
    native_direct_plan_mode := COALESCE(
        semantic_maintenance_plan
        #>>'{native_semantic_direct_apply,mode}',
        'none'
    );
    native_direct_plan_blocker := COALESCE(
        semantic_maintenance_plan
        #>>'{native_semantic_direct_apply,blocker}',
        'native_semantic_direct_apply_blocked'
    );
    native_debt_fallback_candidate :=
        semantic_bridge_configured
        AND native_direct_route_enabled
        AND native_direct_record_stream_ready
        AND NOT native_semantic_repair_or_clear_due
        AND NOT native_debt_log_repair_due
        AND NOT native_direct_plan_due
        AND COALESCE(
            (semantic_maintenance_plan->>'maintenance_due')::boolean,
            false
        )
        AND native_direct_plan_blocker IN (
            'empty_tail_requires_encode_only_full_batch',
            'empty_tail_requires_full_pending_batch',
            'native_semantic_direct_apply_blocked',
            'native_semantic_empty_tail_not_ready',
            'native_semantic_append_merge_not_ready'
        );

    IF NOT semantic_bridge_configured THEN
        native_direct_apply_blocker := 'semantic_bridge_unconfigured';
    ELSIF NOT native_direct_route_enabled THEN
        native_direct_apply_blocker :=
            'native_semantic_delta_maintenance_disabled';
    ELSIF native_semantic_repair_or_clear_due THEN
        native_direct_apply_blocker := 'native_semantic_repair_or_clear_due';
    ELSIF native_debt_log_repair_due THEN
        native_direct_apply_blocker := 'native_semantic_debt_log_repair_due';
    ELSIF native_direct_plan_due THEN
        native_direct_apply_candidate := true;
        native_direct_apply_mode := native_direct_plan_mode;
        native_direct_apply_blocker := 'none';
    ELSIF native_direct_plan_blocker <> 'none' THEN
        native_direct_apply_blocker := native_direct_plan_blocker;
    ELSIF NOT native_direct_record_stream_ready THEN
        native_direct_apply_blocker := 'no_native_semantic_debt_records';
    ELSIF native_direct_empty_tail_attached
        AND native_direct_empty_tail_ready
        AND NOT native_direct_tail_present
    THEN
        native_direct_apply_candidate := true;
        native_direct_apply_mode := 'native_semantic_empty_tail_apply';
        native_direct_apply_blocker := 'none';
    ELSIF native_direct_append_merge_attached
        AND native_direct_tail_present
        AND native_direct_tail_valid
    THEN
        native_direct_apply_candidate := true;
        native_direct_apply_mode := 'native_semantic_append_merge_apply';
        native_direct_apply_blocker := 'none';
    ELSIF native_direct_tail_present AND NOT native_direct_tail_valid THEN
        native_direct_apply_blocker := 'native_semantic_tail_invalid';
    ELSIF NOT native_direct_tail_present THEN
        native_direct_apply_blocker := 'native_semantic_empty_tail_not_ready';
    ELSE
        native_direct_apply_blocker :=
            'native_semantic_append_merge_not_ready';
    END IF;

    current_semantic_materialization_strategy := CASE
        WHEN native_semantic_repair_or_clear_due
        THEN 'native_semantic_repair_or_clear'
        WHEN native_debt_log_repair_due
        THEN 'native_semantic_debt_log_repair'
        WHEN native_direct_apply_candidate
        THEN native_direct_apply_mode
        WHEN native_debt_fallback_candidate
        THEN 'native_semantic_debt_fallback_publish'
        WHEN COALESCE(
            (semantic_maintenance_plan->>'maintenance_due')::boolean,
            false
        )
        THEN 'sql_ledger_generation_table_bridge'
        ELSE 'none'
    END;
    target_semantic_materialization_strategy := CASE
        WHEN native_semantic_repair_or_clear_due
        THEN 'native_semantic_repair_or_clear'
        WHEN native_debt_log_repair_due
        THEN 'native_semantic_debt_log_repair'
        WHEN native_direct_apply_candidate
        THEN native_direct_apply_mode
        WHEN native_debt_fallback_candidate
        THEN 'native_semantic_debt_fallback_publish'
        WHEN COALESCE(
            (semantic_maintenance_plan->>'maintenance_due')::boolean,
            false
        )
        THEN
            CASE
                WHEN native_direct_route_enabled
                THEN 'native_semantic_direct_apply'
                ELSE 'sql_ledger_generation_table_bridge'
            END
        ELSE 'none'
    END;
    next_semantic_materialization_step := CASE
        WHEN native_semantic_repair_or_clear_due
        THEN 'repair_or_clear_native_semantic_delta'
        WHEN native_debt_log_repair_due
        THEN 'repair_native_semantic_debt_log'
        WHEN native_direct_apply_candidate
        THEN 'run_' || native_direct_apply_mode
        WHEN native_debt_fallback_candidate
        THEN 'run_native_semantic_debt_fallback_maintenance'
        WHEN COALESCE(
            (semantic_maintenance_plan->>'maintenance_due')::boolean,
            false
        ) AND native_direct_route_enabled
        THEN 'resolve_native_semantic_direct_apply_blocker'
        WHEN COALESCE(
            (semantic_maintenance_plan->>'maintenance_due')::boolean,
            false
        )
        THEN 'run_sql_ledger_generation_table_bridge'
        ELSE 'none'
    END;
    semantic_pending_rows := COALESCE(
        (semantic_debt_status->>'pending_total_tuples')::int8,
        0
    );
    BEGIN
        realtime_readiness_status :=
            ii42_model_mutable_realtime_readiness(index_name);
        consistency_policy := COALESCE(
            realtime_readiness_status->>'consistency_policy',
            consistency_policy
        );
        semantic_pending_rows := COALESCE(
            (
                realtime_readiness_status
                ->>'realtime_pending_semantic_rows'
            )::int8,
            semantic_pending_rows
        );
        realtime_semantic_query_ready := COALESCE(
            (
                realtime_readiness_status
                ->>'realtime_semantic_query_ready'
            )::boolean,
            false
        );
        realtime_semantic_query_blocker := COALESCE(
            realtime_readiness_status->>'realtime_semantic_query_blocker',
            'semantic_readiness_unavailable'
        );
    EXCEPTION WHEN others THEN
        realtime_readiness_error := SQLERRM;
        realtime_semantic_query_ready :=
            consistency_policy IS DISTINCT FROM 'realtime';
        realtime_semantic_query_blocker := CASE
            WHEN consistency_policy IS DISTINCT FROM 'realtime' THEN 'none'
            ELSE 'semantic_readiness_unavailable'
        END;
    END;

    RETURN jsonb_build_object(
        'api_version', 'A200f',
        'index_name', index_name::text,
        'is_model_configured', is_model_configured,
        'is_generation_configured', is_generation_configured,
        'semantic_bridge_configured', semantic_bridge_configured,
        'implementation_stage',
            'semantic_native_lifecycle_complete_index_am_ingestion_pending',
        'contract', ii42_model_mutable_maintenance_contract(),
        'consistency', jsonb_build_object(
            'policy', consistency_policy,
            'recommended_for_model_backed_large_indexes', 'eventual',
            'hidden_default', false,
            'is_eventual_recommended',
                is_model_configured
                AND consistency_policy IS DISTINCT FROM 'eventual',
            'realtime_requires_synchronous_semantic_encode', true,
            'realtime_semantic_query_ready',
                realtime_semantic_query_ready,
            'realtime_semantic_query_blocker',
                realtime_semantic_query_blocker,
            'realtime_pending_semantic_rows', semantic_pending_rows,
            'realtime_readiness',
                COALESCE(
                    realtime_readiness_status,
                    jsonb_build_object(
                        'api_version', 'A210',
                        'operation', 'model_mutable_realtime_readiness',
                        'index_name', index_name::text,
                        'realtime_semantic_query_ready',
                            realtime_semantic_query_ready,
                        'realtime_semantic_query_blocker',
                            realtime_semantic_query_blocker,
                        'realtime_pending_semantic_rows',
                            semantic_pending_rows,
                        'error', realtime_readiness_error,
                        'runtime_or_deployment_status_read', false,
                        'model_session_required', false
                    )
                ),
            'runtime_or_deployment_status_read_for_readiness',
                false,
            'single_policy_for_lexical_and_semantic', true
        ),
        'lexical_debt', jsonb_build_object(
            'source', 'ii42_index_details',
            'stale',
                COALESCE((details_json->>'stale')::boolean, false),
            'pending_writes',
                COALESCE((details_json->>'pending_writes')::int8, 0),
            'pending_deletes',
                COALESCE((details_json->>'pending_deletes')::int8, 0),
            'delta_records',
                COALESCE((details_json->>'delta_records')::int8, 0),
            'delta_bytes',
                COALESCE((details_json->>'delta_bytes')::int8, 0),
            'auto_rebuild_threshold',
                COALESCE(
                    (details_json->>'auto_rebuild_threshold')::int4,
                    0
                ),
            'auto_rebuild_delta_bytes',
                COALESCE(
                    (details_json->>'auto_rebuild_delta_bytes')::int4,
                    0
                ),
            'auto_rebuild_churn_ratio',
                COALESCE(
                    (details_json->>'auto_rebuild_churn_ratio')::float8,
                    0.0
                ),
            'query_overlay_max_records',
                COALESCE(
                    (details_json->>'query_overlay_max_records')::int4,
                    0
                ),
            'query_overlay_max_bytes',
                COALESCE(
                    (details_json->>'query_overlay_max_bytes')::int4,
                    0
                )
        ),
        'semantic_debt',
            COALESCE(
                semantic_debt_status,
                jsonb_build_object(
                    'api_version', 'A200e',
                    'source', 'A200e_unconfigured_debt_ledger',
                    'debt_ledger_attached', false,
                    'native_index_am_counters_attached', false,
                    'native_semantic_page_storage_available', false,
                    'native_semantic_page_storage_role',
                        'semantic_bridge_unconfigured',
                    'native_semantic_debt_log_pages_available', true,
                    'native_semantic_debt_log_pages_attached', false,
                    'native_semantic_debt_log_present', false,
                    'native_semantic_debt_log_valid', true,
                    'native_semantic_debt_log_bytes', 0,
                    'native_semantic_debt_ingestion_attached', false,
                    'semantic_debt_ingestion_source',
                        'semantic_bridge_unconfigured',
                    'pending_encode_tuples', 0,
                    'pending_replace_tuples', 0,
                    'pending_delete_tuples', 0,
                    'pending_total_tuples', 0,
                    'pending_encode_bytes_estimate', 0,
                    'failed_tuples', 0,
                    'semantic_stale', false,
                    'last_semantic_generation_id',
                        index_status->>'generation_id',
                    'last_semantic_encode_error', NULL,
                    'reason',
                        'semantic_debt_table reloption is not configured'
                )
            ),
        'native_semantic_ingestion_plan', native_ingestion_plan,
        'native_semantic_authority_handoff_plan',
            COALESCE(
                native_authority_handoff_plan,
                jsonb_build_object(
                    'api_version', 'A210',
                    'operation', 'semantic_native_authority_handoff_plan',
                    'index_name', index_name::text,
                    'semantic_bridge_configured', semantic_bridge_configured,
                    'native_debt_lifecycle_authority_handoff_ready', false,
                    'handoff_blocker',
                        COALESCE(
                            native_authority_handoff_error,
                            'authority_handoff_plan_unavailable'
                        ),
                    'error', native_authority_handoff_error
                )
            ),
        'native_semantic_posting_writer_plan',
            COALESCE(
                native_posting_writer_plan,
                jsonb_build_object(
                    'api_version', 'A210',
                    'operation', 'semantic_native_posting_writer_plan',
                    'writer_contract_version',
                        'A210.native_posting_writer_plan.v1',
                    'index_name', index_name::text,
                    'semantic_bridge_configured', semantic_bridge_configured,
                    'writer_ready', false,
                    'writer_blocker',
                        COALESCE(
                            native_posting_writer_error,
                            'posting_writer_plan_unavailable'
                        ),
                    'final_c_index_am_posting_writer_attached', false,
                    'final_c_index_am_posting_writer_blocker',
                        COALESCE(
                            native_posting_writer_error,
                            'posting_writer_plan_unavailable'
                        ),
                    'writer_contract_gap',
                        'final_c_index_am_posting_writer_not_attached',
                    'final_writer_migration_target',
                        'single_c_index_am_posting_writer',
                    'error', native_posting_writer_error
                )
            ),
        'folded_native_base_manifest_status',
            native_tail_fold_manifest_status,
        'folded_native_base_manifest_present',
            folded_native_base_manifest_present,
        'folded_native_base_manifest_valid',
            folded_native_base_manifest_valid,
        'folded_native_base_manifest_validation_reason',
            COALESCE(
                native_tail_fold_manifest_status->>'validation_reason',
                'native_tail_fold_manifest_status_unavailable'
            ),
        'segments', jsonb_build_object(
            'base_segment', jsonb_build_object(
                'generation_exists', generation_exists,
                'generation_ready', generation_ready,
                'generation_table', index_status->>'generation_table',
                'generation_id', index_status->>'generation_id',
                'folded_native_base_manifest_present',
                    folded_native_base_manifest_present,
                'folded_native_base_manifest_valid',
                    folded_native_base_manifest_valid,
                'folded_native_base_manifest_validation_reason',
                    COALESCE(
                        native_tail_fold_manifest_status
                            ->>'validation_reason',
                        'native_tail_fold_manifest_status_unavailable'
                    )
            ),
            'delta_segment', jsonb_build_object(
                'semantic_delta_overlay_api_available', true,
                'semantic_delta_overlay_attached',
                    overlay_status IS NOT NULL,
                'native_semantic_page_storage_available',
                    COALESCE(
                        (
                            overlay_status
                            ->>'native_semantic_page_storage_available'
                        )::boolean,
                        false
                    ),
                'native_semantic_page_storage_role',
                    COALESCE(
                        overlay_status
                            ->>'native_semantic_page_storage_role',
                        'semantic_bridge_unconfigured'
                    ),
                'native_semantic_index_am_ingestion_attached',
                    COALESCE(
                        (
                            overlay_status
                            ->>'native_semantic_index_am_ingestion_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_c_index_am_posting_ingestion_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'native_semantic_c_index_am_posting_ingestion_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_c_spi_query_time_encoder_invocation_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'c_spi_query_time_encoder_invocation_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_c_spi_query_time_encoder_failure_accounting_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'c_spi_query_time_encoder_failure_accounting_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_c_spi_posting_writer_attached',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'single_call_c_spi_native_posting_writer_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_lock_owned_worker_posting_writer_attached',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'lock_owned_worker_posting_writer_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_lock_owned_encoded_posting_writer_attached',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'lock_owned_encoded_posting_writer_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_empty_tail_apply_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'direct_native_semantic_empty_tail_apply_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_empty_tail_apply_ready',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'direct_native_semantic_empty_tail_apply_ready'
                        )::boolean,
                        false
                    ),
                'native_semantic_append_merge_apply_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'direct_native_semantic_append_merge_apply_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_encoded_worker_data_plane_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'native_semantic_encoded_worker_data_plane_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_encoded_worker_data_plane_scope',
                    COALESCE(
                        native_ingestion_plan
                            ->>'native_semantic_encoded_worker_data_plane_scope',
                        'semantic_bridge_unconfigured'
                    ),
                'native_semantic_encoded_data_plane_apply_ready',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'encoded_native_data_plane_apply_ready'
                        )::boolean,
                        false
                    ),
                'native_semantic_encoded_data_plane_apply_blocker',
                    COALESCE(
                        native_posting_writer_plan
                            ->>'encoded_native_data_plane_apply_blocker',
                        'posting_writer_plan_unavailable'
                    ),
                'native_semantic_lock_owned_encoded_data_plane_first_attached',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'lock_owned_encoded_data_plane_first_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_tail_fold_lifecycle_attached',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_page_storage_lifecycle_complete',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'native_semantic_page_storage_lifecycle_complete'
                        )::boolean,
                        false
                    ),
                'lightweight_multi_delta_fold_lifecycle_complete',
                    COALESCE(
                        (
                            native_ingestion_plan
                            ->>'lightweight_multi_delta_fold_lifecycle_complete'
                        )::boolean,
                        false
                    ),
                'native_semantic_final_c_index_am_tail_fold_attached',
                    COALESCE(
                        (
                            semantic_maintenance_plan
                            #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_attached}'
                        )::boolean,
                        false
                    ),
                'native_semantic_final_c_index_am_tail_fold_blocker',
                    COALESCE(
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_blocker}',
                        'single_call_c_index_am_tail_fold_not_attached'
                    ),
                'native_semantic_tail_fold_contract_gap',
                    COALESCE(
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,tail_fold_contract_gap}',
                        'single_call_c_index_am_tail_fold_not_attached'
                    ),
                'native_semantic_final_tail_fold_migration_target',
                    COALESCE(
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,final_tail_fold_migration_target}',
                        'single_c_index_am_base_native_tombstone_fold'
                    ),
                'remaining_native_semantic_index_am_work',
                    COALESCE(
                        native_ingestion_plan
                            ->>'remaining_native_semantic_index_am_work',
                        'semantic_bridge_unconfigured'
                    ),
                'remaining_native_semantic_index_am_scope',
                    COALESCE(
                        native_ingestion_plan
                            ->'remaining_native_semantic_index_am_scope',
                        '[]'::jsonb
                    ),
                'native_semantic_lifecycle_execution_route',
                    COALESCE(
                        native_ingestion_plan
                            ->>'current_native_semantic_lifecycle_route',
                        'semantic_bridge_unconfigured'
                    ),
                'native_semantic_ingestion_source',
                    COALESCE(
                        overlay_status
                            ->>'native_semantic_ingestion_source',
                        'semantic_bridge_unconfigured'
                    ),
                'native_semantic_ingestion_plan',
                    native_ingestion_plan,
                'native_semantic_authority_handoff_plan',
                    native_authority_handoff_plan,
                'native_semantic_posting_writer_plan',
                    native_posting_writer_plan,
                'native_semantic_posting_writer_ready',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'writer_ready'
                        )::boolean,
                        false
                    ),
                'native_semantic_posting_writer_blocker',
                    COALESCE(
                        native_posting_writer_plan->>'writer_blocker',
                        'posting_writer_plan_unavailable'
                    ),
                'native_semantic_final_c_index_am_posting_writer_attached',
                    COALESCE(
                        (
                            native_posting_writer_plan
                            ->>'final_c_index_am_posting_writer_attached'
                        )::boolean,
                        false
                    ),
                'native_semantic_final_c_index_am_posting_writer_blocker',
                    COALESCE(
                        native_posting_writer_plan
                            ->>'final_c_index_am_posting_writer_blocker',
                        'posting_writer_plan_unavailable'
                    ),
                'native_semantic_writer_contract_gap',
                    COALESCE(
                        native_posting_writer_plan->>'writer_contract_gap',
                        'final_c_index_am_posting_writer_not_attached'
                    ),
                'native_semantic_final_writer_migration_target',
                    COALESCE(
                        native_posting_writer_plan
                            ->>'final_writer_migration_target',
                        'single_c_index_am_posting_writer'
                    ),
                'native_debt_lifecycle_authority_handoff_ready',
                    COALESCE(
                        (
                            native_authority_handoff_plan
                            ->>'native_debt_lifecycle_authority_handoff_ready'
                        )::boolean,
                        false
                    ),
                'native_debt_lifecycle_authority_handoff_blocker',
                    COALESCE(
                        native_authority_handoff_plan->>'handoff_blocker',
                        'authority_handoff_plan_unavailable'
                    ),
                'semantic_delta_generation_bridge',
                    COALESCE(
                        semantic_delta_status,
                        jsonb_build_object(
                            'api_version', 'A210',
                            'semantic_delta_generation_available', false,
                            'materialized_generation_current', false,
                            'reason', COALESCE(
                                semantic_delta_error,
                                'semantic delta status unavailable'
                            )
                        )
                    ),
                'lexical_delta_overlay_source', 'existing ii42 delta path',
                'overlay_status', overlay_status
            ),
            'tombstone_segment', jsonb_build_object(
                'semantic_tombstone_overlay_api_available', true,
                'semantic_tombstones_attached',
                    overlay_status IS NOT NULL,
                'delete_debt_source', 'existing ii42 pending delete counters'
            )
        ),
        'maintenance', jsonb_build_object(
            'uses_existing_ii42_workers', true,
            'separate_sae_scheduler', false,
            'worker_ready_for_semantic_debt', true,
            'native_semantic_page_storage_available',
                COALESCE(
                    (
                        semantic_debt_status
                        ->>'native_semantic_page_storage_available'
                    )::boolean,
                    false
                ),
            'native_semantic_debt_ingestion_attached',
                COALESCE(
                    (
                        semantic_debt_status
                        ->>'native_semantic_debt_ingestion_attached'
                )::boolean,
                false
            ),
            'native_semantic_c_index_am_posting_ingestion_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'native_semantic_c_index_am_posting_ingestion_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_final_c_index_am_posting_writer_attached',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'final_c_index_am_posting_writer_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_final_c_index_am_posting_writer_blocker',
                COALESCE(
                    native_posting_writer_plan
                        ->>'final_c_index_am_posting_writer_blocker',
                    'posting_writer_plan_unavailable'
                ),
            'native_semantic_writer_contract_gap',
                COALESCE(
                    native_posting_writer_plan->>'writer_contract_gap',
                    'final_c_index_am_posting_writer_not_attached'
                ),
            'native_semantic_final_writer_migration_target',
                COALESCE(
                    native_posting_writer_plan->>'final_writer_migration_target',
                    'single_c_index_am_posting_writer'
                ),
            'native_semantic_c_spi_query_time_encoder_invocation_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'c_spi_query_time_encoder_invocation_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_c_spi_query_time_encoder_failure_accounting_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'c_spi_query_time_encoder_failure_accounting_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_c_spi_posting_writer_attached',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'single_call_c_spi_native_posting_writer_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_lock_owned_worker_posting_writer_attached',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'lock_owned_worker_posting_writer_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_lock_owned_encoded_posting_writer_attached',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'lock_owned_encoded_posting_writer_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_empty_tail_apply_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'direct_native_semantic_empty_tail_apply_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_empty_tail_apply_ready',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'direct_native_semantic_empty_tail_apply_ready'
                )::boolean,
                false
            ),
            'native_semantic_append_merge_apply_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'direct_native_semantic_append_merge_apply_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_encoded_worker_data_plane_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'native_semantic_encoded_worker_data_plane_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_encoded_worker_data_plane_scope',
                COALESCE(
                    native_ingestion_plan
                        ->>'native_semantic_encoded_worker_data_plane_scope',
                    'semantic_bridge_unconfigured'
                ),
            'native_semantic_encoded_data_plane_apply_ready',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'encoded_native_data_plane_apply_ready'
                    )::boolean,
                    false
                ),
            'native_semantic_encoded_data_plane_apply_blocker',
                COALESCE(
                    native_posting_writer_plan
                        ->>'encoded_native_data_plane_apply_blocker',
                    'posting_writer_plan_unavailable'
                ),
            'native_semantic_lock_owned_encoded_data_plane_first_attached',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'lock_owned_encoded_data_plane_first_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_tail_fold_lifecycle_attached',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'direct_native_semantic_tail_fold_lifecycle_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_page_storage_lifecycle_complete',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'native_semantic_page_storage_lifecycle_complete'
                    )::boolean,
                    false
                ),
            'lightweight_multi_delta_fold_lifecycle_complete',
                COALESCE(
                    (
                        native_ingestion_plan
                        ->>'lightweight_multi_delta_fold_lifecycle_complete'
                    )::boolean,
                    false
                ),
            'native_semantic_final_c_index_am_tail_fold_attached',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_attached}'
                    )::boolean,
                    false
                ),
            'native_semantic_final_c_index_am_tail_fold_blocker',
                COALESCE(
                    semantic_maintenance_plan
                    #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_blocker}',
                    'single_call_c_index_am_tail_fold_not_attached'
                ),
            'native_semantic_tail_fold_contract_gap',
                COALESCE(
                    semantic_maintenance_plan
                    #>>'{native_semantic_tail_fold,tail_fold_contract_gap}',
                    'single_call_c_index_am_tail_fold_not_attached'
                ),
            'native_semantic_final_tail_fold_migration_target',
                COALESCE(
                    semantic_maintenance_plan
                    #>>'{native_semantic_tail_fold,final_tail_fold_migration_target}',
                    'single_c_index_am_base_native_tombstone_fold'
                ),
            'remaining_native_semantic_index_am_work',
                COALESCE(
                    native_ingestion_plan
                        ->>'remaining_native_semantic_index_am_work',
                    'semantic_bridge_unconfigured'
                ),
            'remaining_native_semantic_index_am_scope',
                COALESCE(
                    native_ingestion_plan
                        ->'remaining_native_semantic_index_am_scope',
                    '[]'::jsonb
                ),
            'native_semantic_lifecycle_execution_route',
                COALESCE(
                    native_ingestion_plan
                        ->>'current_native_semantic_lifecycle_route',
                    'semantic_bridge_unconfigured'
                ),
            'native_semantic_ingestion_plan',
                native_ingestion_plan
        )
        || jsonb_build_object(
            'semantic_debt_ingestion_source',
                COALESCE(
                    semantic_debt_status->>'semantic_debt_ingestion_source',
                    'semantic_bridge_unconfigured'
                ),
            'semantic_maintenance_plan',
                semantic_maintenance_plan,
            'semantic_maintenance_due',
                COALESCE(
                    (semantic_maintenance_plan->>'maintenance_due')::boolean,
                    false
                ),
            'semantic_compaction_due',
                COALESCE(
                    (semantic_maintenance_plan->>'compaction_due')::boolean,
                    false
                ),
            'lightweight_multi_delta_fold_candidate',
                covered_delta_fold_due
                AND NOT rebuild_required
                AND NOT native_semantic_repair_or_clear_due
                AND NOT native_debt_log_repair_due,
            'lightweight_multi_delta_fold_execution_ready',
                lightweight_fold_execution_ready,
            'lightweight_multi_delta_fold_blocker',
                lightweight_fold_blocker,
            'lightweight_multi_delta_fold_payload_state',
                fold_payload_state,
            'native_semantic_final_c_index_am_tail_fold_attached',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_attached}'
                    )::boolean,
                    false
                ),
            'native_semantic_final_c_index_am_tail_fold_blocker',
                COALESCE(
                    semantic_maintenance_plan
                    #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_blocker}',
                    'single_call_c_index_am_tail_fold_not_attached'
                ),
            'native_semantic_tail_fold_contract_gap',
                COALESCE(
                    semantic_maintenance_plan
                    #>>'{native_semantic_tail_fold,tail_fold_contract_gap}',
                    'single_call_c_index_am_tail_fold_not_attached'
                ),
            'native_semantic_final_tail_fold_migration_target',
                COALESCE(
                    semantic_maintenance_plan
                    #>>'{native_semantic_tail_fold,final_tail_fold_migration_target}',
                    'single_c_index_am_base_native_tombstone_fold'
                ),
            'native_side_pages_valid_for_lightweight_fold',
                native_side_pages_valid_for_fold,
            'native_side_page_validation_blocker',
                native_side_page_validation_blocker,
            'native_semantic_repair_or_clear_due',
                native_semantic_repair_or_clear_due,
            'native_semantic_debt_log_repair_due',
                native_debt_log_repair_due,
            'native_semantic_direct_apply_candidate',
                native_direct_apply_candidate,
            'native_semantic_direct_apply_mode',
                native_direct_apply_mode,
            'native_semantic_direct_apply_blocker',
                native_direct_apply_blocker,
            'native_semantic_direct_apply_requires_native_route',
                true,
            'native_semantic_direct_apply_route_enabled',
                native_direct_route_enabled,
            'native_semantic_direct_apply_record_stream_ready',
                native_direct_record_stream_ready,
            'native_semantic_debt_fallback_candidate',
                native_debt_fallback_candidate,
            'native_semantic_debt_fallback_source',
                CASE
                    WHEN native_debt_fallback_candidate
                    THEN 'native_semantic_debt_log_batch_state'
                    ELSE 'none'
                END,
            'native_semantic_direct_apply_tail_present',
                native_direct_tail_present,
            'native_semantic_direct_apply_tail_valid',
                native_direct_tail_valid,
            'current_semantic_materialization_strategy',
                current_semantic_materialization_strategy,
            'target_semantic_materialization_strategy',
                target_semantic_materialization_strategy,
            'next_semantic_materialization_step',
                next_semantic_materialization_step,
            'lightweight_multi_delta_fold_requires_payload_complete',
                true,
            'current_fold_strategy',
                CASE
                    WHEN native_semantic_repair_or_clear_due
                    THEN 'native_semantic_repair_or_clear'
                    WHEN native_debt_log_repair_due
                    THEN 'native_semantic_debt_log_repair'
                    WHEN lightweight_fold_execution_ready
                    THEN 'lightweight_multi_delta_fold'
                    WHEN covered_delta_fold_due OR lexical_rebuild_due
                    THEN 'full_rebuild_fallback'
                    ELSE 'none'
                END,
            'target_fold_strategy',
                CASE
                    WHEN native_semantic_repair_or_clear_due
                    THEN 'native_semantic_repair_or_clear'
                    WHEN native_debt_log_repair_due
                    THEN 'native_semantic_debt_log_repair'
                    WHEN covered_delta_fold_due
                    THEN 'lightweight_multi_delta_fold'
                    WHEN lexical_rebuild_due
                    THEN 'full_rebuild_fallback'
                    ELSE 'none'
                END,
            'next_implementation_step',
                CASE
                    WHEN native_semantic_repair_or_clear_due
                    THEN 'repair_or_clear_native_semantic_delta'
                    WHEN native_debt_log_repair_due
                    THEN 'repair_native_semantic_debt_log'
                    WHEN lightweight_fold_execution_ready
                    THEN 'run_lightweight_multi_delta_fold'
                    WHEN lexical_rebuild_due
                    THEN 'run_heap_backed_online_rebuild'
                    ELSE 'none'
                END,
            'configured_foreground_debt_bridge', true,
            'retired_generation_finalizer_available', true,
            'foreground_encode_required',
                consistency_policy = 'realtime',
            'foreground_encode_recommended', false
        )
        || jsonb_build_object(
            'native_semantic_authority_handoff_plan',
                native_authority_handoff_plan,
            'native_debt_lifecycle_authority_handoff_ready',
                COALESCE(
                    (
                        native_authority_handoff_plan
                        ->>'native_debt_lifecycle_authority_handoff_ready'
                    )::boolean,
                    false
                ),
            'native_debt_lifecycle_authority_handoff_blocker',
                COALESCE(
                    native_authority_handoff_plan->>'handoff_blocker',
                    'authority_handoff_plan_unavailable'
                ),
            'native_semantic_posting_writer_plan',
                native_posting_writer_plan,
            'native_semantic_posting_writer_ready',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'writer_ready'
                    )::boolean,
                    false
                ),
            'native_semantic_posting_writer_blocker',
                COALESCE(
                    native_posting_writer_plan->>'writer_blocker',
                    'posting_writer_plan_unavailable'
                ),
            'native_semantic_final_c_index_am_posting_writer_attached',
                COALESCE(
                    (
                        native_posting_writer_plan
                        ->>'final_c_index_am_posting_writer_attached'
                    )::boolean,
                    false
                ),
            'native_semantic_final_c_index_am_posting_writer_blocker',
                COALESCE(
                    native_posting_writer_plan
                        ->>'final_c_index_am_posting_writer_blocker',
                    'posting_writer_plan_unavailable'
                ),
            'native_semantic_writer_contract_gap',
                COALESCE(
                    native_posting_writer_plan->>'writer_contract_gap',
                    'final_c_index_am_posting_writer_not_attached'
                ),
            'native_semantic_final_writer_migration_target',
                COALESCE(
                    native_posting_writer_plan->>'final_writer_migration_target',
                    'single_c_index_am_posting_writer'
                ),
            'folded_native_base_manifest_status',
                native_tail_fold_manifest_status,
            'folded_native_base_manifest_present',
                folded_native_base_manifest_present,
            'folded_native_base_manifest_valid',
                folded_native_base_manifest_valid,
            'folded_native_base_manifest_validation_reason',
                COALESCE(
                    native_tail_fold_manifest_status->>'validation_reason',
                    'native_tail_fold_manifest_status_unavailable'
                ),
            'lightweight_multi_delta_fold_post_fold_manifest_required',
                true
        ),
        'shared_holder_readiness', (
            jsonb_build_object(
            'base_generation_ready', generation_ready,
            'lexical_delta_covered',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{shared_holder_effective,lexical_delta_covered}'
                    )::boolean,
                    false
                ),
            'tombstone_delta_covered',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{shared_holder_effective,tombstone_delta_covered}'
                    )::boolean,
                    false
                ),
            'lexical_delta_publish_due',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{shared_holder_effective,lexical_delta_publish_due}'
                    )::boolean,
                    false
                ),
            'tombstone_delta_publish_due',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{shared_holder_effective,tombstone_delta_publish_due}'
                    )::boolean,
                    false
                ),
            'covered_delta_query_complete',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{shared_holder_effective,covered_delta_query_complete}'
                    )::boolean,
                    false
                ),
            'covered_delta_fold_due',
                covered_delta_fold_due,
            'lightweight_multi_delta_fold_candidate',
                covered_delta_fold_due
                AND NOT rebuild_required
                AND NOT native_semantic_repair_or_clear_due
                AND NOT native_debt_log_repair_due,
            'lightweight_multi_delta_fold_execution_ready',
                lightweight_fold_execution_ready,
            'lightweight_multi_delta_fold_blocker',
                lightweight_fold_blocker,
            'lightweight_multi_delta_fold_payload_state',
                fold_payload_state,
            'native_side_pages_valid_for_lightweight_fold',
                native_side_pages_valid_for_fold,
            'native_side_page_validation_blocker',
                native_side_page_validation_blocker,
            'folded_native_base_manifest_present',
                folded_native_base_manifest_present,
            'folded_native_base_manifest_valid',
                folded_native_base_manifest_valid,
            'folded_native_base_manifest_validation_reason',
                COALESCE(
                    native_tail_fold_manifest_status->>'validation_reason',
                    'native_tail_fold_manifest_status_unavailable'
                ),
            'native_semantic_repair_or_clear_due',
                native_semantic_repair_or_clear_due,
            'native_semantic_debt_log_repair_due',
                native_debt_log_repair_due,
            'native_semantic_direct_apply_candidate',
                native_direct_apply_candidate,
            'native_semantic_direct_apply_mode',
                native_direct_apply_mode,
            'native_semantic_direct_apply_blocker',
                native_direct_apply_blocker,
            'native_semantic_debt_fallback_candidate',
                native_debt_fallback_candidate,
            'native_semantic_debt_fallback_source',
                CASE
                    WHEN native_debt_fallback_candidate
                    THEN 'native_semantic_debt_log_batch_state'
                    ELSE 'none'
                END,
            'current_semantic_materialization_strategy',
                current_semantic_materialization_strategy,
            'target_semantic_materialization_strategy',
                target_semantic_materialization_strategy,
            'next_semantic_materialization_step',
                next_semantic_materialization_step,
            'current_fold_strategy',
                CASE
                    WHEN native_semantic_repair_or_clear_due
                    THEN 'native_semantic_repair_or_clear'
                    WHEN native_debt_log_repair_due
                    THEN 'native_semantic_debt_log_repair'
                    WHEN lightweight_fold_execution_ready
                    THEN 'lightweight_multi_delta_fold'
                    WHEN covered_delta_fold_due OR lexical_rebuild_due
                    THEN 'full_rebuild_fallback'
                    ELSE 'none'
                END,
            'target_fold_strategy',
                CASE
                    WHEN native_semantic_repair_or_clear_due
                    THEN 'native_semantic_repair_or_clear'
                    WHEN native_debt_log_repair_due
                    THEN 'native_semantic_debt_log_repair'
                    WHEN covered_delta_fold_due
                    THEN 'lightweight_multi_delta_fold'
                    WHEN lexical_rebuild_due
                    THEN 'full_rebuild_fallback'
                    ELSE 'none'
                END,
            'lexical_tombstone_delta_query_complete',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{shared_holder_effective,covered_delta_query_complete}'
                    )::boolean,
                    false
                ),
            'foreground_delta_offload_wakeups',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{maintenance,foreground_delta_offload_wakeups}'
                    )::int8,
                    0
                ),
            'foreground_delta_local_builds',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{maintenance,foreground_delta_local_builds}'
                    )::int8,
                    0
                ),
            'pending_maintenance_worker_launches',
                COALESCE(
                    (
                        generation_cache_status
                        #>>'{maintenance,pending_maintenance_worker_launches}'
                    )::int4,
                    0
                ),
            'shared_resident_repair_priority',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{maintenance_priority,shared_resident_repair}'
                    )::boolean,
                    false
                ),
            'native_semantic_repair_or_clear_priority',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{maintenance_priority,native_semantic_repair_or_clear}'
                    )::boolean,
                    false
                ),
            'native_semantic_debt_log_repair_priority',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{maintenance_priority,native_semantic_debt_log_repair}'
                    )::boolean,
                    false
                ),
            'priority_matches_c_worker_comparator',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{maintenance_priority,matches_c_worker_comparator}'
                    )::boolean,
                    false
                ),
            'priority_matches_sql_due_helper',
                COALESCE(
                    (
                        semantic_maintenance_plan
                        #>>'{maintenance_priority,matches_sql_due_helper}'
                    )::boolean,
                    false
                ),
            'semantic_delta_generation_available',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'semantic_delta_generation_available'
                    )::boolean,
                    false
                ),
            'semantic_delta_materialized',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'materialized_generation_exists'
                    )::boolean,
                    false
                ),
            'semantic_delta_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'materialized_generation_current'
                    )::boolean,
                    false
                ),
            'semantic_delta_needs_publish',
                COALESCE(
                    (semantic_delta_status->>'needs_publish')::boolean,
                    false
                ),
            'shared_resident_holder_available',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_resident_holder_available'
                    )::boolean,
                    false
                ),
            'semantic_delta_shared_resident_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_resident_current'
                    )::boolean,
                    false
                ),
            'semantic_delta_shared_resident_publish_due',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_resident_publish_due'
                    )::boolean,
                    false
                ),
            'semantic_delta_query_complete',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_query_semantic_delta_complete'
                    )::boolean,
                    true
                ),
            'semantic_delta_foreground_offload_active',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_query_offloads_semantic_delta'
                    )::boolean,
                    false
                ),
            'semantic_delta_local_fallback_possible',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'fallback_local_build_possible'
                    )::boolean,
                    false
                ),
            'avoids_backend_local_semantic_delta_rebuild',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_avoids_backend_local_semantic_delta_rebuild'
                    )::boolean,
                    true
                ),
            'semantic_bridge_error',
                semantic_delta_error
            )
            || jsonb_build_object(
                'native_semantic_final_c_index_am_tail_fold_attached',
                    COALESCE(
                        (
                            semantic_maintenance_plan
                            #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_attached}'
                        )::boolean,
                        false
                    ),
                'native_semantic_final_c_index_am_tail_fold_blocker',
                    COALESCE(
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,single_call_c_index_am_tail_fold_blocker}',
                        'single_call_c_index_am_tail_fold_not_attached'
                    ),
                'native_semantic_tail_fold_contract_gap',
                    COALESCE(
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,tail_fold_contract_gap}',
                        'single_call_c_index_am_tail_fold_not_attached'
                    ),
                'native_semantic_final_tail_fold_migration_target',
                    COALESCE(
                        semantic_maintenance_plan
                        #>>'{native_semantic_tail_fold,final_tail_fold_migration_target}',
                        'single_c_index_am_base_native_tombstone_fold'
                    )
            )
        ),
        'query_semantics', jsonb_build_object(
            'uses_single_hybrid_query_path', true,
            'text_query_ready', text_query_ready,
            'query_time_encoder_product_path_ready',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'query_time_encoder_product_path_ready'
                    )::boolean,
                    false
                ),
            'sql_query_time_encoder_invocation_attached',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'sql_query_time_encoder_invocation_attached'
                    )::boolean,
                    false
                ),
            'c_spi_query_time_encoder_invocation_attached',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'c_spi_query_time_encoder_invocation_attached'
                    )::boolean,
                    false
                ),
            'c_spi_query_time_encoder_invocation_scope',
                COALESCE(
                    query_encoder_status
                        ->>'c_spi_query_time_encoder_invocation_scope',
                    'ii42_model_encode_text_c_over_sql_encode'
                ),
            'sql_query_time_encoder_failure_accounting_attached',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'sql_query_time_encoder_failure_accounting_attached'
                    )::boolean,
                    false
                ),
            'index_am_query_time_encoder_invocation_attached',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'index_am_query_time_encoder_invocation_attached'
                    )::boolean,
                    false
                ),
            'index_am_query_time_encoder_invocation_blocker',
                COALESCE(
                    query_encoder_status
                        ->>'index_am_query_time_encoder_invocation_blocker',
                    'index_am_query_time_encoder_invocation_not_attached'
                ),
            'index_am_query_time_encoder_failure_accounting_attached',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'index_am_query_time_encoder_failure_accounting_attached'
                    )::boolean,
                    false
                ),
            'index_am_query_time_encoder_failure_accounting_blocker',
                COALESCE(
                    query_encoder_status
                        ->>'index_am_query_time_encoder_failure_accounting_blocker',
                    'index_am_query_time_encoder_failure_accounting_not_attached'
                ),
            'query_time_encoder_contract_gap',
                COALESCE(
                    query_encoder_status->>'query_time_encoder_contract_gap',
                    'index_am_query_time_encoder_not_attached'
                ),
            'product_query_model_holder',
                COALESCE(
                    query_encoder_status->>'product_query_model_holder',
                    'shared_runtime_service'
                ),
            'backend_local_model_session_allowed_for_product_query',
                COALESCE(
                    (
                        query_encoder_status
                        ->>'backend_local_model_session_allowed_for_product_query'
                    )::boolean,
                    false
                ),
            'semantic_pending_rows_are_freshness_debt', true,
            'partial_realtime_hybrid_allowed', false
        ),
        'raw', jsonb_build_object(
            'index_details', details_json,
            'model_options', options,
            'deployment_status', deployment_status,
            'semantic_debt_status', semantic_debt_status,
            'semantic_maintenance_plan', semantic_maintenance_plan,
            'semantic_delta_status', semantic_delta_status,
            'native_posting_writer_plan', native_posting_writer_plan,
            'native_tail_fold_manifest_status',
                native_tail_fold_manifest_status,
            'generation_cache_status', generation_cache_status,
            'overlay_status', overlay_status,
            'runtime_status', runtime_status,
            'scoring_status', scoring_status,
            'query_encoder_status', query_encoder_status
        ),
        'errors', jsonb_build_object(
            'index_details_error', detail_error,
            'model_options_error', options_error,
            'deployment_status_error', deployment_error,
            'query_encoder_error', query_encoder_error,
            'semantic_debt_error', semantic_debt_error,
            'overlay_error', overlay_error,
            'semantic_delta_error', semantic_delta_error,
            'native_posting_writer_error', native_posting_writer_error,
            'native_tail_fold_manifest_error',
                native_tail_fold_manifest_error,
            'generation_cache_error', generation_cache_error
        )
    )
    || jsonb_build_object(
        'native_semantic_lifecycle', jsonb_build_object(
            'present',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_delta_present'
                    )::boolean,
                    false
                ),
            'page_valid',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_page_valid'
                    )::boolean,
                    false
                ),
            'bundle_valid',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_bundle_valid'
                    )::boolean,
                    false
                ),
            'payload_checksum_valid',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_payload_checksum_valid'
                    )::boolean,
                    false
                ),
            'payload_valid',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_payload_valid'
                    )::boolean,
                    false
                ),
            'query_eligible',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_delta_query_eligible'
                    )::boolean,
                    false
                ),
            'repair_due',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_delta_repair_due'
                    )::boolean,
                    false
                ),
            'clear_due',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_delta_clear_due'
                    )::boolean,
                    false
                ),
            'generation_table_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'generation_table_materialized_current'
                    )::boolean,
                    false
                ),
            'generation_table_payload_valid',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'generation_table_payload_valid'
                    )::boolean,
                    false
                ),
            'materialized_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'materialized_generation_current'
                    )::boolean,
                    false
                ),
            'native_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_materialized_current'
                    )::boolean,
                    false
                ),
            'query_source',
                semantic_delta_status->>'foreground_semantic_delta_query_source',
            'uses_native_query',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_uses_native_semantic_delta'
                    )::boolean,
                    false
                ),
            'query_complete',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_query_semantic_delta_complete'
                    )::boolean,
                    true
                ),
            'foreground_offload_active',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_query_offloads_semantic_delta'
                    )::boolean,
                    false
                ),
            'avoids_backend_local_rebuild',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'foreground_avoids_backend_local_semantic_delta_rebuild'
                    )::boolean,
                    true
                ),
            'shared_preload_resident',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_preload_resident'
                    )::boolean,
                    false
                ),
            'shared_resident_available',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_resident_holder_available'
                    )::boolean,
                    false
                ),
            'shared_resident_current',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_resident_current'
                    )::boolean,
                    false
                ),
            'shared_resident_publish_due',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'shared_resident_publish_due'
                    )::boolean,
                    false
                ),
            'hot_fallback_allowed',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'allow_native_semantic_hot_fallback'
                    )::boolean,
                    false
                ),
            'repair_or_clear_due',
                COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_delta_repair_due'
                    )::boolean,
                    false
                )
                OR COALESCE(
                    (
                        semantic_delta_status
                        ->>'native_semantic_delta_clear_due'
                    )::boolean,
                    false
                )
        )
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_maintenance_status(regclass) IS
$ii42_comment$
Return A200f mutable BM25+SAE maintenance status for an ii42 index. The current
implementation combines existing lexical debt, model deployment readiness, SQL
overlay prototype availability, optional semantic-debt ledger counters, and
worker-facing semantic debt processing with a threshold and hardening plan while
A200g native semantic pages are still being wired into query/fold paths. A200f
also exposes the configured DML debt bridge and retired-generation compaction
finalizer.
$ii42_comment$;

CREATE FUNCTION ii42_model_deployment_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    index_status jsonb;
    runtime_status jsonb;
    scoring_status jsonb;
    status_error text;
    generation_ready boolean := false;
    scoring_ready boolean := false;
    runtime_ready boolean := false;
BEGIN
    BEGIN
        index_status := ii42_model_index_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := SQLERRM;
    END;

    BEGIN
        runtime_status := ii42_model_runtime_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := COALESCE(status_error, SQLERRM);
    END;

    BEGIN
        scoring_status := ii42_model_scoring_status(index_name);
    EXCEPTION WHEN others THEN
        status_error := COALESCE(status_error, SQLERRM);
    END;

    generation_ready := COALESCE(
        (index_status->>'generation_exists')::boolean,
        false
    ) AND COALESCE(
        (index_status->>'is_compatible')::boolean,
        false
    );
    scoring_ready := COALESCE(
        (scoring_status->>'is_supported')::boolean,
        false
    ) AND COALESCE(
        (scoring_status->>'is_manifest_compatible')::boolean,
        false
    ) AND COALESCE(
        (scoring_status->>'is_artifact_compatible')::boolean,
        false
    );
    runtime_ready := COALESCE(
        (runtime_status->>'is_runtime_compatible')::boolean,
        false
    ) AND COALESCE(
        (runtime_status#>>'{runtime,can_execute_in_this_build}')::boolean,
        false
    );

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'generation_ready', generation_ready,
        'scoring_ready', scoring_ready,
        'runtime_ready', runtime_ready,
        'atom_query_ready', generation_ready AND scoring_ready,
        'text_query_ready', generation_ready AND scoring_ready
            AND runtime_ready,
        'dense_runtime_dependency', false,
        'index_status', index_status,
        'runtime_status', runtime_status,
        'scoring_status', scoring_status,
        'status_error', status_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_deployment_status(regclass) IS
'Summarize model-backed ii42 index readiness for atom and text query paths.';

CREATE FUNCTION ii42_model_runtime_options(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    import_plan jsonb;
    manifest jsonb;
    manifest_atom_space text;
    manifest_scoring_profile text;
    runtime text;
BEGIN
    options := ii42_index_model_options(index_name);

    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            options->>'access_method';
    END IF;
    IF NULLIF(options->>'model', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing model option',
            index_name;
    END IF;
    IF NULLIF(options->>'model_path', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing model_path option',
            index_name;
    END IF;
    IF NULLIF(options->>'atom_space', '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % is missing atom_space option',
            index_name;
    END IF;
    IF NULLIF(options->>'scoring_profile', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing scoring_profile option',
            index_name;
    END IF;

    import_plan := ii42_model_import_plan(options->>'model_path');
    manifest := import_plan->'manifest';
    IF manifest->>'model_id' <> options->>'model' THEN
        RAISE EXCEPTION
            'ii42 model manifest mismatch: index expects %, manifest has %',
            options->>'model',
            manifest->>'model_id';
    END IF;

    manifest_atom_space := manifest#>>'{index_compatibility,atom_space}';
    manifest_scoring_profile := COALESCE(
        manifest#>>'{index_compatibility,scoring}',
        manifest#>>'{index_compatibility,scoring_profile}'
    );

    IF manifest_atom_space <> options->>'atom_space' THEN
        RAISE EXCEPTION
            'ii42 model manifest atom_space mismatch: index expects %, manifest has %',
            options->>'atom_space',
            manifest_atom_space;
    END IF;
    IF manifest_scoring_profile <> options->>'scoring_profile' THEN
        RAISE EXCEPTION
            'ii42 model manifest scoring_profile mismatch: index expects %, manifest has %',
            options->>'scoring_profile',
            manifest_scoring_profile;
    END IF;

    runtime := import_plan->>'runtime';

    RETURN jsonb_build_object(
        'index', options,
        'manifest', manifest,
        'model_id', manifest->>'model_id',
        'model_path', options->>'model_path',
        'runtime', runtime,
        'runtime_abi', import_plan->>'runtime_abi',
        'model_format', import_plan->>'model_format',
        'runtime_provider', import_plan->>'runtime_provider',
        'runtime_service', import_plan->'runtime_service',
        'runtime_address', import_plan->>'runtime_address',
        'runtime_address_type', import_plan->>'runtime_address_type',
        'runtime_parameters', import_plan->'runtime_parameters',
        'runtime_io', import_plan->'runtime_io',
        'runtime_output', import_plan->'runtime_output',
        'loader_status',
            CASE
                WHEN runtime = 'onnxruntime'
                    THEN ii42_runtime_loader_status()
                ELSE NULL
            END,
        'atom_space', manifest_atom_space,
        'scoring_profile', manifest_scoring_profile,
        'can_execute_in_this_build',
            (import_plan->>'runtime_error') IS NULL,
        'runtime_error', import_plan->>'runtime_error',
        'import_plan', import_plan - 'manifest'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_runtime_options(regclass) IS
'Validate and describe the runtime manifest attached to an ii42 model-backed index.';

CREATE FUNCTION ii42_model_runtime_decode_contract(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    runtime_options jsonb;
    tokenizer_artifact jsonb;
    tokenizer_error text;
    runtime_name text;
    max_batch_size int4;
    max_atoms int4;
BEGIN
    runtime_options := ii42_model_runtime_options(index_name);
    runtime_name := runtime_options->>'runtime';
    max_batch_size := COALESCE(
        NULLIF(
            runtime_options#>>'{runtime_parameters,max_batch_size}',
            ''
        )::int4,
        1
    );
    max_atoms := COALESCE(
        NULLIF(runtime_options#>>'{runtime_output,max_atoms}', '')::int4,
        NULLIF(runtime_options#>>'{manifest,query_active_default}', '')::int4,
        NULLIF(runtime_options#>>'{manifest,query_active}', '')::int4,
        0
    );

    BEGIN
        tokenizer_artifact := ii42_model_artifact_json(
            runtime_options->>'model_path',
            'tokenizer'
        );
    EXCEPTION WHEN others THEN
        tokenizer_error := SQLERRM;
    END;

    RETURN jsonb_build_object(
        'api_version', 'A172b',
        'index_name', index_name::text,
        'model_id', runtime_options->>'model_id',
        'runtime', runtime_name,
        'runtime_abi', runtime_options->>'runtime_abi',
        'model_format', runtime_options->>'model_format',
        'runtime_io', runtime_options->'runtime_io',
        'runtime_output', runtime_options->'runtime_output',
        'tokenizer', jsonb_build_object(
            'artifact_declared',
                runtime_options#>'{manifest,artifacts,tokenizer}' IS NOT NULL,
            'artifact_loaded', tokenizer_artifact IS NOT NULL,
            'artifact_error', tokenizer_error,
            'config', tokenizer_artifact,
            'supported_builtin_types', jsonb_build_array(
                'ii42_token_hash_v1',
                'ii42_fixture_tokenizer'
            ),
            'production_tokenizer_required', runtime_name <> 'mock'
        ),
        'normalization', COALESCE(
            tokenizer_artifact->'normalization',
            jsonb_build_object('type', 'artifact-defined')
        ),
        'limits', jsonb_build_object(
            'max_batch_size', GREATEST(max_batch_size, 1),
            'max_atoms', max_atoms,
            'query_active_default', COALESCE(
                NULLIF(
                    runtime_options#>>'{manifest,query_active_default}',
                    ''
                )::int4,
                NULLIF(runtime_options#>>'{manifest,query_active}', '')::int4
            ),
            'doc_active_default', COALESCE(
                NULLIF(
                    runtime_options#>>'{manifest,doc_active_default}',
                    ''
                )::int4,
                NULLIF(runtime_options#>>'{manifest,doc_active}', '')::int4
            )
        ),
        'decoder', jsonb_build_object(
            'atom_id_dtype',
                runtime_options#>>'{runtime_output,atom_id_dtype}',
            'atom_weight_dtype',
                runtime_options#>>'{runtime_output,atom_weight_dtype}',
            'output_shape', 'atom_ids/atom_weights arrays',
            'validates_non_empty_arrays', true
        ),
        'can_execute_in_this_build',
            COALESCE(
                (runtime_options->>'can_execute_in_this_build')::boolean,
                false
            ),
        'model_agnostic_runtime_boundary',
            'ii42_model_encode_text(regclass,text)'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_runtime_decode_contract(regclass) IS
'Return the A172b model-agnostic tokenizer/output/batch decode contract for an II-42 model-backed index.';

CREATE FUNCTION ii42_model_runtime_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    runtime_options jsonb;
    runtime_error text;
BEGIN
    BEGIN
        runtime_options := ii42_model_runtime_options(index_name);
    EXCEPTION WHEN others THEN
        runtime_error := SQLERRM;
    END;

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'is_runtime_compatible', runtime_options IS NOT NULL,
        'runtime_error', runtime_error,
        'runtime_name', runtime_options->>'runtime',
        'loader_status', runtime_options->'loader_status',
        'decode_contract',
            CASE
                WHEN runtime_options IS NULL THEN NULL
                ELSE ii42_model_runtime_decode_contract(index_name)
            END,
        'runtime', runtime_options
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_runtime_status(regclass) IS
'Inspect model runtime compatibility without throwing on failures.';

CREATE FUNCTION ii42_model_query_atoms(
    index_name regclass,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    config jsonb;
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 model query k must be positive';
    END IF;
    IF query_atoms IS NULL OR query_weights IS NULL THEN
        RAISE EXCEPTION
            'ii42 model query atoms and weights must not be null';
    END IF;
    IF cardinality(query_atoms) = 0 THEN
        RAISE EXCEPTION 'ii42 model query must contain at least one atom';
    END IF;
    IF cardinality(query_atoms) <> cardinality(query_weights) THEN
        RAISE EXCEPTION
            'ii42 model query atom/weight length mismatch: % atoms, % weights',
            cardinality(query_atoms),
            cardinality(query_weights);
    END IF;
    IF EXISTS (SELECT 1 FROM unnest(query_atoms) AS atom WHERE atom IS NULL) THEN
        RAISE EXCEPTION 'ii42 model query atoms must not contain nulls';
    END IF;
    IF EXISTS (
        SELECT 1
        FROM unnest(query_weights) AS weight
        WHERE weight IS NULL
    ) THEN
        RAISE EXCEPTION 'ii42 model query weights must not contain nulls';
    END IF;

    config := ii42_model_generation_options(index_name);

    RETURN QUERY
    SELECT
        q.rank,
        q.ctid,
        q.doc_ord,
        q.score,
        q.selected_terms,
        q.candidate_docs,
        q.scored_docs,
        q.generator_entry_visits,
        q.generator_decoded_postings,
        q.candidate_postings,
        q.rerank_binary_steps,
        q.rerank_slice_hits,
        q.rerank_score_terms,
        q.rerank_doc_terms,
        q.memory_bytes
    FROM ii42_evidence_atom_query_by_id(
        (config->>'generation_table')::regclass,
        config->>'generation_id',
        query_atoms,
        query_weights,
        k,
        doc_tids
    ) AS q;
END;
$$;

COMMENT ON FUNCTION ii42_model_query_atoms(
    regclass,
    int4[],
    real[],
    int4,
    tid[]
) IS
'A160 read-only atom-query helper. It resolves generation metadata from an ii42 index and queries a precomputed evidence-atom generation.';

CREATE FUNCTION ii42_model_mutable_query_atoms(
    index_name regclass,
    overlay_table regclass,
    input_query_atoms int4[],
    input_query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL,
    allow_local_semantic_delta_fallback boolean DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    doc_key text,
    score float8,
    source_kind text,
    from_base boolean,
    from_delta boolean,
    base_score float8,
    delta_score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    candidate_postings int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    config jsonb;
    generation_table regclass;
    generation_id text;
    query_limit int4;
    overlay_delta_rows int8 := 0;
    overlay_tombstone_rows int8 := 0;
    delta_rows int8 := 0;
    delta_generation_id text;
    delta_generation bytea;
    delta_metadata jsonb;
    overlay_signature jsonb;
    use_materialized_delta boolean := false;
    use_native_materialized_delta boolean := false;
    use_local_delta_fallback boolean := true;
    shared_preload_resident boolean := false;
    shared_resident_holder_available boolean := false;
    materialized_delta_shared_resident boolean := false;
    allow_native_semantic_hot_fallback boolean := false;
    load_delta_docs boolean := false;
    native_delta_status text;
    native_delta_validation text;
    native_delta_metadata jsonb := '{}'::jsonb;
    native_delta_valid boolean := false;
    native_delta_page_valid boolean := false;
    native_delta_payload_validation text;
    native_delta_payload_checksum_valid boolean := false;
    native_delta_bytes bytea;
    native_delta_payload bytea;
    generation_table_delta_current boolean := false;
    generation_table_payload_validation text;
    generation_table_payload_valid boolean := false;
    generation_table_payload_error text;
    native_delta_current boolean := false;
    native_doc_map jsonb := '[]'::jsonb;
    native_doc_map_records int4 := 0;
    native_doc_map_ready boolean := false;
    native_tombstones jsonb := '[]'::jsonb;
    native_tombstone_records int4 := 0;
    native_tombstones_ready boolean := false;
    native_tombstone_status text;
    native_tombstone_validation text;
    native_tombstone_segment_present boolean := false;
    native_tombstone_segment_valid boolean := false;
    native_tombstone_bytes bytea;
    native_tombstone_source text := 'metadata';
    native_direct_delta_current boolean := false;
    effective_delta_rows int8 := 0;
    base_doc_ids_authoritative boolean := false;
    consistency_policy text := 'realtime';
    semantic_debt_table regclass;
    semantic_debt_status jsonb;
    semantic_pending_rows int8 := 0;
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 mutable model query k must be positive';
    END IF;
    IF input_query_atoms IS NULL OR input_query_weights IS NULL THEN
        RAISE EXCEPTION
            'ii42 mutable model query atoms and weights must not be null';
    END IF;
    IF cardinality(input_query_atoms) = 0 THEN
        RAISE EXCEPTION
            'ii42 mutable model query must contain at least one atom';
    END IF;
    IF cardinality(input_query_atoms) <> cardinality(input_query_weights) THEN
        RAISE EXCEPTION
            'ii42 mutable model query atom/weight length mismatch: % atoms, % weights',
            cardinality(input_query_atoms),
            cardinality(input_query_weights);
    END IF;

    config := ii42_model_generation_options(index_name);
    generation_table := (config->>'generation_table')::regclass;
    generation_id := config->>'generation_id';
    base_doc_ids_authoritative := COALESCE(
        (
            config
            #>>'{generation_metadata,folded_native_semantic_tail}'
        )::boolean,
        false
    );
    allow_native_semantic_hot_fallback := COALESCE(
        (config#>>'{index,allow_native_semantic_hot_fallback}')::boolean,
        false
    );
    consistency_policy := COALESCE(
        config#>>'{index,consistency}',
        'realtime'
    );
    IF NULLIF(config#>>'{index,semantic_debt_table}', '') IS NOT NULL THEN
        BEGIN
            semantic_debt_table :=
                (config#>>'{index,semantic_debt_table}')::regclass;
            semantic_debt_status := ii42_model_semantic_debt_status(
                semantic_debt_table,
                index_name
            );
            semantic_pending_rows := COALESCE(
                (semantic_debt_status->>'pending_total_tuples')::int8,
                0
            );
        EXCEPTION WHEN others THEN
            IF consistency_policy = 'realtime' THEN
                RAISE EXCEPTION
                    'ii42 realtime model query cannot verify semantic debt state for %',
                    index_name
                    USING DETAIL = SQLERRM;
            END IF;
            semantic_pending_rows := 0;
        END;
    END IF;
    IF consistency_policy = 'realtime' AND semantic_pending_rows > 0 THEN
        RAISE EXCEPTION
            'ii42 realtime model query requires current semantic materialization for %',
            index_name
            USING DETAIL = format(
                'pending_semantic_rows=%s, overlay_delta_rows=unknown, '
                || 'materialized_delta_available=false',
                semantic_pending_rows
            ),
            HINT =
                'Use consistency=eventual for base-plus-worker-wakeup reads, '
                || 'or run semantic maintenance before realtime model queries.';
    END IF;
    query_limit := GREATEST(k * 4, k + 16);

    EXECUTE format(
        'SELECT '
        || 'count(*) FILTER (WHERE operation = ''delta'') AS delta_rows, '
        || 'count(*) FILTER (WHERE operation = ''tombstone'') '
        || 'AS tombstone_rows '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2',
        overlay_table
    )
    INTO overlay_delta_rows, overlay_tombstone_rows
    USING index_name::oid, generation_id;
    overlay_delta_rows := COALESCE(overlay_delta_rows, 0);
    overlay_tombstone_rows := COALESCE(overlay_tombstone_rows, 0);

    DROP TABLE IF EXISTS pg_temp.ii42_mutable_tombstones;
    CREATE TEMP TABLE ii42_mutable_tombstones (
        doc_key text,
        heap_tid tid,
        base_doc_ord int4
    ) ON COMMIT DROP;

    IF overlay_tombstone_rows > 0 THEN
        EXECUTE format(
            'INSERT INTO pg_temp.ii42_mutable_tombstones ('
            || 'doc_key, heap_tid, base_doc_ord'
            || ') SELECT doc_key, heap_tid, base_doc_ord '
            || 'FROM %s '
            || 'WHERE index_oid = $1 '
            || 'AND generation_id = $2 '
            || 'AND operation = ''tombstone''',
            overlay_table
        )
        USING index_name::oid, generation_id;
    END IF;

    delta_generation_id :=
        ii42_model_mutable_semantic_delta_generation_id(index_name);
    EXECUTE format(
        'SELECT metadata, generation FROM %s WHERE generation_id = $1',
        generation_table
    )
    INTO delta_metadata, delta_generation
    USING delta_generation_id;

    native_delta_status := ii42_index_native_semantic_delta_status(index_name);
    IF native_delta_status LIKE '%present=true%' THEN
        native_delta_validation :=
            ii42_index_native_semantic_delta_validate(index_name);
        native_delta_page_valid := native_delta_validation LIKE '%valid=true%';
        native_delta_valid := native_delta_page_valid;
        IF native_delta_page_valid THEN
            BEGIN
                native_delta_bytes := ii42_index_native_semantic_delta_load(
                    index_name
                );
                native_delta_metadata := ii42_native_semantic_delta_metadata(
                    native_delta_bytes
                );
                native_delta_payload := ii42_native_semantic_delta_payload(
                    native_delta_bytes
                );
                native_delta_payload_validation :=
                    ii42_evidence_atom_validate(native_delta_payload);
                native_delta_payload_checksum_valid :=
                    (native_delta_metadata->>'native_payload_sha256')
                        IS NOT NULL
                    AND (native_delta_metadata->>'native_payload_sha256') =
                        ii42_bytea_sha256(native_delta_payload);
                native_doc_map :=
                    COALESCE(
                        native_delta_metadata->'native_doc_map',
                        '[]'::jsonb
                    );
                IF jsonb_typeof(native_doc_map) = 'array' THEN
                    native_doc_map_records :=
                        jsonb_array_length(native_doc_map);
                    native_doc_map_ready :=
                        COALESCE(
                            native_delta_metadata->>'native_doc_map_format',
                            ''
                        ) = 'A210.doc_ord_doc_key_heap_tid_v1'
                        AND (
                            native_doc_map_records > 0
                            OR COALESCE(
                                (
                                    native_delta_metadata
                                    ->>'native_tombstone_only_tail'
                                )::boolean,
                                false
                            )
                        );
                ELSE
                    native_doc_map := '[]'::jsonb;
                    native_doc_map_records := 0;
                    native_doc_map_ready := false;
                END IF;
                native_tombstone_status :=
                    ii42_index_native_semantic_tombstone_status(index_name);
                native_tombstone_validation :=
                    ii42_index_native_semantic_tombstone_validate(index_name);
                native_tombstone_segment_present :=
                    native_tombstone_status LIKE '%present=true%';
                native_tombstone_segment_valid :=
                    native_tombstone_validation LIKE '%valid=true%';
                IF native_tombstone_segment_present THEN
                    native_tombstone_source := 'native_tombstone_pages';
                    native_tombstones_ready := false;
                    IF native_tombstone_segment_valid THEN
                        BEGIN
                            native_tombstone_bytes :=
                                ii42_index_native_semantic_tombstone_load(
                                    index_name
                                );
                            native_tombstones :=
                                convert_from(
                                    native_tombstone_bytes,
                                    'UTF8'
                                )::jsonb;
                            native_tombstones_ready :=
                                jsonb_typeof(native_tombstones) = 'array';
                        EXCEPTION WHEN others THEN
                            native_tombstones := '[]'::jsonb;
                            native_tombstones_ready := false;
                        END;
                    END IF;
                ELSE
                    native_tombstone_source := 'metadata';
                    native_tombstones :=
                        COALESCE(
                            native_delta_metadata->'native_tombstones',
                            '[]'::jsonb
                        );
                    IF jsonb_typeof(native_tombstones) = 'array' THEN
                        native_tombstone_records :=
                            jsonb_array_length(native_tombstones);
                        native_tombstones_ready :=
                            native_tombstone_records = 0
                            OR COALESCE(
                                native_delta_metadata->>'native_tombstone_format',
                                ''
                            ) = 'A210.doc_key_heap_tid_base_doc_ord_v1';
                    ELSE
                        native_tombstones := '[]'::jsonb;
                        native_tombstone_records := 0;
                        native_tombstones_ready := false;
                    END IF;
                END IF;
                IF native_tombstones_ready
                    AND jsonb_typeof(native_tombstones) = 'array' THEN
                    native_tombstone_records :=
                        jsonb_array_length(native_tombstones);
                ELSE
                    native_tombstone_records := 0;
                END IF;
                native_delta_valid :=
                    native_delta_valid
                    AND native_delta_payload_validation LIKE '%valid=true%'
                    AND native_delta_payload_checksum_valid
                    AND native_tombstones_ready;
            EXCEPTION WHEN others THEN
                native_delta_valid := false;
                native_delta_metadata := '{}'::jsonb;
            END;
        END IF;
    END IF;
    IF delta_metadata IS NOT NULL THEN
        BEGIN
            generation_table_payload_validation :=
                ii42_evidence_atom_validate(delta_generation);
            generation_table_payload_valid :=
                generation_table_payload_validation LIKE '%valid=true%';
        EXCEPTION WHEN others THEN
            generation_table_payload_validation := NULL;
            generation_table_payload_valid := false;
            generation_table_payload_error := SQLERRM;
        END;
    END IF;

    IF overlay_delta_rows > 0
        AND (
            delta_metadata IS NOT NULL
            OR COALESCE(native_delta_metadata->>'role', '') = 'semantic_delta'
        ) THEN
        /*
         * The full overlay signature serializes atom arrays. Keep it off the
         * common unpublished/shared-holder-miss path; only verify it when a
         * materialized delta row or native bundle could actually be queried.
         */
        overlay_signature := ii42_model_mutable_overlay_signature(
            overlay_table,
            index_name
        );
    END IF;

    generation_table_delta_current :=
        overlay_delta_rows > 0
        AND generation_table_payload_valid
        AND COALESCE(delta_metadata->>'role' = 'semantic_delta', false)
        AND COALESCE(
            delta_metadata->>'base_generation_id' = generation_id,
            false
        )
        AND COALESCE(delta_metadata->'overlay_signature' = overlay_signature,
            false);
    native_direct_delta_current :=
        native_delta_valid
        AND COALESCE(native_delta_metadata->>'role' = 'semantic_delta', false)
        AND COALESCE(
            native_delta_metadata->>'base_generation_id' = generation_id,
            false
        )
        AND native_doc_map_ready
        AND COALESCE(
            native_delta_metadata->>'materialization_source',
            ''
        ) IN (
            'native_semantic_ingestion_payload_plan',
            'native_semantic_ingestion_encoded_records'
        );
    native_delta_current :=
        native_delta_valid
        AND COALESCE(native_delta_metadata->>'role' = 'semantic_delta', false)
        AND COALESCE(
            native_delta_metadata->>'base_generation_id' = generation_id,
            false
        )
        AND (
            native_direct_delta_current
            OR (
                overlay_delta_rows > 0
                AND COALESCE(
                    native_delta_metadata->'overlay_signature'
                        = overlay_signature,
                    false
                )
            )
        );
    IF native_delta_current
        AND native_tombstones_ready
        AND native_tombstone_records > 0 THEN
        INSERT INTO pg_temp.ii42_mutable_tombstones (
            doc_key,
            heap_tid,
            base_doc_ord
        )
        SELECT
            entry.value->>'doc_key',
            NULLIF(entry.value->>'heap_tid', '')::tid,
            NULLIF(entry.value->>'base_doc_ord', '')::int4
        FROM jsonb_array_elements(native_tombstones) AS entry(value)
        WHERE NULLIF(entry.value->>'doc_key', '') IS NOT NULL;
    END IF;
    use_materialized_delta :=
        generation_table_delta_current OR native_delta_current;
    shared_preload_resident := ii42_index_shared_preload_resident(index_name);
    shared_resident_holder_available := ii42_sae_shared_resident_available();
    IF allow_local_semantic_delta_fallback IS NULL THEN
        use_local_delta_fallback :=
            NOT shared_preload_resident;
    ELSE
        use_local_delta_fallback := allow_local_semantic_delta_fallback;
    END IF;

    IF use_materialized_delta
        AND NOT use_local_delta_fallback
        AND shared_resident_holder_available
        AND generation_table_delta_current THEN
        materialized_delta_shared_resident :=
            ii42_sae_generation_shared_resident(
                generation_table,
                delta_generation_id,
                'evidence_atom'
            );
    END IF;
    IF use_materialized_delta THEN
        use_native_materialized_delta :=
            native_delta_current
            AND (
                use_local_delta_fallback
                OR NOT shared_preload_resident
                OR NOT shared_resident_holder_available
                OR NOT generation_table_delta_current
                OR (
                    allow_native_semantic_hot_fallback
                    AND NOT materialized_delta_shared_resident
                )
            );
    END IF;
    IF use_materialized_delta
        AND NOT use_local_delta_fallback
        AND NOT materialized_delta_shared_resident
        AND NOT use_native_materialized_delta THEN
        use_materialized_delta := false;
    END IF;
    IF consistency_policy = 'realtime'
        AND (
            semantic_pending_rows > 0
            OR (
                overlay_delta_rows > 0
                AND NOT use_materialized_delta
            )
        ) THEN
        RAISE EXCEPTION
            'ii42 realtime model query requires current semantic materialization for %',
            index_name
            USING DETAIL = format(
                'pending_semantic_rows=%s, overlay_delta_rows=%s, '
                || 'materialized_delta_available=%s',
                semantic_pending_rows,
                overlay_delta_rows,
                use_materialized_delta
            ),
            HINT =
                'Use consistency=eventual for base-plus-worker-wakeup reads, '
                || 'or run semantic maintenance before realtime model queries.';
    END IF;

    load_delta_docs := overlay_delta_rows > 0
        AND use_local_delta_fallback
        AND NOT use_materialized_delta;
    IF load_delta_docs THEN
        DROP TABLE IF EXISTS pg_temp.ii42_mutable_delta_docs;
        CREATE TEMP TABLE ii42_mutable_delta_docs (
            doc_key text PRIMARY KEY,
            heap_tid tid,
            delta_doc_ord int4 NOT NULL,
            atom_ids int4[] NOT NULL,
            atom_weights real[] NOT NULL,
            atom_sources int2[] NOT NULL
        ) ON COMMIT DROP;

        EXECUTE format(
            'INSERT INTO pg_temp.ii42_mutable_delta_docs ('
            || 'doc_key, heap_tid, delta_doc_ord, atom_ids, atom_weights, '
            || 'atom_sources'
            || ') '
            || 'SELECT doc_key, heap_tid, '
            || '(row_number() OVER (ORDER BY doc_key) - 1)::int4, '
            || 'atom_ids, atom_weights, '
            || 'COALESCE('
            || 'atom_sources, '
            || 'array_fill(0::int2, ARRAY[cardinality(atom_ids)])'
            || ') '
            || 'FROM %s AS delta '
            || 'WHERE index_oid = $1 '
            || 'AND generation_id = $2 '
            || 'AND operation = ''delta'' '
            || 'AND atom_ids IS NOT NULL '
            || 'AND atom_weights IS NOT NULL '
            || 'AND NOT EXISTS ('
            || 'SELECT 1 FROM pg_temp.ii42_mutable_tombstones AS tomb '
            || 'WHERE tomb.doc_key = delta.doc_key)',
            overlay_table
        )
        USING index_name::oid, generation_id;
        GET DIAGNOSTICS delta_rows = ROW_COUNT;
    ELSE
        delta_rows := CASE
            WHEN native_direct_delta_current THEN native_doc_map_records
            ELSE overlay_delta_rows
        END;
    END IF;

    effective_delta_rows := delta_rows;

    IF effective_delta_rows > 0 THEN
        DROP TABLE IF EXISTS pg_temp.ii42_mutable_delta_hits;
        CREATE TEMP TABLE ii42_mutable_delta_hits (
            hit_ctid tid,
            doc_ord int4,
            doc_key text,
            score float8,
            selected_terms int4,
            candidate_docs int4,
            scored_docs int4,
            candidate_postings int8,
            rerank_doc_terms int8,
            memory_bytes int8
        ) ON COMMIT DROP;

        IF use_materialized_delta THEN
            /*
             * Shared/materialized delta queries should not copy full atom
             * arrays into backend temp storage. The shared generation already
             * owns scoring. A200g can also source the same compact bytes from
             * native index pages when doing so does not violate shared-holder
             * eventual policy; the backend only maps returned doc ordinals
             * back to heap identity for the final merge.
             */
            DROP TABLE IF EXISTS pg_temp.ii42_mutable_delta_map;
            CREATE TEMP TABLE ii42_mutable_delta_map (
                delta_doc_ord int4 PRIMARY KEY,
                doc_key text NOT NULL,
                heap_tid tid
            ) ON COMMIT DROP;

            IF native_direct_delta_current THEN
                INSERT INTO pg_temp.ii42_mutable_delta_map (
                    delta_doc_ord,
                    doc_key,
                    heap_tid
                )
                SELECT
                    (entry.value->>'doc_ord')::int4,
                    entry.value->>'doc_key',
                    NULLIF(entry.value->>'heap_tid', '')::tid
                FROM jsonb_array_elements(native_doc_map) AS entry(value)
                WHERE entry.value ? 'doc_ord'
                    AND NULLIF(entry.value->>'doc_key', '') IS NOT NULL;
            ELSE
                EXECUTE format(
                    'INSERT INTO pg_temp.ii42_mutable_delta_map ('
                    || 'delta_doc_ord, doc_key, heap_tid'
                    || ') '
                    || 'SELECT '
                    || '(row_number() OVER (ORDER BY doc_key) - 1)::int4, '
                    || 'doc_key, heap_tid '
                    || 'FROM %s AS delta '
                    || 'WHERE index_oid = $1 '
                    || 'AND generation_id = $2 '
                    || 'AND operation = ''delta'' '
                    || 'AND atom_ids IS NOT NULL '
                    || 'AND atom_weights IS NOT NULL '
                    || 'AND NOT EXISTS ('
                    || 'SELECT 1 '
                    || 'FROM pg_temp.ii42_mutable_tombstones AS tomb '
                    || 'WHERE tomb.doc_key = delta.doc_key)',
                    overlay_table
                )
                USING index_name::oid, generation_id;
            END IF;

            IF use_native_materialized_delta THEN
                INSERT INTO pg_temp.ii42_mutable_delta_hits (
                    hit_ctid,
                    doc_ord,
                    doc_key,
                    score,
                    selected_terms,
                    candidate_docs,
                    scored_docs,
                    candidate_postings,
                    rerank_doc_terms,
                    memory_bytes
                )
                SELECT
                    m.heap_tid AS ctid,
                    d.doc_ord,
                    m.doc_key,
                    d.score,
                    d.selected_terms,
                    d.candidate_docs,
                    d.scored_docs,
                    d.candidate_postings,
                    d.rerank_doc_terms,
                    d.memory_bytes
                FROM ii42_evidence_atom_query(
                    native_delta_payload,
                    input_query_atoms,
                    input_query_weights,
                    query_limit,
                    NULL
                ) AS d
                JOIN pg_temp.ii42_mutable_delta_map AS m
                    ON m.delta_doc_ord = d.doc_ord;
            ELSE
                INSERT INTO pg_temp.ii42_mutable_delta_hits (
                    hit_ctid,
                    doc_ord,
                    doc_key,
                    score,
                    selected_terms,
                    candidate_docs,
                    scored_docs,
                    candidate_postings,
                    rerank_doc_terms,
                    memory_bytes
                )
                SELECT
                    m.heap_tid AS ctid,
                    d.doc_ord,
                    m.doc_key,
                    d.score,
                    d.selected_terms,
                    d.candidate_docs,
                    d.scored_docs,
                    d.candidate_postings,
                    d.rerank_doc_terms,
                    d.memory_bytes
                FROM ii42_evidence_atom_query_by_id(
                    generation_table,
                    delta_generation_id,
                    input_query_atoms,
                    input_query_weights,
                    query_limit,
                    NULL
                ) AS d
                JOIN pg_temp.ii42_mutable_delta_map AS m
                    ON m.delta_doc_ord = d.doc_ord;
            END IF;
        ELSIF use_local_delta_fallback THEN
            /*
             * Keep the foreground query correct with a local fallback, but
             * make it a shared-holder touch too: background maintenance can
             * publish the reusable semantic delta generation for the next
             * backend instead of letting every pooled backend rebuild this
             * temporary payload independently.
             */
            PERFORM ii42_index_touch_maintenance();

            delta_generation := ii42_evidence_atom_build_compact_generation_from_table(
                'pg_temp.ii42_mutable_delta_docs'::regclass,
                'doc_key'::name,
                'atom_ids'::name,
                'atom_weights'::name,
                query_limit,
                'atom_sources'::name
            );

            INSERT INTO pg_temp.ii42_mutable_delta_hits (
                hit_ctid,
                doc_ord,
                doc_key,
                score,
                selected_terms,
                candidate_docs,
                scored_docs,
                candidate_postings,
                rerank_doc_terms,
                memory_bytes
            )
            SELECT
                m.heap_tid AS ctid,
                d.doc_ord,
                m.doc_key,
                d.score,
                d.selected_terms,
                d.candidate_docs,
                d.scored_docs,
                d.candidate_postings,
                d.rerank_doc_terms,
                d.memory_bytes
            FROM ii42_evidence_atom_query(
                delta_generation,
                input_query_atoms,
                input_query_weights,
                query_limit
            ) AS d
            JOIN pg_temp.ii42_mutable_delta_docs AS m
                ON m.delta_doc_ord = d.doc_ord;
        ELSE
            /*
             * Shared-holder production mode: avoid foreground backend-local
             * semantic delta rebuilds. The current statement remains a valid
             * eventual read over base+tombstone state, and the worker is woken
             * to publish a reusable semantic delta for later pooled backends.
             */
            PERFORM ii42_index_touch_maintenance();
        END IF;

        RETURN QUERY
        WITH base_rows AS MATERIALIZED (
            SELECT
                b.ctid,
                b.doc_ord,
                CASE
                    WHEN base_doc_ids_authoritative THEN COALESCE(
                        NULLIF(b.doc_id, ''),
                        format('base_doc_ord:%s', b.doc_ord)
                    )
                    ELSE format('base_doc_ord:%s', b.doc_ord)
                END AS doc_key,
                b.score,
                b.selected_terms,
                b.candidate_docs,
                b.scored_docs,
                b.candidate_postings,
                b.rerank_doc_terms,
                b.memory_bytes
            FROM ii42_evidence_atom_query_by_id_with_ids(
                generation_table,
                generation_id,
                input_query_atoms,
                input_query_weights,
                query_limit,
                doc_tids
            ) AS b
            WHERE NOT EXISTS (
                SELECT 1
                FROM pg_temp.ii42_mutable_tombstones AS tomb
                WHERE tomb.doc_key = format('base_doc_ord:%s', b.doc_ord)
                   OR tomb.base_doc_ord = b.doc_ord
                   OR (
                        b.ctid IS NOT NULL
                        AND tomb.heap_tid IS NOT NULL
                        AND tomb.heap_tid = b.ctid
                   )
            )
        ),
        delta_rows AS MATERIALIZED (
            SELECT
                hits.hit_ctid AS ctid,
                hits.doc_ord,
                hits.doc_key,
                hits.score,
                hits.selected_terms,
                hits.candidate_docs,
                hits.scored_docs,
                hits.candidate_postings,
                hits.rerank_doc_terms,
                hits.memory_bytes
            FROM pg_temp.ii42_mutable_delta_hits AS hits
        ),
        unioned AS (
            SELECT
                base_rows.ctid,
                base_rows.doc_ord,
                base_rows.doc_key,
                base_rows.score AS base_score,
                NULL::float8 AS delta_score,
                true AS from_base,
                false AS from_delta,
                base_rows.selected_terms,
                base_rows.candidate_docs,
                base_rows.scored_docs,
                base_rows.candidate_postings,
                base_rows.rerank_doc_terms,
                base_rows.memory_bytes
            FROM base_rows
            UNION ALL
            SELECT
                delta_rows.ctid,
                delta_rows.doc_ord,
                delta_rows.doc_key,
                NULL::float8 AS base_score,
                delta_rows.score AS delta_score,
                false AS from_base,
                true AS from_delta,
                delta_rows.selected_terms,
                delta_rows.candidate_docs,
                delta_rows.scored_docs,
                delta_rows.candidate_postings,
                delta_rows.rerank_doc_terms,
                delta_rows.memory_bytes
            FROM delta_rows
        ),
        merged AS (
            SELECT
                max(unioned.ctid::text)
                    FILTER (WHERE unioned.ctid IS NOT NULL)::tid AS ctid,
                min(unioned.doc_ord) AS doc_ord,
                unioned.doc_key,
                GREATEST(
                    COALESCE(max(unioned.base_score), 0.0::float8),
                    COALESCE(max(unioned.delta_score), 0.0::float8)
                ) AS score,
                bool_or(unioned.from_base) AS from_base,
                bool_or(unioned.from_delta) AS from_delta,
                max(unioned.base_score) AS base_score,
                max(unioned.delta_score) AS delta_score,
                max(unioned.selected_terms) AS selected_terms,
                max(unioned.candidate_docs) AS candidate_docs,
                max(unioned.scored_docs) AS scored_docs,
                max(unioned.candidate_postings) AS candidate_postings,
                max(unioned.rerank_doc_terms) AS rerank_doc_terms,
                max(unioned.memory_bytes) AS memory_bytes
            FROM unioned
            GROUP BY unioned.doc_key
        ),
        ranked AS (
            SELECT
                row_number() OVER (
                    ORDER BY merged.score DESC, merged.doc_key
                )::int4 AS rank,
                merged.*
            FROM merged
            WHERE merged.score > 0.0
            ORDER BY merged.score DESC, merged.doc_key
            LIMIT k
        )
        SELECT
            ranked.rank,
            ranked.ctid,
            ranked.doc_ord,
            ranked.doc_key,
            ranked.score,
            CASE
                WHEN ranked.from_base AND ranked.from_delta THEN 'base_delta'
                WHEN ranked.from_delta THEN 'delta'
                ELSE 'base'
            END AS source_kind,
            ranked.from_base,
            ranked.from_delta,
            ranked.base_score,
            ranked.delta_score,
            ranked.selected_terms,
            ranked.candidate_docs,
            ranked.scored_docs,
            ranked.candidate_postings,
            ranked.rerank_doc_terms,
            ranked.memory_bytes
        FROM ranked
        ORDER BY ranked.rank;
    ELSE
        RETURN QUERY
        WITH base_rows AS MATERIALIZED (
            SELECT
                b.ctid,
                b.doc_ord,
                CASE
                    WHEN base_doc_ids_authoritative THEN COALESCE(
                        NULLIF(b.doc_id, ''),
                        format('base_doc_ord:%s', b.doc_ord)
                    )
                    ELSE format('base_doc_ord:%s', b.doc_ord)
                END AS doc_key,
                b.score,
                b.selected_terms,
                b.candidate_docs,
                b.scored_docs,
                b.candidate_postings,
                b.rerank_doc_terms,
                b.memory_bytes
            FROM ii42_evidence_atom_query_by_id_with_ids(
                generation_table,
                generation_id,
                input_query_atoms,
                input_query_weights,
                query_limit,
                doc_tids
            ) AS b
            WHERE NOT EXISTS (
                SELECT 1
                FROM pg_temp.ii42_mutable_tombstones AS tomb
                WHERE tomb.doc_key = format('base_doc_ord:%s', b.doc_ord)
                   OR tomb.base_doc_ord = b.doc_ord
                   OR (
                        b.ctid IS NOT NULL
                        AND tomb.heap_tid IS NOT NULL
                        AND tomb.heap_tid = b.ctid
                   )
            )
        ),
        ranked AS (
            SELECT
                row_number() OVER (
                    ORDER BY base_rows.score DESC, base_rows.doc_key
                )::int4 AS rank,
                base_rows.*
            FROM base_rows
            WHERE base_rows.score > 0.0
            ORDER BY base_rows.score DESC, base_rows.doc_key
            LIMIT k
        )
        SELECT
            ranked.rank,
            ranked.ctid,
            ranked.doc_ord,
            ranked.doc_key,
            ranked.score,
            'base'::text AS source_kind,
            true AS from_base,
            false AS from_delta,
            ranked.score AS base_score,
            NULL::float8 AS delta_score,
            ranked.selected_terms,
            ranked.candidate_docs,
            ranked.scored_docs,
            ranked.candidate_postings,
            ranked.rerank_doc_terms,
            ranked.memory_bytes
        FROM ranked
        ORDER BY ranked.rank;
    END IF;
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_atoms(
    regclass,
    regclass,
    int4[],
    real[],
    int4,
    tid[],
    boolean
) IS
$ii42_comment$
A200b experimental base+delta+tombstone atom query. It reads the immutable
model-backed base generation and a SQL overlay through one ranking surface.
When `allow_local_semantic_delta_fallback` is NULL, shared-preload resident
indexes automatically avoid foreground backend-local semantic delta rebuilds
and prefer base-only eventual reads plus worker wakeup until the reusable delta
generation is published. Published semantic deltas can also be read from A200g
native index pages in fallback/non-hot paths. Passing true keeps
standalone/debug fallback behavior.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_query_atoms(
    index_name regclass,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL,
    allow_local_semantic_delta_fallback boolean DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    doc_key text,
    score float8,
    source_kind text,
    from_base boolean,
    from_delta boolean,
    base_score float8,
    delta_score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    candidate_postings int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_overlay_table option',
            index_name;
    END IF;
    overlay_table := (options->>'semantic_overlay_table')::regclass;

    RETURN QUERY
    SELECT *
    FROM ii42_model_mutable_query_atoms(
        index_name,
        overlay_table,
        query_atoms,
        query_weights,
        k,
        doc_tids,
        allow_local_semantic_delta_fallback
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_atoms(
    regclass,
    int4[],
    real[],
    int4,
    tid[],
    boolean
) IS
$ii42_comment$
A200c configured mutable atom query. It resolves `semantic_overlay_table` from
the ii42 index reloptions and then runs the A200b base+delta+tombstone query.
By default this uses automatic shared-holder policy: shared-preload resident
indexes avoid foreground local semantic rebuilds, while standalone indexes keep
the local fallback. Realtime model-backed indexes fail fast when pending
semantic debt or unpublished overlay rows would require an eventual base-only
semantic freshness downgrade.
$ii42_comment$;

CREATE FUNCTION ii42_model_encode_text(
    index_name regclass,
    input_text text
)
RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    runtime_config jsonb;
    manifest jsonb;
    runtime text;
    query_spec jsonb;
    onnx_result jsonb;
    atom_ids int4[];
    atom_weights real[];
    index_owner_is_superuser boolean := false;
BEGIN
    IF NULLIF(input_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model input text must not be empty';
    END IF;

    runtime_config := ii42_model_runtime_options(index_name);
    manifest := runtime_config->'manifest';
    runtime := runtime_config->>'runtime';

    IF runtime = 'mock' THEN
        query_spec := COALESCE(
            manifest->'runtime_test_queries'->input_text,
            manifest->'runtime_test_queries'->'default'
        );
        IF query_spec IS NULL THEN
            RAISE EXCEPTION
                'ii42 mock runtime has no atom fixture for input text: %',
                input_text;
        END IF;
        IF jsonb_typeof(query_spec->'atoms') <> 'array' THEN
            RAISE EXCEPTION 'ii42 mock runtime atoms must be an array';
        END IF;
        IF jsonb_typeof(query_spec->'weights') <> 'array' THEN
            RAISE EXCEPTION 'ii42 mock runtime weights must be an array';
        END IF;

        SELECT array_agg(value::int4 ORDER BY ordinality)
        INTO atom_ids
        FROM jsonb_array_elements_text(query_spec->'atoms')
            WITH ORDINALITY AS atom(value, ordinality);

        SELECT array_agg(value::real ORDER BY ordinality)
        INTO atom_weights
        FROM jsonb_array_elements_text(query_spec->'weights')
            WITH ORDINALITY AS weight(value, ordinality);
    ELSIF runtime = 'onnxruntime' THEN
        /*
         * The direct model-path runtime API stays superuser-only because it can
         * read server-local checkout files. The product path is narrower: a
         * superuser-created model index may expose text search to ordinary SQL
         * roles, but an ordinary role must not be able to create an arbitrary
         * model_path reloption and then use this SECURITY DEFINER wrapper to
         * read it through the runtime worker.
         */
        SELECT r.rolsuper
        INTO index_owner_is_superuser
        FROM pg_catalog.pg_class AS c
        JOIN pg_catalog.pg_roles AS r
          ON r.rolname = pg_catalog.pg_get_userbyid(c.relowner)
        WHERE c.oid = index_name;

        IF index_owner_is_superuser IS DISTINCT FROM true THEN
            RAISE EXCEPTION
                'ONNX-backed ii42 model index % must be owned by a superuser',
                index_name
                USING HINT =
                    'Register the server-local model checkout and create the '
                    || 'model-backed index as a superuser, then grant ordinary '
                    || 'SQL roles access to the product query surface.';
        END IF;

        onnx_result := ii42_runtime_service_query_atoms(
            runtime_config->>'model_path',
            input_text
        );
        IF jsonb_typeof(onnx_result->'atoms') <> 'array' THEN
            RAISE EXCEPTION 'ONNX runtime atoms must be an array';
        END IF;
        IF jsonb_typeof(onnx_result->'weights') <> 'array' THEN
            RAISE EXCEPTION 'ONNX runtime weights must be an array';
        END IF;

        SELECT array_agg(value::int4 ORDER BY ordinality)
        INTO atom_ids
        FROM jsonb_array_elements_text(onnx_result->'atoms')
            WITH ORDINALITY AS atom(value, ordinality);

        SELECT array_agg(value::real ORDER BY ordinality)
        INTO atom_weights
        FROM jsonb_array_elements_text(onnx_result->'weights')
            WITH ORDINALITY AS weight(value, ordinality);
    ELSE
        RAISE EXCEPTION 'unsupported ii42 model runtime: %', runtime;
    END IF;

    IF cardinality(atom_ids) = 0
        OR cardinality(atom_ids) <> cardinality(atom_weights) THEN
        RAISE EXCEPTION
            'ii42 model runtime returned invalid atom arrays: % atoms, % weights',
            cardinality(atom_ids),
            cardinality(atom_weights);
    END IF;

    RETURN jsonb_build_object(
        'atoms', to_jsonb(atom_ids),
        'weights', to_jsonb(atom_weights),
        'runtime', runtime,
        'model_id', runtime_config#>>'{manifest,model_id}',
        'input_length', length(input_text),
        'runtime_result', onnx_result
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_encode_text(regclass, text) IS
'Encode text into model atom ids and weights through the configured ii42 model runtime.';

CREATE FUNCTION ii42_model_encode_text_c(
    index_name regclass,
    input_text text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_model_encode_text_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_encode_text_c(regclass, text) IS
$ii42_comment$
C/SPI query-time wrapper for ii42_model_encode_text. Product text-query helpers
use this as the current non-index-AM invocation seam: it validates the relation
is an ii42 index, then preserves the existing SQL/runtime permission checks and
shared runtime-service model holder.
$ii42_comment$;

CREATE FUNCTION ii42_model_try_encode_text(
    index_name regclass,
    input_text text
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encoded jsonb;
BEGIN
    BEGIN
        encoded := ii42_model_encode_text(index_name, input_text);
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'model_try_encode_text',
            'index_name', index_name::text,
            'ok', true,
            'failure_accounted', false,
            'failure_scope', 'none',
            'atom_count', jsonb_array_length(encoded->'atoms'),
            'weight_count', jsonb_array_length(encoded->'weights'),
            'runtime', encoded->>'runtime',
            'model_id', encoded->>'model_id',
            'encoded', encoded
        );
    EXCEPTION WHEN others THEN
        RETURN jsonb_build_object(
            'api_version', 'A210',
            'operation', 'model_try_encode_text',
            'index_name', index_name::text,
            'ok', false,
            'failure_accounted', true,
            'failure_scope', 'query_time_non_mutating_encode',
            'failure_policy', 'return_json_status_without_index_mutation',
            'encode_error', SQLERRM,
            'sqlstate', SQLSTATE
        );
    END;
END;
$$;

COMMENT ON FUNCTION ii42_model_try_encode_text(regclass, text) IS
$ii42_comment$
Encode query text through the configured ii42 runtime and return a JSON status
instead of propagating the exception. This is the A210 query-time failure
accounting boundary for product helpers: normal query functions still fail fast,
while status/probe callers can record a non-mutating encoder failure without
touching semantic debt, native pages, or mutable overlays.
$ii42_comment$;

CREATE FUNCTION ii42_model_try_encode_text_c(
    index_name regclass,
    input_text text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_model_try_encode_text_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_try_encode_text_c(regclass, text) IS
$ii42_comment$
C/SPI query-time wrapper for ii42_model_try_encode_text. It validates the index
owner boundary and exposes the same non-mutating failure accounting JSON through
a C entrypoint, without yet moving text encoding into the index AM.
$ii42_comment$;

CREATE FUNCTION ii42_model_query_encoder_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    deployment_status jsonb := '{}'::jsonb;
    deployment_error text;
    has_encode_text boolean;
    has_encode_text_c boolean;
    has_try_encode_text boolean;
    has_try_encode_text_c boolean;
    has_query_text boolean;
    has_mutable_query_text boolean;
    sql_invocation_attached boolean := false;
    c_spi_invocation_attached boolean := false;
    sql_failure_accounting_attached boolean := false;
    c_spi_failure_accounting_attached boolean := false;
BEGIN
    has_encode_text :=
        to_regprocedure(
            'ii42_model_encode_text(regclass,text)'
        ) IS NOT NULL;
    has_encode_text_c :=
        to_regprocedure(
            'ii42_model_encode_text_c(regclass,text)'
        ) IS NOT NULL;
    has_try_encode_text :=
        to_regprocedure(
            'ii42_model_try_encode_text(regclass,text)'
        ) IS NOT NULL;
    has_try_encode_text_c :=
        to_regprocedure(
            'ii42_model_try_encode_text_c(regclass,text)'
        ) IS NOT NULL;
    has_query_text :=
        to_regprocedure(
            'ii42_model_query_text(regclass,text,integer,tid[])'
        ) IS NOT NULL;
    has_mutable_query_text :=
        to_regprocedure(
            'ii42_model_mutable_query_text(regclass,text,integer,tid[],boolean)'
        ) IS NOT NULL;

    sql_invocation_attached :=
        has_encode_text
        AND has_query_text
        AND has_mutable_query_text;
    c_spi_invocation_attached :=
        has_encode_text_c
        AND has_query_text
        AND has_mutable_query_text;
    sql_failure_accounting_attached :=
        has_try_encode_text
        AND has_encode_text;
    c_spi_failure_accounting_attached :=
        has_try_encode_text_c
        AND sql_failure_accounting_attached;

    BEGIN
        deployment_status := ii42_model_deployment_status(index_name);
    EXCEPTION WHEN others THEN
        deployment_error := SQLERRM;
    END;

    RETURN jsonb_build_object(
        'api_version', 'A210',
        'operation', 'model_query_encoder_status',
        'index_name', index_name::text,
        'sql_query_time_encoder_invocation_attached',
            sql_invocation_attached,
        'sql_query_time_encoder_invocation_scope',
            'ii42_model_query_text_and_mutable_query_text',
        'c_spi_query_time_encoder_invocation_attached',
            c_spi_invocation_attached,
        'c_spi_query_time_encoder_invocation_scope',
            'ii42_model_encode_text_c_over_sql_encode',
        'sql_query_time_encoder_failure_accounting_attached',
            sql_failure_accounting_attached,
        'sql_query_time_encoder_failure_accounting_scope',
            'ii42_model_try_encode_text_non_mutating_status',
        'c_spi_query_time_encoder_failure_accounting_attached',
            c_spi_failure_accounting_attached,
        'c_spi_query_time_encoder_failure_accounting_scope',
            'ii42_model_try_encode_text_c_over_sql_try_encode',
        'index_am_query_time_encoder_invocation_attached', false,
        'index_am_query_time_encoder_invocation_blocker',
            'index_am_query_time_encoder_invocation_not_attached',
        'index_am_query_time_encoder_failure_accounting_attached', false,
        'index_am_query_time_encoder_failure_accounting_blocker',
            'index_am_query_time_encoder_failure_accounting_not_attached',
        'query_time_encoder_contract_gap',
            'index_am_query_time_encoder_not_attached',
        'product_query_model_holder', 'shared_runtime_service',
        'runtime_service_required_for_product_query', true,
        'backend_local_model_session_allowed_for_product_query', false,
        'backend_local_onnx_fallback_attached', false,
        'backend_local_onnx_fallback_blocker',
            'product_query_requires_shared_runtime_service',
        'query_time_encoder_product_path_ready',
            sql_invocation_attached
            AND c_spi_invocation_attached
            AND sql_failure_accounting_attached
            AND c_spi_failure_accounting_attached
            AND COALESCE(
                (deployment_status->>'text_query_ready')::boolean,
                false
            ),
        'text_query_ready',
            COALESCE(
                (deployment_status->>'text_query_ready')::boolean,
                false
            ),
        'runtime_ready',
            COALESCE(
                (deployment_status->>'runtime_ready')::boolean,
                false
            ),
        'generation_ready',
            COALESCE(
                (deployment_status->>'generation_ready')::boolean,
                false
            ),
        'atom_query_ready',
            COALESCE(
                (deployment_status->>'atom_query_ready')::boolean,
                false
            ),
        'dense_runtime_dependency', false,
        'has_encode_text', has_encode_text,
        'has_encode_text_c', has_encode_text_c,
        'has_try_encode_text', has_try_encode_text,
        'has_try_encode_text_c', has_try_encode_text_c,
        'has_query_text', has_query_text,
        'has_mutable_query_text', has_mutable_query_text,
        'deployment_status', deployment_status,
        'deployment_error', deployment_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_query_encoder_status(regclass) IS
$ii42_comment$
Report A210 query-time text-encoder readiness for model-backed ii42 indexes.
This status intentionally separates the SQL product helper path, which is
attached through ii42_model_query_text/ii42_model_mutable_query_text, the C/SPI
normal encode wrapper, the C/SPI try-encode failure-accounting wrapper, and a
future index-AM embedded encoder path. It also exposes the non-mutating
try-encode boundary used by status checks and operators.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_query_text(
    index_name regclass,
    overlay_table regclass,
    query_text text,
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL,
    allow_local_semantic_delta_fallback boolean DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    doc_key text,
    score float8,
    source_kind text,
    from_base boolean,
    from_delta boolean,
    base_score float8,
    delta_score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    candidate_postings int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encoded jsonb;
    query_atoms int4[];
    query_weights real[];
    consistency_status jsonb;
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 mutable model query k must be positive';
    END IF;
    IF NULLIF(query_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 mutable model query text must not be empty';
    END IF;

    consistency_status := ii42_model_mutable_realtime_readiness(index_name);
    IF COALESCE(
        (
            consistency_status
            ->>'realtime_semantic_query_ready'
        )::boolean,
        false
    ) IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ii42 realtime model query requires current semantic materialization for %',
            index_name
            USING DETAIL = format(
                'blocker=%s, pending_semantic_rows=%s',
                COALESCE(
                    consistency_status
                        ->>'realtime_semantic_query_blocker',
                    'semantic_readiness_unavailable'
                ),
                COALESCE(
                    consistency_status
                        ->>'realtime_pending_semantic_rows',
                    'unknown'
                )
            ),
            HINT =
                'Use consistency=eventual for base-plus-worker-wakeup reads, '
                || 'or run semantic maintenance before realtime model queries.';
    END IF;

    encoded := ii42_model_encode_text_c(index_name, query_text);

    SELECT array_agg(value::int4 ORDER BY ordinality)
    INTO query_atoms
    FROM jsonb_array_elements_text(encoded->'atoms')
        WITH ORDINALITY AS atom(value, ordinality);

    SELECT array_agg(value::real ORDER BY ordinality)
    INTO query_weights
    FROM jsonb_array_elements_text(encoded->'weights')
        WITH ORDINALITY AS weight(value, ordinality);

    RETURN QUERY
    SELECT *
    FROM ii42_model_mutable_query_atoms(
        index_name,
        overlay_table,
        query_atoms,
        query_weights,
        k,
        doc_tids,
        allow_local_semantic_delta_fallback
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_text(
    regclass,
    regclass,
    text,
    int4,
    tid[],
    boolean
) IS
$ii42_comment$
A200b experimental string-to-atoms mutable query. It uses the configured model
runtime and then queries immutable base generation plus SQL delta/tombstone
overlay through the same A200b ranking surface. The default NULL policy
automatically disables local semantic fallback for shared-preload resident
indexes and keeps it for standalone indexes.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_query_text(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL,
    allow_local_semantic_delta_fallback boolean DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    doc_key text,
    score float8,
    source_kind text,
    from_base boolean,
    from_delta boolean,
    base_score float8,
    delta_score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    candidate_postings int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_overlay_table option',
            index_name;
    END IF;
    overlay_table := (options->>'semantic_overlay_table')::regclass;

    RETURN QUERY
    SELECT *
    FROM ii42_model_mutable_query_text(
        index_name,
        overlay_table,
        query_text,
        k,
        doc_tids,
        allow_local_semantic_delta_fallback
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_text(
    regclass,
    text,
    int4,
    tid[],
    boolean
) IS
$ii42_comment$
A200c configured mutable text query. It resolves `semantic_overlay_table` from
the ii42 index reloptions and then runs the A200b base+delta+tombstone text
query. The default NULL policy automatically prefers base-only eventual reads
plus worker wakeup for shared-preload resident indexes until the reusable
semantic delta generation is available. Realtime model-backed text queries
run a semantic freshness preflight before runtime encoding, then inherit the same
guard as atom queries. They refuse pending semantic debt instead of spending
shared runtime/model work on a query that cannot satisfy realtime semantics.
$ii42_comment$;

CREATE FUNCTION ii42_model_query_text(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encoded jsonb;
    query_atoms int4[];
    query_weights real[];
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 model query k must be positive';
    END IF;
    IF NULLIF(query_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model query text must not be empty';
    END IF;

    encoded := ii42_model_encode_text_c(index_name, query_text);

    SELECT array_agg(value::int4 ORDER BY ordinality)
    INTO query_atoms
    FROM jsonb_array_elements_text(encoded->'atoms')
        WITH ORDINALITY AS atom(value, ordinality);

    SELECT array_agg(value::real ORDER BY ordinality)
    INTO query_weights
    FROM jsonb_array_elements_text(encoded->'weights')
        WITH ORDINALITY AS weight(value, ordinality);

    RETURN QUERY
    SELECT *
    FROM ii42_model_query_atoms(
        index_name,
        query_atoms,
        query_weights,
        k,
        doc_tids
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_query_text(
    regclass,
    text,
    int4,
    tid[]
) IS
$ii42_comment$
A170 lower-level string-to-atoms query boundary. Current builds validate runtime
metadata and support deterministic mock fixtures; ONNX Runtime execution is
wired through this contract when the runtime-enabled build is available.
$ii42_comment$;

CREATE FUNCTION ii42_model_search(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 20,
    doc_tids tid[] DEFAULT NULL
)
RETURNS TABLE(
    rank int4,
    ctid tid,
    doc_ord int4,
    score float8,
    selected_terms int4,
    candidate_docs int4,
    scored_docs int4,
    generator_entry_visits int8,
    generator_decoded_postings int8,
    candidate_postings int8,
    rerank_binary_steps int8,
    rerank_slice_hits int8,
    rerank_score_terms int8,
    rerank_doc_terms int8,
    memory_bytes int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    overlay_table regclass;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        overlay_table := (options->>'semantic_overlay_table')::regclass;

        RETURN QUERY
        SELECT
            q.rank,
            q.ctid,
            q.doc_ord,
            q.score,
            q.selected_terms,
            q.candidate_docs,
            q.scored_docs,
            0::int8 AS generator_entry_visits,
            0::int8 AS generator_decoded_postings,
            q.candidate_postings,
            0::int8 AS rerank_binary_steps,
            0::int8 AS rerank_slice_hits,
            0::int8 AS rerank_score_terms,
            q.rerank_doc_terms,
            q.memory_bytes
        FROM ii42_model_mutable_query_text(
            index_name,
            overlay_table,
            query_text,
            k,
            doc_tids,
            NULL
        ) AS q;
        RETURN;
    END IF;

    RETURN QUERY
    SELECT *
    FROM ii42_model_query_text(index_name, query_text, k, doc_tids);
END;
$$;

COMMENT ON FUNCTION ii42_model_search(regclass, text, int4, tid[]) IS
$ii42_comment$
Product-facing string-first model-backed II-42 search entrypoint. It keeps the
existing BM25-only ii42_search API unchanged while model-backed indexes
converge. When the index declares `semantic_overlay_table`, the product path
uses the mutable base+delta+tombstone route and projects it back to the stable
query result shape; otherwise it uses the immutable generation query.
$ii42_comment$;
