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
scheduler calls with worker-driven generation lifecycle work. The lock is
transaction-scoped; internal callers that coordinate multiple statements must
keep the acquisition transaction open until they release the lock.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_maintenance_unlock(regclass) IS
$ii42_comment$
Release the ii42 per-index maintenance lock acquired by
ii42_index_try_maintenance_lock. This is an internal lifecycle coordination
helper for SQL maintenance wrappers and must run in the transaction that
acquired the lock.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_maintenance_lock_held(regclass) IS
$ii42_comment$
Return whether the current backend already holds the ii42 per-index maintenance
lock. Worker-facing maintenance helpers use this to enforce their caller-owned
lock contract instead of treating `caller_must_hold_maintenance_lock` as
metadata.
$ii42_comment$;

CREATE FUNCTION ii42_bytea_sha256(payload bytea)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_bytea_sha256'
LANGUAGE C IMMUTABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_bytea_sha256(bytea) IS
'Return a lowercase SHA-256 hex digest for payload integrity checks.';

CREATE FUNCTION ii42_index_generation_status_internal(index_name regclass)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_generation_status_internal_c'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

CREATE FUNCTION ii42_index_runtime_signature_internal(index_name regclass)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_runtime_signature_internal_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE STRICT;

CREATE FUNCTION ii42_index_generation_signature_internal(
    index_name regclass
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_index_generation_signature_internal_c'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

COMMENT ON FUNCTION ii42_index_generation_status_internal(regclass) IS
$ii42_comment$
Inspect the complete generation manifest owned by an ii42 index. The primary
identity/BM25 payload, optional unified posting payload, and mutable delta
section share one generation id, publication point, rollback boundary,
maintenance lock, and WAL lifecycle.
$ii42_comment$;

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
            'identity_bytes',
                (
                    regexp_match(raw_state, 'identity_bytes=([0-9]+)')
                )[1]::int8,
            'index_bytes',
                (regexp_match(raw_state, 'index_bytes=([0-9]+)'))[1]::int8,
            'posting_bytes',
                (
                    regexp_match(raw_state, 'posting_bytes=([0-9]+)')
                )[1]::int8,
            'generation_bytes',
                (
                    regexp_match(raw_state, 'generation_bytes=([0-9]+)')
                )[1]::int8,
            'docs',
                (regexp_match(raw_state, 'docs=([0-9]+)'))[1]::int8,
            'auto_preload_priority',
                (
                    regexp_match(
                        raw_state,
                        'auto_preload_priority=([0-9]+)'
                    )
                )[1]::int4,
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
            'free_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_free_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'candidate_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_candidate_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'candidate_fits_empty',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_candidate_fits_empty=(true|false)'
                    )
                )[1]::boolean,
            'has_free_slot',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_free_slot=(true|false)'
                    )
                )[1]::boolean,
            'has_reusable_slot',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_reusable_slot=(true|false)'
                    )
                )[1]::boolean,
            'has_evictable_generic',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_evictable_generic=(true|false)'
                    )
                )[1]::boolean,
            'has_evictable_relation',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_has_evictable_relation=(true|false)'
                    )
                )[1]::boolean,
            'admission_state',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_admission_state=([^,]+)'
                    )
                )[1],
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
            'unified_warm_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_warm_entries=([0-9]+)'
                    )
                )[1]::int4,
            'text_delta_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_text_delta_entries=([0-9]+)'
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
                )[1]::boolean,
            'relation_entry_evictions',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_relation_entry_evictions=([0-9]+)'
                    )
                )[1]::int8,
            'relation_entry_eviction_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_relation_entry_eviction_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'admission_misses',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_admission_misses=([0-9]+)'
                    )
                )[1]::int8,
            'admission_miss_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_admission_miss_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'last_admission_miss',
                jsonb_build_object(
                    'index_oid',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_preload_admission_miss_index=([0-9]+)'
                            )
                        )[1]::int8,
                    'bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_preload_admission_miss_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'priority',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_preload_admission_miss_priority=([0-9]+)'
                            )
                        )[1]::int4,
                    'age_ms',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_preload_admission_miss_age_ms=(-?[0-9]+)'
                            )
                        )[1]::int8
                ),
            'access_clock',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_access_clock=([0-9]+)'
                    )
                )[1]::int8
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
'Return structured generation and shared-preload state for operator checks and schedulers. The legacy text state remains available for compatibility.';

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
                    'ii42_search(index_name, query_text, ...)',
                'recommended_filter', NULL,
                'recommended_order', NULL,
                'notes', to_jsonb(ARRAY[
                    'Multicolumn fusion indexes use direct regclass retrieval APIs.',
                    '@@, @@@, and <=> are not exposed for multicolumn fusion indexes.',
                    'Use ii42_search(...) for fused retrieval.'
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
                    'ii42_search(index_name, query_text, ...)',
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
                    'ii42_search(index_name, query_text, ...)',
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
                    'ii42_search(index_name, query_text, ...)',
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
    emitted integer := 0;
BEGIN
    IF max_indexes IS NULL OR max_indexes < 1 THEN
        RETURN;
    END IF;
    IF pg_catalog.pg_is_in_recovery() THEN
        RETURN;
    END IF;

    SELECT namespace.nspname
    INTO extension_schema
    FROM pg_catalog.pg_extension AS extension
    JOIN pg_catalog.pg_namespace AS namespace
      ON namespace.oid = extension.extnamespace
    WHERE extension.extname = 'ii42';

    IF extension_schema IS NULL THEN
        RAISE EXCEPTION 'ii42 extension schema not found';
    END IF;

    FOR candidate IN
        SELECT relation.oid::regclass AS index_name
        FROM pg_catalog.pg_class AS relation
        JOIN pg_catalog.pg_am AS access
          ON access.oid = relation.relam
        JOIN pg_catalog.pg_index AS catalog_index
          ON catalog_index.indexrelid = relation.oid
        CROSS JOIN LATERAL ii42_index_details(relation.oid) AS details
        CROSS JOIN LATERAL ii42_generation_cache_state_json(
            relation.oid
        ) AS cache_state(state_json)
        CROSS JOIN LATERAL (
            SELECT COALESCE((
                SELECT substring(
                    option FROM '^auto_preload=([0-9]+)$'
                )::int4
                FROM pg_catalog.unnest(relation.reloptions) AS option
                WHERE option LIKE 'auto_preload=%'
                LIMIT 1
            ), 0) AS priority
        ) AS preload
        WHERE relation.relkind = 'i'
          AND access.amname = 'ii42'
          AND catalog_index.indisvalid
          AND catalog_index.indisready
          AND pg_catalog.pg_has_role(relation.relowner, 'USAGE')
          AND COALESCE(relation.reloptions, ARRAY[]::text[])
              @> ARRAY['consistency=eventual']::text[]
          AND (
              COALESCE(details.stale, false)
              OR (
                  COALESCE(details.auto_rebuild_threshold, 0) > 0
                  AND (
                      COALESCE(details.pending_writes, 0)
                      + COALESCE(details.pending_deletes, 0)
                  ) >= COALESCE(details.auto_rebuild_threshold, 0)
              )
              OR (
                  COALESCE(details.auto_rebuild_delta_bytes, 0) > 0
                  AND COALESCE(details.delta_bytes, 0)
                      >= COALESCE(details.auto_rebuild_delta_bytes, 0)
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
          )
        ORDER BY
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
          details.stale DESC,
          COALESCE(
              (
                  cache_state.state_json
                  #>>'{shared_holder_effective,base_resident}'
              )::boolean,
              false
          ) DESC,
          (preload.priority > 0) DESC,
          GREATEST(
              COALESCE(details.pending_writes, 0)
                  + COALESCE(details.pending_deletes, 0),
              COALESCE(details.delta_records, 0)
          ) DESC,
          COALESCE(details.delta_bytes, 0) DESC,
          preload.priority DESC,
          pg_catalog.pg_relation_size(relation.oid) DESC,
          relation.oid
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
           AND attempt NOT LIKE '%reason=memory_budget%' THEN
            index_oid := candidate.index_name;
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

COMMENT ON FUNCTION ii42_index_maintain_due(integer) IS
$ii42_comment$
Maintain due eventual-consistency ii42 indexes through the same physical
generation lifecycle used by BM25-only indexes. For sae=true, the identity map
and unified posting payload are rebuilt and published as one relation-owned
generation.
$ii42_comment$;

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
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    index_options jsonb;
    caller_name name;
    source_table regclass;
    source_row_security boolean := false;
    relation_kind "char";
    access_method name;
    sae_enabled boolean := false;
BEGIN
    SELECT
        relation.relkind,
        access_method.amname,
        indexed.indrelid::regclass,
        source.relrowsecurity
    INTO
        relation_kind,
        access_method,
        source_table,
        source_row_security
    FROM pg_catalog.pg_class AS relation
    LEFT JOIN pg_catalog.pg_am AS access_method
      ON access_method.oid = relation.relam
    LEFT JOIN pg_catalog.pg_index AS indexed
      ON indexed.indexrelid = relation.oid
    LEFT JOIN pg_catalog.pg_class AS source
      ON source.oid = indexed.indrelid
    WHERE relation.oid = index_name::oid;

    IF source_table IS NULL THEN
        RAISE EXCEPTION 'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;

    caller_name := NULLIF(
        pg_catalog.current_setting('role', true),
        'none'
    );
    caller_name := COALESCE(caller_name, session_user::name);
    IF NOT pg_catalog.has_table_privilege(
        caller_name,
        source_table,
        'SELECT'
    ) THEN
        RAISE EXCEPTION
            'permission denied for ii42 index %',
            index_name
            USING ERRCODE = 'insufficient_privilege',
                HINT = 'Grant SELECT on the indexed relation.';
    END IF;

    IF source_row_security THEN
        RAISE EXCEPTION
            'ii42 search does not support row-level security on relation %',
            source_table
            USING ERRCODE = 'feature_not_supported',
                DETAIL =
                    'Filtering an already ranked top-k result cannot preserve '
                    || 'correct row-level-security ranking semantics.',
                HINT =
                    'Use a non-RLS search table or a security-filtered '
                    || 'materialized search relation.';
    END IF;

    IF relation_kind = 'I' THEN
        IF access_method IS DISTINCT FROM 'ii42' THEN
            RAISE EXCEPTION
                'index % must use ii42 access method, got %',
                index_name,
                access_method;
        END IF;
        RAISE EXCEPTION
            'ii42 partitioned parent index % is not queryable', index_name
            USING ERRCODE = 'feature_not_supported',
                DETAIL =
                    'Child indexes have independent corpus statistics, '
                    || 'document ordinals, and physical TID spaces.',
                HINT =
                    'Use one unpartitioned search table for globally ranked '
                    || 'results. Child indexes remain independently queryable.';
    END IF;

    index_options := ii42_index_options(index_name);
    sae_enabled := COALESCE(
        (index_options->>'sae_enabled')::boolean,
        false
    );

    IF sae_enabled THEN
        IF weight_mask IS NOT NULL
            OR lowercase IS NOT NULL
            OR stopwords IS NOT NULL
            OR stem_english IS NOT NULL
            OR fold_diacritics IS NOT NULL THEN
            RAISE EXCEPTION
                'sae-enabled ii42_search does not accept BM25 query overrides'
                USING HINT =
                    'Configure normalization and weighting in the model '
                    || 'manifest and index scoring profile.';
        END IF;

        IF NOT COALESCE(
            (index_options->>'semantic_configuration_ready')::boolean,
            false
        ) THEN
            RAISE EXCEPTION 'ii42 SAE index % is not ready', index_name
                USING DETAIL = COALESCE(
                    index_options->>'semantic_configuration_error',
                    'default SAE model configuration is unavailable'
                ),
                HINT =
                    'Configure ii42.sae_model_path or set model_path on '
                    || 'the index, then inspect ii42_index_status.';
        END IF;

        RETURN QUERY
        SELECT
            model_hit.ctid,
            model_hit.doc_ord AS doc_id,
            model_hit.score::real
        FROM ii42_search_semantic_internal(
            index_name,
            query_text,
            k
        ) AS model_hit
        ORDER BY model_hit.rank;
        RETURN;
    END IF;

    RETURN QUERY
    SELECT *
    FROM ii42_query(
        index_name,
        query_text,
        k,
        weight_mask,
        lowercase,
        stopwords,
        stem_english,
        fold_diacritics
    );
END;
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
$ii42_comment$
Search an ii42 index with one string-first API. Ordinary indexes use exact
BM25 retrieval. Indexes created with sae=true use the model runtime and
unified-posting route, whose detailed result is projected to ii42_result_hit.
SAE normalization and weighting belong to the model manifest and scoring
profile; BM25-only query overrides are rejected instead of ignored. SAE
options never implicitly change an index type: sae=true is required.
$ii42_comment$;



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
'Read-only evidence-atom payload query with impact-head candidate generation and exact doc-row rerank.';

CREATE FUNCTION ii42_evidence_atom_query_relation_delta(
    index_name regclass,
    expected_overlay_signature text,
    expected_record_count int8,
    query_atoms int4[],
    query_weights real[],
    k int4 DEFAULT 100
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
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_query_relation_delta'
LANGUAGE C STABLE PARALLEL RESTRICTED STRICT;

COMMENT ON FUNCTION ii42_evidence_atom_query_relation_delta(
    regclass,
    text,
    int8,
    int4[],
    real[],
    int4
) IS
$ii42_comment$
Score a compact EATMH002 model delta directly from relation-owned index pages.
The reader validates relation metadata, record count, page generation, payload
length, and overlay signature while avoiding a backend-sized bytea copy.
$ii42_comment$;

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
'Return a C-parser profile for an EATMH001/EATMH002 evidence-atom payload.';

CREATE FUNCTION ii42_evidence_atom_dump_docs(generation bytea)
RETURNS TABLE(
    doc_ord int4,
    atom_ids int4[],
    atom_weights real[]
)
AS 'MODULE_PATHNAME', 'ii42_evidence_atom_dump_docs'
LANGUAGE C STABLE PARALLEL SAFE;

COMMENT ON FUNCTION ii42_evidence_atom_dump_docs(bytea) IS
'Dump EATMH001/EATMH002 document vectors as SQL arrays for diagnostics, payload validation, and generation rebuild tooling.';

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
'Dump EATMH001 document ids and vectors as SQL arrays. EATMH002 compact payloads return NULL doc ids because compact payloads intentionally omit document-id metadata.';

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
'Research read-only unified BM25+SAE payload query with shared candidate generation and doc-vector rerank.';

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
'Run a superuser-only direct-debug ONNX text-to-atoms request and return atom ids and weights. Product query uses the shared runtime service instead.';

CREATE FUNCTION ii42_onnxruntime_cache_clear()
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_cache_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_onnxruntime_cache_clear() IS
'Clear the ONNX Runtime session cache for the current direct-debug backend or runtime worker process.';

CREATE FUNCTION ii42_onnxruntime_cache_state()
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_onnxruntime_cache_state'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_onnxruntime_cache_state() IS
'Inspect ONNX Runtime session cache diagnostics for the current direct-debug backend or runtime worker process.';

CREATE FUNCTION ii42_p2_tokenize_debug(
    vocabulary_path text,
    merges_path text,
    query_text text,
    max_length int4 DEFAULT 512
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_p2_tokenize_debug'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_p2_tokenize_debug(text, text, text, int4) IS
'Tokenize text with the native P2 Roberta byte-level BPE implementation for runtime parity diagnostics.';

CREATE FUNCTION ii42_runtime_service_status()
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_status'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_status() IS
'Inspect the shared ii42 SAE runtime worker, model ownership, bounded FIFO request queue, and recovery counters.';

CREATE FUNCTION ii42_runtime_service_query_atoms(
    model_path text,
    query_text text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_query_atoms'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_query_atoms(text, text) IS
'Encode text through the shared ii42 runtime used by semantic-enabled indexes.';

CREATE FUNCTION ii42_runtime_service_query_atoms_batch(
    model_path text,
    input_texts text[]
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_query_atoms_batch'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_query_atoms_batch(text, text[]) IS
'Encode an explicit query batch through the shared runtime for diagnostics.';

CREATE FUNCTION ii42_runtime_service_document_atoms_batch(
    model_path text,
    input_texts text[]
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_runtime_service_document_atoms_batch'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_runtime_service_document_atoms_batch(text, text[]) IS
'Encode an explicit document batch through the shared runtime for index build and rebuild operations.';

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
'Inspect optional runtime loader availability for semantic-enabled query execution.';

CREATE FUNCTION ii42_runtime_contract()
RETURNS jsonb
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT jsonb_build_object(
        'api_version', 'ii42_index_v1',
        'runtime_execution_linked',
            ii42_onnxruntime_build_info() LIKE 'enabled:%',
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
                'execution_linked',
                    ii42_onnxruntime_build_info() LIKE 'enabled:%',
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
                    'batch_control', 'runtime_parameters.max_batch_size',
                    'batch_scope', 'index build and rebuild only'
                )
            ),
            jsonb_build_object(
                'runtime', 'onnxruntime',
                'runtime_abi', 'ii42_p2_unified_text_atoms_v1',
                'model_format', 'onnx',
                'execution_linked',
                    ii42_onnxruntime_build_info() LIKE 'enabled:%',
                'required_artifacts', jsonb_build_array(
                    'encoder',
                    'tokenizer_vocabulary',
                    'tokenizer_merges',
                    'lexical_vocabulary',
                    'query_calibration_runtime',
                    'atom_space',
                    'scoring_profile'
                ),
                'query_output', jsonb_build_object(
                    'atoms', 'int4[]',
                    'weights', 'real[]',
                    'physical_index', 'one unified posting generation'
                ),
                'decode_contract', jsonb_build_object(
                    'tokenizer', 'native Roberta byte-level BPE',
                    'semantic_runtime', 'dual-input ONNX',
                    'host_compiler',
                        'lexical TF plus RMS-calibrated semantic postings',
                    'output_decoder', 'one merged atom/weight map',
                    'batch_control', 'runtime_parameters.max_batch_size',
                    'batch_scope', 'index build and rebuild only'
                )
            ),
            jsonb_build_object(
                'runtime', 'onnxruntime',
                'runtime_abi', 'ii42_p2_unified_text_atoms_v2',
                'model_format', 'onnx',
                'execution_linked',
                    ii42_onnxruntime_build_info() LIKE 'enabled:%',
                'required_artifacts', jsonb_build_array(
                    'query_encoder',
                    'document_encoder',
                    'tokenizer_vocabulary',
                    'tokenizer_merges',
                    'lexical_vocabulary',
                    'query_calibration_runtime',
                    'atom_space',
                    'scoring_profile'
                ),
                'query_output', jsonb_build_object(
                    'atoms', 'int4[]',
                    'weights', 'real[]',
                    'physical_index', 'one unified posting generation'
                ),
                'document_output', jsonb_build_object(
                    'semantic_atoms', 'int4[]',
                    'semantic_weights', 'real[]',
                    'merge_owner', 'ii42 access method'
                ),
                'decode_contract', jsonb_build_object(
                    'tokenizer', 'native Roberta byte-level BPE',
                    'query_compiler', 'query_encoder plus host calibration',
                    'document_compiler', 'document_encoder semantic top-k',
                    'batch_control', 'runtime_parameters.max_batch_size',
                    'batch_scope', 'document build and rebuild only'
                )
            )
        ),
        'supported_scoring_profiles', jsonb_build_array(
            'bm25sae_v1',
            'p2_unified_sparse_dot_v1'
        )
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
        WHEN scoring_profile = 'p2_unified_sparse_dot_v1' THEN
            jsonb_build_object(
                'profile', scoring_profile,
                'is_supported', true,
                'artifact_schema', jsonb_build_object(
                    'required_fields', jsonb_build_array(
                        'profile',
                        'version',
                        'score_inputs',
                        'dense_runtime_dependency',
                        'score',
                        'document_compiler',
                        'query_compiler'
                    ),
                    'score_inputs', jsonb_build_array(
                        'lexical_postings',
                        'semantic_postings'
                    )
                ),
                'score_inputs', jsonb_build_array(
                    'lexical_postings',
                    'semantic_postings'
                ),
                'score', 'sum(query_impact * document_impact)',
                'physical_index', 'one unified posting generation',
                'dense_runtime_dependency', false,
                'tie_break', jsonb_build_array(
                    'score desc',
                    'document_id asc'
                ),
                'diagnostics', jsonb_build_array(
                    'candidate_docs',
                    'candidate_postings',
                    'generator_entry_visits',
                    'generator_decoded_postings',
                    'rerank_doc_terms'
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
'Describe the product scoring contract for a semantic-enabled ii42 index.';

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
payload carries them. This path is used by mutable overlay diagnostics where
doc_ord can change after active-generation compaction. Shared-resident EATMH001
payloads return ids directly from the resident byte view; compact EATMH002
payloads return NULL ids because the compact format intentionally omits doc ids.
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
            || '     SELECT doc_id FROM checked c '
            || '     WHERE doc_id IS NOT NULL AND EXISTS ('
            || '         SELECT 1 '
            || '         FROM unnest(c.atom_ids) AS a(atom_id) '
            || '         WHERE a.atom_id IS NOT NULL '
            || '         GROUP BY a.atom_id HAVING count(*) > 1'
            || '     )'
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
            || '     SELECT doc_id FROM checked c '
            || '     WHERE doc_id IS NOT NULL AND EXISTS ('
            || '         SELECT 1 '
            || '         FROM unnest(c.atom_ids) AS a(atom_id) '
            || '         WHERE a.atom_id IS NOT NULL '
            || '         GROUP BY a.atom_id HAVING count(*) > 1'
            || '     )'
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
'Query a research unified BM25+SAE resident payload by id. When the
generation is published into the shared resident holder, the function reads the
payload bytes from the holder before falling back to the generation table.';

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

CREATE FUNCTION ii42_index_checkout_manifest_internal(
    checkout_path text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_checkout_manifest_internal_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_checkout_manifest_internal(text) IS
'Internal manifest reader for the checkout owned by a semantic-enabled ii42 index.';

CREATE FUNCTION ii42_index_checkout_validate_internal(
    checkout_path text
)
RETURNS boolean
AS 'MODULE_PATHNAME', 'ii42_index_checkout_validate_internal_c'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_checkout_validate_internal(text) IS
'Internal deep SHA-256 audit for every artifact in a semantic-enabled ii42 checkout.';

CREATE FUNCTION ii42_index_runtime_plan_internal(
    checkout_path text,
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
    IF NULLIF(checkout_path, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 checkout path must not be empty';
    END IF;
    runtime_overrides := COALESCE(runtime_overrides, '{}'::jsonb);
    IF jsonb_typeof(runtime_overrides) <> 'object' THEN
        RAISE EXCEPTION 'ii42 runtime overrides must be a JSON object';
    END IF;

    manifest := ii42_index_checkout_manifest_internal(checkout_path);
    IF manifest ? 'runtime_parameters'
        AND jsonb_typeof(manifest->'runtime_parameters') <> 'object' THEN
        RAISE EXCEPTION 'ii42 runtime_parameters must be a JSON object';
    END IF;

    runtime := manifest->>'runtime';
    encoder_relpath := COALESCE(
        manifest#>>'{artifacts,query_encoder,path}',
        manifest#>>'{artifacts,encoder,path}'
    );
    declared_address := COALESCE(
        manifest->>'runtime_address',
        manifest#>>'{runtime_endpoint,url}',
        manifest#>>'{runtime_connection,address}'
    );
    runtime_address := COALESCE(
        declared_address,
        CASE
            WHEN NULLIF(encoder_relpath, '') IS NOT NULL
                THEN checkout_path || '/' || encoder_relpath
            ELSE checkout_path
        END
    );
    runtime_address_type := CASE
        WHEN declared_address LIKE 'http://%'
            OR declared_address LIKE 'https://%' THEN 'remote_endpoint'
        WHEN NULLIF(encoder_relpath, '') IS NOT NULL
            THEN 'server_local_artifact'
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
                ELSE 'ii42 runtime service is not ready for text encoding'
            END
        ELSE format('unsupported ii42 runtime: %s', runtime)
    END;

    RETURN jsonb_build_object(
        'model_id', manifest->>'model_id',
        'model_path', checkout_path,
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
        'can_execute_in_this_build', runtime_error IS NULL,
        'runtime_error', runtime_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_index_runtime_plan_internal(text, jsonb) IS
'Internal runtime plan derived directly from an SAE-enabled index checkout.';

CREATE FUNCTION ii42_index_options_internal(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    access_method text;
    index_owner_is_superuser boolean := false;
    reloptions text[];
    option_text text;
    option_key text;
    option_value text;
    option_map jsonb := '{}'::jsonb;
    sae_explicit boolean := false;
    sae_enabled boolean := false;
    configured_model_path text;
    environment_model_path text;
    effective_model_path text;
    model_path_source text := 'none';
    import_plan jsonb;
    semantic_configuration_error text;
    model_id text;
    atom_space text;
    scoring_profile text;
    consistency text;
    runtime_signature text;
BEGIN
    SELECT access.amname, relation.reloptions, owner.rolsuper
    INTO access_method, reloptions, index_owner_is_superuser
    FROM pg_catalog.pg_class AS relation
    JOIN pg_catalog.pg_am AS access
      ON access.oid = relation.relam
    JOIN pg_catalog.pg_authid AS owner
      ON owner.oid = relation.relowner
    WHERE relation.oid = index_name::oid;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'ii42 index % does not exist', index_name;
    END IF;
    IF access_method IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            access_method;
    END IF;

    FOREACH option_text IN ARRAY COALESCE(reloptions, ARRAY[]::text[])
    LOOP
        IF position('=' IN option_text) = 0 THEN
            CONTINUE;
        END IF;
        option_key := split_part(option_text, '=', 1);
        option_value := substring(
            option_text FROM position('=' IN option_text) + 1
        );
        option_map := option_map || jsonb_build_object(
            option_key,
            option_value
        );
    END LOOP;

    sae_explicit := option_map ? 'sae';
    sae_enabled := COALESCE((option_map->>'sae')::boolean, false);
    configured_model_path := NULLIF(option_map->>'model_path', '');
    environment_model_path := NULLIF(
        pg_catalog.current_setting('ii42.sae_model_path', true),
        ''
    );
    IF sae_enabled THEN
        effective_model_path := COALESCE(
            configured_model_path,
            environment_model_path
        );
        model_path_source := CASE
            WHEN configured_model_path IS NOT NULL THEN 'index'
            WHEN environment_model_path IS NOT NULL THEN 'environment'
            ELSE 'none'
        END;

        IF effective_model_path IS NULL THEN
            semantic_configuration_error :=
                'default SAE model path is not configured';
        ELSIF index_owner_is_superuser IS DISTINCT FROM true THEN
            semantic_configuration_error :=
                'SAE indexes using server-local models must be owned by '
                || 'a superuser';
        ELSE
            BEGIN
                import_plan := ii42_index_runtime_plan_internal(
                    effective_model_path
                );
            EXCEPTION WHEN others THEN
                semantic_configuration_error := SQLERRM;
            END;

            IF import_plan IS NOT NULL
               AND NULLIF(option_map->>'model', '') IS NOT NULL
               AND option_map->>'model' <> import_plan->>'model_id' THEN
                semantic_configuration_error := format(
                    'index model override %s does not match checkout model %s',
                    option_map->>'model',
                    import_plan->>'model_id'
                );
            ELSIF import_plan IS NOT NULL
               AND NULLIF(option_map->>'atom_space', '') IS NOT NULL
               AND option_map->>'atom_space' <> import_plan->>'atom_space' THEN
                semantic_configuration_error := format(
                    'index atom_space override %s does not match checkout %s',
                    option_map->>'atom_space',
                    import_plan->>'atom_space'
                );
            ELSIF import_plan IS NOT NULL
               AND NULLIF(option_map->>'scoring_profile', '') IS NOT NULL
               AND option_map->>'scoring_profile'
                    <> import_plan->>'scoring_profile' THEN
                semantic_configuration_error := format(
                    'index scoring_profile override %s does not match checkout %s',
                    option_map->>'scoring_profile',
                    import_plan->>'scoring_profile'
                );
            END IF;
        END IF;
    END IF;

    IF semantic_configuration_error IS NULL THEN
        BEGIN
            runtime_signature :=
                ii42_index_runtime_signature_internal(index_name);
        EXCEPTION WHEN others THEN
            semantic_configuration_error := SQLERRM;
        END;
    END IF;

    model_id := COALESCE(
        NULLIF(option_map->>'model', ''),
        NULLIF(import_plan->>'model_id', '')
    );
    atom_space := COALESCE(
        NULLIF(option_map->>'atom_space', ''),
        NULLIF(import_plan->>'atom_space', '')
    );
    scoring_profile := COALESCE(
        NULLIF(option_map->>'scoring_profile', ''),
        NULLIF(import_plan->>'scoring_profile', '')
    );
    consistency := COALESCE(option_map->>'consistency', 'realtime');

    RETURN jsonb_build_object(
        'index_name', index_name::text,
        'access_method', access_method,
        'index_type', CASE
            WHEN sae_enabled THEN 'bm25s_sae'
            ELSE 'bm25s'
        END,
        'sae_enabled', sae_enabled,
        'sae_explicit', sae_explicit,
        'sae_route_source', CASE
            WHEN sae_explicit THEN 'explicit'
            ELSE 'default'
        END,
        'consistency', consistency,
        'model', model_id,
        'model_path', effective_model_path,
        'model_path_source', model_path_source,
        'semantic_configuration_error', semantic_configuration_error,
        'model_runtime_error', import_plan->>'runtime_error',
        'runtime_signature', runtime_signature,
        'payload_owner', 'index_relation',
        'lifecycle', 'postgresql_index',
        'atom_space', atom_space,
        'scoring_profile', scoring_profile,
        'semantic_configuration_ready',
            semantic_configuration_error IS NULL
            AND model_id IS NOT NULL
            AND effective_model_path IS NOT NULL
            AND atom_space IS NOT NULL
            AND scoring_profile IS NOT NULL
            AND runtime_signature IS NOT NULL
    );
END;
$$;

COMMENT ON FUNCTION ii42_index_options_internal(regclass) IS
$ii42_comment$
Resolve the single relation-owned ii42 index contract and, when sae=true, the
model checkout used to build its unified posting payload. It never creates or
discovers an external generation or sidecar.
$ii42_comment$;

CREATE FUNCTION ii42_index_options(index_name regclass)
RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    caller_name name;
    source_table regclass;
    source_row_security boolean := false;
    relation_kind "char";
    access_method name;
BEGIN
    SELECT
        relation.relkind,
        access_method.amname,
        indexed.indrelid::regclass,
        source.relrowsecurity
    INTO
        relation_kind,
        access_method,
        source_table,
        source_row_security
    FROM pg_catalog.pg_class AS relation
    LEFT JOIN pg_catalog.pg_am AS access_method
      ON access_method.oid = relation.relam
    LEFT JOIN pg_catalog.pg_index AS indexed
      ON indexed.indexrelid = relation.oid
    LEFT JOIN pg_catalog.pg_class AS source
      ON source.oid = indexed.indrelid
    WHERE relation.oid = index_name::oid;

    IF source_table IS NULL THEN
        RAISE EXCEPTION 'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;

    caller_name := NULLIF(
        pg_catalog.current_setting('role', true),
        'none'
    );
    caller_name := COALESCE(caller_name, session_user::name);
    IF NOT pg_catalog.has_table_privilege(
        caller_name,
        source_table,
        'SELECT'
    ) THEN
        RAISE EXCEPTION
            'permission denied for ii42 index %',
            index_name
            USING ERRCODE = 'insufficient_privilege',
                HINT = 'Grant SELECT on the indexed relation.';
    END IF;

    IF source_row_security THEN
        RAISE EXCEPTION
            'ii42 search does not support row-level security on relation %',
            source_table
            USING ERRCODE = 'feature_not_supported',
                DETAIL =
                    'Filtering an already ranked top-k result cannot preserve '
                    || 'correct row-level-security ranking semantics.',
                HINT =
                    'Use a non-RLS search table or a security-filtered '
                    || 'materialized search relation.';
    END IF;

    IF relation_kind = 'I' THEN
        IF access_method IS DISTINCT FROM 'ii42' THEN
            RAISE EXCEPTION
                'index % must use ii42 access method, got %',
                index_name,
                access_method;
        END IF;
        RAISE EXCEPTION
            'ii42 partitioned parent index % has no physical generation',
            index_name
            USING ERRCODE = 'feature_not_supported',
                HINT =
                    'Inspect ii42_index_status(...) for the explicit blocker '
                    || 'and child index inventory.';
    END IF;

    RETURN ii42_index_options_internal(index_name);
END;
$$;

COMMENT ON FUNCTION ii42_index_options(regclass) IS
$ii42_comment$
Describe the unified ii42 index contract. index_type is bm25s or bm25s_sae,
sae_enabled is the authoritative query and lifecycle route, and
sae_route_source records explicit or default selection. For sae=true,
model_path overrides ii42.sae_model_path; remaining model identities are read
from the checkout manifest. The identity map and unified posting payload are
owned by one index relation and share one PostgreSQL index lifecycle.
$ii42_comment$;

CREATE FUNCTION ii42_index_runtime_options_internal(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    runtime_plan jsonb;
    manifest jsonb;
BEGIN
    options := ii42_index_options_internal(index_name);
    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION 'index % must use ii42 access method', index_name;
    END IF;
    IF NOT COALESCE((options->>'sae_enabled')::boolean, false) THEN
        RAISE EXCEPTION 'index % is not SAE-enabled', index_name;
    END IF;
    IF NULLIF(options->>'semantic_configuration_error', '') IS NOT NULL THEN
        RAISE EXCEPTION '%', options->>'semantic_configuration_error';
    END IF;

    runtime_plan := ii42_index_runtime_plan_internal(
        options->>'model_path'
    );
    manifest := runtime_plan->'manifest';
    IF manifest->>'model_id' <> options->>'model'
        OR runtime_plan->>'atom_space' <> options->>'atom_space'
        OR runtime_plan->>'scoring_profile'
            <> options->>'scoring_profile' THEN
        RAISE EXCEPTION
            'ii42 index and checkout runtime identities do not match';
    END IF;

    RETURN runtime_plan || jsonb_build_object(
        'index', options,
        'loader_status', CASE
            WHEN runtime_plan->>'runtime' = 'onnxruntime'
                THEN ii42_runtime_loader_status()
            ELSE NULL
        END
    );
END;
$$;

COMMENT ON FUNCTION ii42_index_runtime_options_internal(regclass) IS
'Internal validated runtime contract for a semantic-enabled ii42 index.';

CREATE FUNCTION ii42_encode_text_internal(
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
    runtime_signature text;
    generation_signature text;
    query_spec jsonb;
    onnx_result jsonb;
    atom_ids int4[];
    atom_weights real[];
    index_owner_is_superuser boolean := false;
BEGIN
    IF NULLIF(input_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 model input text must not be empty';
    END IF;

    /*
     * This helper runs with extension-owner privileges so it can reach the
     * bounded runtime service. Preserve the product API's source-table ACL
     * boundary even when the helper is invoked directly.
     */
    PERFORM ii42_index_options(index_name);

    runtime_config := ii42_index_runtime_options_internal(index_name);
    manifest := runtime_config->'manifest';
    runtime := runtime_config->>'runtime';
    runtime_signature := runtime_config#>>'{index,runtime_signature}';
    generation_signature :=
        ii42_index_generation_signature_internal(index_name);
    IF generation_signature IS NOT NULL
        AND generation_signature IS DISTINCT FROM runtime_signature THEN
        RAISE EXCEPTION
            'ii42 index generation does not match the configured model'
            USING DETAIL = format(
                'generation signature %s, runtime signature %s',
                COALESCE(NULLIF(generation_signature, ''), '<missing>'),
                runtime_signature
            ),
            HINT =
                'REINDEX the ii42 index after changing model_path, the '
                || 'default model checkout, or any model artifact.';
    END IF;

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
                    || 'semantic-enabled index as a superuser, then grant ordinary '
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

COMMENT ON FUNCTION ii42_encode_text_internal(regclass, text) IS
'Internal single-text encoder used by the latency-sensitive ii42 query path.';

CREATE FUNCTION ii42_encode_document_batch_internal(
    index_name regclass,
    input_texts text[]
)
RETURNS TABLE(
    row_ordinal int4,
    atom_ids int4[],
    atom_weights real[]
)
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    runtime_config jsonb;
    manifest jsonb;
    runtime text;
    runtime_signature text;
    generation_signature text;
    encoded jsonb;
    onnx_result jsonb;
    result_item jsonb;
    input_count int4;
    max_batch_size int4;
    chunk_start int4;
    chunk_end int4;
    chunk_count int4;
    batch_offset int4;
    caller_name name;
    index_owner name;
    index_owner_is_superuser boolean := false;
BEGIN
    IF array_ndims(input_texts) IS DISTINCT FROM 1
        OR array_lower(input_texts, 1) IS DISTINCT FROM 1
        OR cardinality(input_texts) IS NULL
        OR cardinality(input_texts) = 0 THEN
        RAISE EXCEPTION
            'ii42 model input batch must be a non-empty one-dimensional array';
    END IF;
    /*
     * Build/rebuild callers must own the index. Query roles use the bounded
     * single-text path and cannot turn this helper into a bulk inference API.
     */
    PERFORM ii42_index_options(index_name);
    caller_name := NULLIF(
        pg_catalog.current_setting('role', true),
        'none'
    );
    caller_name := COALESCE(caller_name, session_user::name);
    SELECT r.rolname, r.rolsuper
    INTO index_owner, index_owner_is_superuser
    FROM pg_catalog.pg_class AS c
    JOIN pg_catalog.pg_roles AS r
      ON r.oid = c.relowner
    WHERE c.oid = index_name;
    IF index_owner IS NULL
        OR NOT pg_catalog.pg_has_role(
            caller_name,
            index_owner,
            'USAGE'
        ) THEN
        RAISE EXCEPTION
            'permission denied for ii42 batch encoder on index %',
            index_name
            USING ERRCODE = 'insufficient_privilege',
                HINT =
                    'Batch encoding is reserved for the index owner during '
                    || 'build, REINDEX, and lifecycle maintenance.';
    END IF;

    input_count := cardinality(input_texts);
    FOR row_ordinal IN 1..input_count LOOP
        IF NULLIF(input_texts[row_ordinal], '') IS NULL THEN
            RAISE EXCEPTION
                'ii42 model input text % must not be null or empty',
                row_ordinal;
        END IF;
    END LOOP;

    runtime_config := ii42_index_runtime_options_internal(index_name);
    manifest := runtime_config->'manifest';
    runtime := runtime_config->>'runtime';
    runtime_signature := runtime_config#>>'{index,runtime_signature}';
    generation_signature :=
        ii42_index_generation_signature_internal(index_name);
    IF generation_signature IS NOT NULL
        AND generation_signature IS DISTINCT FROM runtime_signature THEN
        RAISE EXCEPTION
            'ii42 index generation does not match the configured model'
            USING DETAIL = format(
                'generation signature %s, runtime signature %s',
                COALESCE(NULLIF(generation_signature, ''), '<missing>'),
                runtime_signature
            ),
            HINT =
                'REINDEX the ii42 index after changing model_path, the '
                || 'default model checkout, or any model artifact.';
    END IF;

    IF runtime = 'mock' THEN
        FOR row_ordinal IN 1..input_count LOOP
            encoded := ii42_encode_text_internal(
                index_name,
                input_texts[row_ordinal]
            );
            SELECT array_agg(value::int4 ORDER BY ordinality)
            INTO atom_ids
            FROM jsonb_array_elements_text(encoded->'atoms')
                WITH ORDINALITY AS atom(value, ordinality);
            SELECT array_agg(value::real ORDER BY ordinality)
            INTO atom_weights
            FROM jsonb_array_elements_text(encoded->'weights')
                WITH ORDINALITY AS weight(value, ordinality);
            RETURN NEXT;
        END LOOP;
        RETURN;
    END IF;
    IF runtime <> 'onnxruntime' THEN
        RAISE EXCEPTION 'unsupported ii42 model runtime: %', runtime;
    END IF;

    IF index_owner_is_superuser IS DISTINCT FROM true THEN
        RAISE EXCEPTION
            'ONNX-backed ii42 model index % must be owned by a superuser',
            index_name
            USING HINT =
                'Create the semantic-enabled index as a superuser before '
                || 'using the product query or maintenance surface.';
    END IF;

    max_batch_size := LEAST(
        32,
        GREATEST(
            1,
            COALESCE(
                NULLIF(manifest#>>'{runtime_parameters,max_batch_size}', '')::int4,
                32
            )
        )
    );
    chunk_start := 1;
    WHILE chunk_start <= input_count LOOP
        chunk_end := LEAST(
            input_count,
            chunk_start + max_batch_size - 1
        );
        chunk_count := chunk_end - chunk_start + 1;
        onnx_result := ii42_runtime_service_document_atoms_batch(
            runtime_config->>'model_path',
            input_texts[chunk_start:chunk_end]
        );
        IF jsonb_typeof(onnx_result->'results') <> 'array'
            OR jsonb_array_length(onnx_result->'results') <> chunk_count THEN
            RAISE EXCEPTION
                'ONNX runtime batch result count does not match its input';
        END IF;

        FOR batch_offset IN 0..chunk_count - 1 LOOP
            result_item := onnx_result->'results'->batch_offset;
            IF jsonb_typeof(result_item->'atoms') <> 'array'
                OR jsonb_typeof(result_item->'weights') <> 'array' THEN
                RAISE EXCEPTION
                    'ONNX runtime batch row % has invalid atom arrays',
                    chunk_start + batch_offset;
            END IF;
            SELECT array_agg(value::int4 ORDER BY ordinality)
            INTO atom_ids
            FROM jsonb_array_elements_text(result_item->'atoms')
                WITH ORDINALITY AS atom(value, ordinality);
            SELECT array_agg(value::real ORDER BY ordinality)
            INTO atom_weights
            FROM jsonb_array_elements_text(result_item->'weights')
                WITH ORDINALITY AS weight(value, ordinality);
            IF cardinality(atom_ids) = 0
                OR cardinality(atom_ids) <> cardinality(atom_weights) THEN
                RAISE EXCEPTION
                    'ii42 model runtime returned invalid batch row %',
                    chunk_start + batch_offset;
            END IF;
            row_ordinal := chunk_start + batch_offset;
            RETURN NEXT;
        END LOOP;
        chunk_start := chunk_end + 1;
    END LOOP;
END;
$$;

COMMENT ON FUNCTION ii42_encode_document_batch_internal(regclass, text[]) IS
'Internal document batch encoder used only by ii42 index build, REINDEX, and lifecycle rebuild operations.';

CREATE FUNCTION ii42_index_semantic_query_internal(
    index_name regclass,
    query_atoms int4[],
    query_weights real[],
    k int4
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
AS 'MODULE_PATHNAME', 'ii42_index_semantic_query_internal'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_semantic_query_internal(
    regclass,
    int4[],
    real[],
    int4
) IS
'Internal scorer over the unified posting payload owned by the active ii42 index generation.';

CREATE FUNCTION ii42_search_semantic_internal(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 20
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
    source_table regclass;
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 semantic query k must be positive';
    END IF;
    IF NULLIF(query_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 semantic query text must not be empty';
    END IF;
    encoded := ii42_encode_text_internal(index_name, query_text);
    SELECT array_agg(value::int4 ORDER BY ordinality)
    INTO query_atoms
    FROM jsonb_array_elements_text(encoded->'atoms')
        WITH ORDINALITY AS atom(value, ordinality);
    SELECT array_agg(value::real ORDER BY ordinality)
    INTO query_weights
    FROM jsonb_array_elements_text(encoded->'weights')
        WITH ORDINALITY AS weight(value, ordinality);

    SELECT indrelid::regclass
    INTO source_table
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;
    IF source_table IS NULL THEN
        RAISE EXCEPTION 'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;

    RETURN QUERY EXECUTE format(
        'SELECT '
        || 'q.rank, q.ctid, q.doc_ord, q.score, q.selected_terms, '
        || 'q.candidate_docs, q.scored_docs, '
        || 'q.generator_entry_visits, q.generator_decoded_postings, '
        || 'q.candidate_postings, q.rerank_binary_steps, '
        || 'q.rerank_slice_hits, q.rerank_score_terms, '
        || 'q.rerank_doc_terms, q.memory_bytes '
        || 'FROM ii42_index_semantic_query_internal($1, $2, $3, $4) AS q '
        || 'JOIN %s AS source ON source.ctid = q.ctid '
        || 'ORDER BY q.rank',
        source_table
    ) USING index_name, query_atoms, query_weights, k;
END;
$$;

COMMENT ON FUNCTION ii42_search_semantic_internal(
    regclass,
    text,
    int4
) IS
$ii42_comment$
Internal model-backed executor for ii42_search. Encoding, unified posting payload,
document ordinals, and physical TIDs all come from the active ii42 index
generation. Joining the source relation by ctid filters rows deleted since the
last eventual rebuild without a separate identity or overlay lifecycle.
$ii42_comment$;

CREATE FUNCTION ii42_index_status(index_name regclass)
RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    details jsonb;
    generation jsonb;
    caller_name name;
    relation_kind "char";
    access_method name;
    source_table regclass;
    source_row_security boolean := false;
    partition_children jsonb;
    runtime_signature text;
    runtime_signature_error text;
    artifact_validation_error text;
    signature_matches boolean := true;
    index_valid boolean := false;
    index_ready boolean := false;
    query_ready boolean := false;
    blocker text := 'none';
BEGIN
    SELECT
        relation.relkind,
        access_method.amname,
        indexed.indrelid::regclass,
        source.relrowsecurity,
        indexed.indisvalid,
        indexed.indisready
    INTO
        relation_kind,
        access_method,
        source_table,
        source_row_security,
        index_valid,
        index_ready
    FROM pg_catalog.pg_class AS relation
    LEFT JOIN pg_catalog.pg_am AS access_method
      ON access_method.oid = relation.relam
    LEFT JOIN pg_catalog.pg_index AS indexed
      ON indexed.indexrelid = relation.oid
    LEFT JOIN pg_catalog.pg_class AS source
      ON source.oid = indexed.indrelid
    WHERE relation.oid = index_name::oid;

    IF relation_kind = 'I' THEN
        IF access_method IS DISTINCT FROM 'ii42' THEN
            RAISE EXCEPTION
                'index % must use ii42 access method, got %',
                index_name,
                access_method;
        END IF;
        caller_name := NULLIF(
            pg_catalog.current_setting('role', true),
            'none'
        );
        caller_name := COALESCE(caller_name, session_user::name);
        IF NOT pg_catalog.has_table_privilege(
            caller_name,
            source_table,
            'SELECT'
        ) THEN
            RAISE EXCEPTION 'permission denied for ii42 index %', index_name
                USING ERRCODE = 'insufficient_privilege',
                    HINT = 'Grant SELECT on the indexed relation.';
        END IF;
        IF source_row_security THEN
            RAISE EXCEPTION
                'ii42 search does not support row-level security on relation %',
                source_table
                USING ERRCODE = 'feature_not_supported',
                    DETAIL =
                        'Filtering an already ranked top-k result cannot '
                        || 'preserve correct row-level-security ranking '
                        || 'semantics.',
                    HINT =
                        'Use a non-RLS search table or a security-filtered '
                        || 'materialized search relation.';
        END IF;

        WITH RECURSIVE descendants AS (
            SELECT inheritance.inhrelid
            FROM pg_catalog.pg_inherits AS inheritance
            WHERE inheritance.inhparent = index_name::oid
            UNION ALL
            SELECT inheritance.inhrelid
            FROM descendants
            JOIN pg_catalog.pg_inherits AS inheritance
              ON inheritance.inhparent = descendants.inhrelid
        )
        SELECT COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'index_name', child.oid::regclass::text,
                    'source_table', child_index.indrelid::regclass::text,
                    'index_valid', child_index.indisvalid,
                    'index_ready', child_index.indisready
                )
                ORDER BY child.oid::regclass::text
            ) FILTER (WHERE child.relkind = 'i'),
            '[]'::jsonb
        )
        INTO partition_children
        FROM descendants
        JOIN pg_catalog.pg_class AS child
          ON child.oid = descendants.inhrelid
        LEFT JOIN pg_catalog.pg_index AS child_index
          ON child_index.indexrelid = child.oid;

        RETURN jsonb_build_object(
            'api_version', 'ii42_index_v1',
            'index_name', index_name::text,
            'index_type', 'partitioned_ii42_unsupported',
            'sae_enabled', NULL,
            'query_ready', false,
            'blocker', 'partitioned_parent_not_supported',
            'index_valid', index_valid,
            'index_ready', index_ready,
            'options', NULL,
            'details', jsonb_build_object(
                'partitioned_parent', true,
                'source_table', source_table::text,
                'child_indexes', partition_children
            ),
            'generation', NULL,
            'runtime_signature', NULL,
            'runtime_signature_matches', false,
            'status_error',
                'partitioned parent indexes do not own one globally ranked '
                || 'ii42 generation'
        );
    END IF;

    options := ii42_index_options(index_name);
    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            options->>'access_method';
    END IF;

    IF COALESCE((options->>'sae_enabled')::boolean, false)
        AND NULLIF(options->>'model_path', '') IS NOT NULL THEN
        BEGIN
            PERFORM ii42_index_checkout_validate_internal(
                options->>'model_path'
            );
        EXCEPTION WHEN others THEN
            artifact_validation_error := SQLERRM;
        END;
    END IF;

    SELECT to_jsonb(detail_row)
    INTO details
    FROM ii42_index_details(index_name) AS detail_row;

    SELECT indisvalid, indisready
    INTO index_valid, index_ready
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;

    BEGIN
        generation := ii42_index_generation_status_internal(index_name);
    EXCEPTION WHEN others THEN
        generation := jsonb_build_object('error', SQLERRM);
    END;

    runtime_signature := options->>'runtime_signature';
    runtime_signature_error := options->>'semantic_configuration_error';
    signature_matches := runtime_signature IS NOT NULL
        AND runtime_signature = generation->>'contract_signature';

    IF COALESCE((options->>'sae_enabled')::boolean, false) THEN
        query_ready := index_valid
            AND index_ready
            AND artifact_validation_error IS NULL
            AND COALESCE(
                (options->>'semantic_configuration_ready')::boolean,
                false
            )
            AND COALESCE((generation->>'valid')::boolean, false)
            AND COALESCE(
                (generation#>>'{posting,active}')::boolean,
                false
            )
            AND signature_matches;

        blocker := CASE
            WHEN artifact_validation_error IS NOT NULL
                THEN 'model_artifact_invalid'
            WHEN NOT COALESCE(
                (options->>'semantic_configuration_ready')::boolean,
                false
            ) THEN 'semantic_configuration_unavailable'
            WHEN NOT index_valid OR NOT index_ready
                THEN 'physical_index_not_ready'
            WHEN generation ? 'error' THEN 'generation_status_unavailable'
            WHEN NOT COALESCE((generation->>'valid')::boolean, false)
                THEN 'generation_invalid'
            WHEN NOT COALESCE(
                (generation#>>'{posting,active}')::boolean,
                false
            )
                THEN 'unified_posting_not_ready'
            WHEN NOT signature_matches
                THEN 'runtime_generation_mismatch'
            WHEN NOT query_ready THEN 'semantic_index_not_ready'
            ELSE 'none'
        END;
    ELSE
        query_ready := index_valid
            AND index_ready
            AND COALESCE((generation->>'valid')::boolean, false)
            AND signature_matches;
        blocker := CASE
            WHEN runtime_signature_error IS NOT NULL
                THEN 'generation_contract_unavailable'
            WHEN NOT index_valid OR NOT index_ready
                THEN 'physical_index_not_ready'
            WHEN generation ? 'error' THEN 'generation_status_unavailable'
            WHEN NOT COALESCE((generation->>'valid')::boolean, false)
                THEN 'generation_invalid'
            WHEN NOT signature_matches
                THEN 'runtime_generation_mismatch'
            ELSE 'none'
        END;
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'ii42_index_v1',
        'index_name', index_name::text,
        'index_type', options->>'index_type',
        'sae_enabled', COALESCE(
            (options->>'sae_enabled')::boolean,
            false
        ),
        'query_ready', query_ready,
        'blocker', blocker,
        'index_valid', index_valid,
        'index_ready', index_ready,
        'options', options,
        'details', details,
        'generation', generation,
        'runtime_signature', runtime_signature,
        'runtime_signature_matches', signature_matches,
        'model_artifacts_valid', CASE
            WHEN COALESCE((options->>'sae_enabled')::boolean, false)
                THEN artifact_validation_error IS NULL
            ELSE NULL
        END,
        'status_error', COALESCE(
            generation->>'error',
            artifact_validation_error,
            runtime_signature_error,
            options->>'semantic_configuration_error'
        )
    );
END;
$$;

COMMENT ON FUNCTION ii42_index_status(regclass) IS
$ii42_comment$
Inspect either bm25s or bm25s_sae through one product lifecycle API. The
generation object reports the primary identity/BM25 payload, unified posting
payload, and mutable delta section under one publication and rollback boundary.
$ii42_comment$;

CREATE FUNCTION ii42_index_drop(index_name regclass)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    relation_kind "char";
    access_method name;
    old_index_oid oid := index_name::oid;
    old_index_name text := index_name::text;
    index_schema name;
    index_relation name;
BEGIN
    SELECT relation.relkind, access_method.amname
    INTO relation_kind, access_method
    FROM pg_catalog.pg_class AS relation
    LEFT JOIN pg_catalog.pg_am AS access_method
      ON access_method.oid = relation.relam
    WHERE relation.oid = old_index_oid;

    IF relation_kind = 'I' THEN
        IF access_method IS DISTINCT FROM 'ii42' THEN
            RAISE EXCEPTION
                'index % must use ii42 access method, got %',
                index_name,
                access_method;
        END IF;
        options := jsonb_build_object(
            'access_method', 'ii42',
            'index_type', 'partitioned_ii42_unsupported',
            'sae_enabled', false
        );
    ELSE
        options := ii42_index_options(index_name);
    END IF;
    IF options->>'access_method' IS DISTINCT FROM 'ii42' THEN
        RAISE EXCEPTION
            'index % must use ii42 access method, got %',
            index_name,
            options->>'access_method';
    END IF;

    SELECT namespace.nspname, relation.relname
    INTO index_schema, index_relation
    FROM pg_catalog.pg_class AS relation
    JOIN pg_catalog.pg_namespace AS namespace
      ON namespace.oid = relation.relnamespace
    WHERE relation.oid = old_index_oid;
    IF index_schema IS NULL OR index_relation IS NULL THEN
        RAISE EXCEPTION 'ii42 index % does not exist', old_index_name;
    END IF;

    EXECUTE format('DROP INDEX %I.%I', index_schema, index_relation);
    RETURN jsonb_build_object(
        'api_version', 'ii42_index_v1',
        'operation', 'index_drop',
        'index_name', old_index_name,
        'index_oid', old_index_oid,
        'index_type', options->>'index_type',
        'sae_enabled', COALESCE(
            (options->>'sae_enabled')::boolean,
            false
        ),
        'index_dropped', true,
        'payloads_dropped', CASE
            WHEN COALESCE(
                (options->>'sae_enabled')::boolean,
                false
            ) THEN jsonb_build_array('identity_map', 'unified_posting')
            ELSE jsonb_build_array('bm25s')
        END
    );
END;
$$;

COMMENT ON FUNCTION ii42_index_drop(regclass) IS
$ii42_comment$
Drop either bm25s or bm25s_sae through one lifecycle API. All payloads are
owned by the physical index relation, so PostgreSQL DROP INDEX performs the
complete teardown without sidecar cleanup.
$ii42_comment$;

-- Keep direct runtime and historical payload tooling outside the application
-- privilege surface. The extension owner and superusers retain access for
-- diagnostics; ordinary roles use ii42_search and relation-owned lifecycle
-- functions only.
REVOKE EXECUTE ON FUNCTION ii42_generation_cache_clear() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_touch_maintenance() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_maintain_due(integer) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_try_maintenance_lock(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_maintenance_unlock(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_maintenance_lock_held(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_query(
    bytea, int4[], real[], int4, tid[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_query_relation_delta(
    regclass, text, int8, int4[], real[], int4
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_validate(bytea) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_profile(bytea) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_dump_docs(bytea) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_dump_docs_with_ids(bytea)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_unified_payload_query(bytea, text, tid[])
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_query_by_id(
    regclass, text, int4[], real[], int4, tid[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_query_by_id_with_ids(
    regclass, text, int4[], real[], int4, tid[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_build_generation(
    int4, text[], text[], int2[], int4[], int4[], real[], int4[], int4[],
    real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_build_compact_generation(
    int4, int4, int4, int4[], int4[], real[], int4[], int4[], real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_build_generation_from_table(
    regclass, name, name, name, int4, name
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION
ii42_evidence_atom_build_compact_generation_from_table(
    regclass, name, name, name, int4, name
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_evidence_atom_table_status(
    regclass, name, name, name, name
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_unified_payload_query_by_id(
    regclass, text, text, tid[]
) FROM PUBLIC;

REVOKE EXECUTE ON FUNCTION ii42_onnxruntime_probe() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_onnxruntime_query_atoms(text, text)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_onnxruntime_cache_clear() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_onnxruntime_cache_state() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_p2_tokenize_debug(text, text, text, int4)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_status() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_query_atoms(text, text)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_query_atoms_batch(text, text[])
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_service_document_atoms_batch(text, text[])
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_runtime_loader_status() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_checkout_manifest_internal(text)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_checkout_validate_internal(text)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_runtime_plan_internal(text, jsonb)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_options_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_runtime_options_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_runtime_signature_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_generation_signature_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_generation_status_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_encode_text_internal(regclass, text)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_encode_document_batch_internal(
    regclass, text[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_semantic_query_internal(
    regclass, int4[], real[], int4
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_search_semantic_internal(
    regclass, text, int4
) FROM PUBLIC;
