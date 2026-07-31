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
'Unified sparse posting access method for exact BM25 and model-backed search';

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
session-scoped; internal callers that coordinate multiple statements must
release it explicitly from the same backend, including after statement errors.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_maintenance_unlock(regclass) IS
$ii42_comment$
Release the ii42 per-index maintenance lock acquired by
ii42_index_try_maintenance_lock. This is an internal lifecycle coordination
helper for SQL maintenance wrappers and must run in the backend that acquired
the lock.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_maintenance_lock_held(regclass) IS
$ii42_comment$
Return whether the current backend already holds the ii42 per-index maintenance
lock. Worker-facing maintenance helpers use this to enforce their caller-owned
lock contract instead of treating `caller_must_hold_maintenance_lock` as
metadata.
$ii42_comment$;

CREATE FUNCTION ii42_index_generation_status_internal(index_name regclass)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_generation_status_internal_c'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

CREATE FUNCTION ii42_index_semantic_quarantine_internal(
    index_name regclass
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_semantic_quarantine_internal_c'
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

COMMENT ON FUNCTION ii42_index_semantic_quarantine_internal(regclass) IS
$ii42_comment$
Inspect owner-only row identities and bounded retry metadata for semantic
completion quarantine. Application status exposes only aggregate quarantine
counts and lag; this diagnostic is not part of the public search API.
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
    ),
    coverage_input AS (
        SELECT
            (regexp_match(
                raw_state,
                'sae_enabled=(true|false)'
            ))[1]::boolean AS sae_enabled,
            (regexp_match(
                raw_state,
                'shared_preload_available=(true|false)'
            ))[1]::boolean AS shared_available,
            (regexp_match(
                raw_state,
                'shared_preload_resident=(true|false)'
            ))[1]::boolean AS shared_resident,
            (
                (regexp_match(
                    raw_state,
                    'pending_writes=([0-9]+)'
                ))[1]::int8
                + (regexp_match(
                    raw_state,
                    'pending_deletes=([0-9]+)'
                ))[1]::int8
            ) AS pending_total,
            (regexp_match(
                raw_state,
                'shared_lexical_delta_cache_current=(true|false)'
            ))[1]::boolean AS lexical_current,
            (regexp_match(
                raw_state,
                'shared_tombstone_current=(true|false)'
            ))[1]::boolean AS tombstone_current,
            (regexp_match(
                raw_state,
                'shared_unified_delta_cache_current=(true|false)'
            ))[1]::boolean AS unified_current,
            (regexp_match(
                raw_state,
                'pending_writes=([0-9]+)'
            ))[1]::int8 AS pending_writes,
            (regexp_match(
                raw_state,
                'pending_deletes=([0-9]+)'
            ))[1]::int8 AS pending_deletes
        FROM state
    ),
    coverage AS (
        SELECT
            coverage_input.*,
            CASE
                WHEN sae_enabled THEN
                    pending_total = 0 OR unified_current
                ELSE
                    (pending_writes = 0 OR lexical_current)
                    AND (pending_deletes = 0 OR tombstone_current)
            END AS delta_covered
        FROM coverage_input
    )
    SELECT jsonb_build_object(
        'raw_state', raw_state,
        'cache_epoch',
            (regexp_match(raw_state, 'cache_epoch=([0-9]+)'))[1]::int8,
        'sae_enabled',
            (regexp_match(raw_state, 'sae_enabled=(true|false)'))[1]
                ::boolean,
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
            'delta_pressure',
                jsonb_build_object(
                    'estimated_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_estimated_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'active_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_active_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'additional_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_additional_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'projected_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_projected_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'headroom_percent',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_headroom_percent=([0-9]+)'
                            )
                        )[1]::int4,
                    'low_watermark_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_low_watermark_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'high_watermark_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_high_watermark_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'projected_headroom_bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_projected_headroom_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'state',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_pressure_state=([^,]+)'
                            )
                        )[1]
                ),
            'registry',
                jsonb_build_object(
                    'entry_capacity',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_entry_capacity=([0-9]+)'
                            )
                        )[1]::int4,
                    'hash_capacity',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_hash_capacity=([0-9]+)'
                            )
                        )[1]::int4,
                    'test_fill',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_test_registry_fill=([0-9]+)'
                            )
                        )[1]::int4,
                    'oversized_identity_entries',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_oversized_identity_entries=([0-9]+)'
                            )
                        )[1]::int4
                ),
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
            'lexical_delta_cache_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_lexical_delta_cache_entries=([0-9]+)'
                    )
                )[1]::int4,
            'unified_delta_cache_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_cache_entries=([0-9]+)'
                    )
                )[1]::int4,
            'tombstone_entries',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_tombstone_entries=([0-9]+)'
                    )
                )[1]::int4,
            'lexical_delta_cache_current',
                (
                    regexp_match(
                        raw_state,
                        'shared_lexical_delta_cache_current=(true|false)'
                    )
                )[1]::boolean,
            'lexical_delta_cache_loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_lexical_delta_cache_loading=(true|false)'
                    )
                )[1]::boolean,
            'unified_delta_cache_current',
                (
                    regexp_match(
                        raw_state,
                        'shared_unified_delta_cache_current=(true|false)'
                    )
                )[1]::boolean,
            'unified_delta_cache_loading',
                (
                    regexp_match(
                        raw_state,
                        'shared_unified_delta_cache_loading=(true|false)'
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
            'unified_delta_admission_misses',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_admission_misses=([0-9]+)'
                    )
                )[1]::int8,
            'unified_delta_admission_miss_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_admission_miss_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'unified_delta_full_publishes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_full_publishes=([0-9]+)'
                    )
                )[1]::int8,
            'unified_delta_incremental',
                jsonb_build_object(
                    'publishes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_publishes=([0-9]+)'
                            )
                        )[1]::int8,
                    'records',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_records=([0-9]+)'
                            )
                        )[1]::int8,
                    'bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'timing_samples',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_timing_samples=([0-9]+)'
                            )
                        )[1]::int8,
                    'last_publish_us',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_last_publish_us=([0-9]+)'
                            )
                        )[1]::int8,
                    'max_publish_us',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_max_publish_us=([0-9]+)'
                            )
                        )[1]::int8,
                    'last_append_lock_us',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_last_append_lock_us=([0-9]+)'
                            )
                        )[1]::int8,
                    'max_append_lock_us',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_unified_delta_incremental_max_append_lock_us=([0-9]+)'
                            )
                        )[1]::int8
                ),
            'unified_delta_max_chain_depth',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_max_chain_depth=([0-9]+)'
                    )
                )[1]::int4,
            'unified_delta_current_chain_depth',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_current_chain_depth=([0-9]+)'
                    )
                )[1]::int4,
            'unified_delta_current_segment_records',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_current_segment_records=([0-9]+)'
                    )
                )[1]::int8,
            'unified_delta_current_segment_bytes',
                (
                    regexp_match(
                        raw_state,
                        'shared_preload_unified_delta_current_segment_bytes=([0-9]+)'
                    )
                )[1]::int8,
            'last_unified_delta_admission_miss',
                jsonb_build_object(
                    'index_oid',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_unified_delta_admission_miss_index=([0-9]+)'
                            )
                        )[1]::int8,
                    'bytes',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_unified_delta_admission_miss_bytes=([0-9]+)'
                            )
                        )[1]::int8,
                    'age_ms',
                        (
                            regexp_match(
                                raw_state,
                                'shared_preload_last_unified_delta_admission_miss_age_ms=(-?[0-9]+)'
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
                )[1]::int8,
            'work_hint_sequence',
                (
                    regexp_match(
                        raw_state,
                        'work_hint_sequence=([0-9]+)'
                    )
                )[1]::int8,
            'work_hint_overflows',
                (
                    regexp_match(
                        raw_state,
                        'work_hint_overflows=([0-9]+)'
                    )
                )[1]::int8,
            'work_hints_consumed',
                (
                    regexp_match(
                        raw_state,
                        'work_hints_consumed=([0-9]+)'
                    )
                )[1]::int8,
            'generation_wait_prepares',
                (
                    regexp_match(
                        raw_state,
                        'generation_wait_prepares=([0-9]+)'
                    )
                )[1]::int8,
            'generation_wait_sleeps',
                (
                    regexp_match(
                        raw_state,
                        'generation_wait_sleeps=([0-9]+)'
                    )
                )[1]::int8,
            'generation_wait_timeouts',
                (
                    regexp_match(
                        raw_state,
                        'generation_wait_timeouts=([0-9]+)'
                    )
                )[1]::int8,
            'generation_wait_interrupts',
                (
                    regexp_match(
                        raw_state,
                        'generation_wait_interrupts=([0-9]+)'
                    )
                )[1]::int8,
            'generation_wait_broadcasts',
                (
                    regexp_match(
                        raw_state,
                        'generation_wait_broadcasts=([0-9]+)'
                    )
                )[1]::int8,
            'pending_maintenance_hint_entries',
                (
                    regexp_match(
                        raw_state,
                        'pending_maintenance_hint_entries=([0-9]+)'
                    )
                )[1]::int4,
            'pending_preload_hint_entries',
                (
                    regexp_match(
                        raw_state,
                        'pending_preload_hint_entries=([0-9]+)'
                    )
                )[1]::int4,
            'maintenance_reconcile_age_ms',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_age_ms=(-?[0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_age_ms',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_age_ms=(-?[0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_requested',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_requested=(true|false)'
                    )
                )[1]::boolean,
            'preload_reconcile_requested',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_requested=(true|false)'
                    )
                )[1]::boolean,
            'maintenance_reconcile_running',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_running=(true|false)'
                    )
                )[1]::boolean,
            'preload_reconcile_running',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_running=(true|false)'
                    )
                )[1]::boolean,
            'maintenance_reconcile_count',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_count=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_last_rows',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_last_rows=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_last_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_last_duration_us=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_reconcile_max_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_reconcile_max_duration_us=([0-9]+)'
                    )
                )[1]::int8,
            'maintenance_last_served_index_oid',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_last_served_index_oid=([0-9]+)'
                    )
                )[1]::oid,
            'maintenance_service_count',
                (
                    regexp_match(
                        raw_state,
                        'maintenance_service_count=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_count',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_count=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_last_rows',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_last_rows=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_last_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_last_duration_us=([0-9]+)'
                    )
                )[1]::int8,
            'preload_reconcile_max_duration_us',
                (
                    regexp_match(
                        raw_state,
                        'preload_reconcile_max_duration_us=([0-9]+)'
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
                            'shared_lexical_delta_cache_current=(true|false)'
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
            'unified_delta_covered',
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
                    ) = 0
                    OR (
                        regexp_match(
                            raw_state,
                            'shared_unified_delta_cache_current=(true|false)'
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
                            'shared_lexical_delta_cache_current=(true|false)'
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
            'unified_delta_publish_due',
                (
                    coverage.sae_enabled
                    AND coverage.shared_available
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
                    AND NOT (
                        regexp_match(
                            raw_state,
                            'shared_unified_delta_cache_current=(true|false)'
                        )
                    )[1]::boolean
                ),
            'covered_delta_query_complete',
                (
                    (
                        (coverage.sae_enabled AND coverage.shared_available)
                        OR (
                            NOT coverage.sae_enabled
                            AND coverage.shared_resident
                        )
                    )
                    AND coverage.delta_covered
                ),
            'covered_delta_fold_due',
                (
                    (
                        (coverage.sae_enabled AND coverage.shared_available)
                        OR (
                            NOT coverage.sae_enabled
                            AND coverage.shared_resident
                        )
                    )
                    AND coverage.pending_total > 0
                    AND coverage.delta_covered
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
                            'shared_preload_lexical_delta_cache_entries=([0-9]+)'
                        )
                    )[1]::int4,
                    0
                ) > 0
                OR COALESCE(
                    (
                        regexp_match(
                            raw_state,
                            'shared_preload_unified_delta_cache_entries=([0-9]+)'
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
                    coverage.shared_available
                    AND (
                        coverage.sae_enabled
                        OR coverage.shared_resident
                    )
                    AND coverage.pending_total > 0
                    AND NOT coverage.delta_covered
                )
        )
    )
    FROM state, details, coverage;
$$;

COMMENT ON FUNCTION ii42_generation_cache_state_json(regclass) IS
'Return structured generation, mutable lexical cache, and shared-preload state for operator checks and schedulers.';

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
                      #>>'{shared_holder_effective,unified_delta_publish_due}'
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
                  #>>'{shared_holder_effective,unified_delta_publish_due}'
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
LANGUAGE C STABLE PARALLEL SAFE
ROWS 100;

CREATE FUNCTION ii42_query_tokens(
    index_name regclass,
    query_tokens text[],
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
AS 'MODULE_PATHNAME', 'ii42_search_tokens'
LANGUAGE C STABLE PARALLEL SAFE
ROWS 100;

CREATE FUNCTION ii42_field_aware_query_tokens(
    index_name regclass,
    query_tokens text[],
    field_names text[],
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
)
RETURNS SETOF ii42_result_hit
AS 'MODULE_PATHNAME', 'ii42_field_aware_query_tokens'
LANGUAGE C STABLE PARALLEL SAFE
ROWS 100;

CREATE FUNCTION ii42_field_aware_query(
    index_name regclass,
    query_text text,
    field_names text[],
    weights real[] DEFAULT NULL,
    k int4 DEFAULT 10
)
RETURNS SETOF ii42_result_hit
LANGUAGE SQL STABLE PARALLEL SAFE
ROWS 100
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
LANGUAGE C STABLE PARALLEL SAFE
ROWS 100;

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
ROWS 100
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
        'runtime_service', ii42_runtime_service_status()
    )
    FROM probe, build
$$;

COMMENT ON FUNCTION ii42_runtime_loader_status() IS
'Inspect optional runtime loader availability for semantic-enabled query execution.';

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

CREATE FUNCTION ii42_checkout_manifest_signature_internal(
    manifest jsonb
)
RETURNS text
AS 'MODULE_PATHNAME', 'ii42_checkout_manifest_signature_internal_c'
LANGUAGE C IMMUTABLE PARALLEL SAFE STRICT;

COMMENT ON FUNCTION ii42_checkout_manifest_signature_internal(jsonb) IS
'Internal canonical SHA-256 identity for one validated checkout manifest.';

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
    checkout_signature text;
BEGIN
    IF NULLIF(checkout_path, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 checkout path must not be empty';
    END IF;
    runtime_overrides := COALESCE(runtime_overrides, '{}'::jsonb);
    IF jsonb_typeof(runtime_overrides) <> 'object' THEN
        RAISE EXCEPTION 'ii42 runtime overrides must be a JSON object';
    END IF;

    manifest := ii42_index_checkout_manifest_internal(checkout_path);
    checkout_signature :=
        ii42_checkout_manifest_signature_internal(manifest);
    IF manifest ? 'runtime_parameters'
        AND jsonb_typeof(manifest->'runtime_parameters') <> 'object' THEN
        RAISE EXCEPTION 'ii42 runtime_parameters must be a JSON object';
    END IF;

    runtime := manifest->>'runtime';
    encoder_relpath := manifest#>>'{artifacts,query_encoder,path}';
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
    runtime_service := ii42_runtime_service_status();
    runtime_error := CASE
        WHEN runtime IS DISTINCT FROM 'onnxruntime' THEN
            format('unsupported ii42 runtime: %s', runtime)
        WHEN runtime_address_type <> 'server_local_artifact' THEN
            'ONNX Runtime requires a server-local encoder artifact'
        WHEN ii42_onnxruntime_build_info() NOT LIKE 'enabled:%' THEN
            'ONNX Runtime execution is not linked in this ii42 build'
        WHEN COALESCE(
            (runtime_service->>'ready_for_text_encoding')::boolean,
            false
        ) THEN NULL
        ELSE 'ii42 runtime service is not ready for text encoding'
    END;

    RETURN jsonb_build_object(
        'model_id', manifest->>'model_id',
        'model_path', checkout_path,
        'manifest', manifest,
        'checkout_signature', checkout_signature,
        'runtime', runtime,
        'runtime_abi', manifest->>'runtime_abi',
        'model_format', manifest->>'model_format',
        'runtime_provider', 'ii42_runtime_service',
        'runtime_service', runtime_service,
        'runtime_address', runtime_address,
        'runtime_address_type', runtime_address_type,
        'runtime_parameters', runtime_parameters,
        'runtime_io', manifest->'runtime_io',
        'runtime_output', manifest->'runtime_output',
        'atom_space', manifest#>>'{index_compatibility,atom_space}',
        'scoring_profile',
            manifest#>>'{index_compatibility,scoring}',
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
    checkout_signature text;
    generation_signature text;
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
    checkout_signature := runtime_config->>'checkout_signature';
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

    IF runtime = 'onnxruntime' THEN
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
        IF onnx_result->>'checkout_signature'
            IS DISTINCT FROM checkout_signature THEN
            RAISE EXCEPTION
                'ii42 model checkout changed during query encoding'
                USING DETAIL = format(
                    'expected checkout signature %s, worker used %s',
                    COALESCE(checkout_signature, '<missing>'),
                    COALESCE(
                        onnx_result->>'checkout_signature',
                        '<missing>'
                    )
                ),
                HINT =
                    'Publish model checkouts atomically, then retry. REINDEX '
                    || 'the ii42 index before querying a new checkout.';
        END IF;
        IF ii42_index_runtime_signature_internal(index_name)
            IS DISTINCT FROM runtime_signature THEN
            RAISE EXCEPTION
                'ii42 model contract changed during query encoding'
                USING HINT =
                    'Retry after the checkout update completes, then REINDEX '
                    || 'the ii42 index before querying the new model.';
        END IF;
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
        'runtime_signature', runtime_signature,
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
    checkout_signature text;
    generation_signature text;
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
    checkout_signature := runtime_config->>'checkout_signature';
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
        IF onnx_result->>'checkout_signature'
            IS DISTINCT FROM checkout_signature THEN
            RAISE EXCEPTION
                'ii42 model checkout changed during batch encoding'
                USING DETAIL = format(
                    'expected checkout signature %s, worker used %s',
                    COALESCE(checkout_signature, '<missing>'),
                    COALESCE(
                        onnx_result->>'checkout_signature',
                        '<missing>'
                    )
                ),
                HINT =
                    'Publish model checkouts atomically, then retry. REINDEX '
                    || 'the ii42 index before using a new checkout.';
        END IF;
        IF ii42_index_runtime_signature_internal(index_name)
            IS DISTINCT FROM runtime_signature THEN
            RAISE EXCEPTION
                'ii42 model contract changed during batch encoding'
                USING HINT =
                    'Retry after the checkout update completes, then REINDEX '
                    || 'the ii42 index before using the new model.';
        END IF;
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
'Internal bounded document batch encoder used by ii42 build, REINDEX, lifecycle rebuild, and mutable SAE DML.';

CREATE FUNCTION ii42_index_semantic_query_internal(
    index_name regclass,
    query_atoms int4[],
    query_weights real[],
    k int4,
    expected_generation_signature text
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
    memory_bytes int8,
    overlay_full_scan_calls int8,
    overlay_base_docs_scanned int8,
    overlay_delta_docs_scanned int8,
    delta_cache_builds int8,
    delta_cache_hits int8,
    delta_cache_misses int8,
    delta_cache_decoded_postings int8
)
AS 'MODULE_PATHNAME', 'ii42_index_semantic_query_internal'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_semantic_query_internal(
    regclass,
    int4[],
    real[],
    int4,
    text
) IS
'Internal scorer over the unified posting payload, pinned to the generation signature used to encode the query.';

CREATE FUNCTION ii42_index_semantic_query_native_internal(
    index_name regclass,
    query_atoms int4[],
    query_weights real[],
    k int4,
    expected_generation_signature text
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
    memory_bytes int8,
    overlay_full_scan_calls int8,
    overlay_base_docs_scanned int8,
    overlay_delta_docs_scanned int8,
    delta_cache_builds int8,
    delta_cache_hits int8,
    delta_cache_misses int8,
    delta_cache_decoded_postings int8
)
AS 'MODULE_PATHNAME', 'ii42_index_semantic_query_native_internal'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_index_semantic_query_native_internal(
    regclass,
    int4[],
    real[],
    int4,
    text
) IS
'Internal scorer over one convergent mixed-extent posting snapshot, pinned to the runtime signature used to encode the query.';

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
    memory_bytes int8,
    overlay_full_scan_calls int8,
    overlay_base_docs_scanned int8,
    overlay_delta_docs_scanned int8,
    delta_cache_builds int8,
    delta_cache_hits int8,
    delta_cache_misses int8,
    delta_cache_decoded_postings int8
)
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    encoded jsonb;
    query_atoms int4[];
    query_weights real[];
    expected_generation_signature text;
    source_table regclass;
    generation jsonb;
    semantic_executor text;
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
    expected_generation_signature := encoded->>'runtime_signature';
    IF NULLIF(expected_generation_signature, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 query encoder did not return a generation signature';
    END IF;

    SELECT indrelid::regclass
    INTO source_table
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;
    IF source_table IS NULL THEN
        RAISE EXCEPTION 'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;
    generation := ii42_index_generation_status_internal(index_name);
    semantic_executor := CASE
        WHEN generation #>> '{primary,storage}' = 'convergent_segments'
            THEN 'ii42_index_semantic_query_native_internal'
        ELSE 'ii42_index_semantic_query_internal'
    END;

    RETURN QUERY EXECUTE format(
        'SELECT '
        || 'q.rank, q.ctid, q.doc_ord, q.score, q.selected_terms, '
        || 'q.candidate_docs, q.scored_docs, '
        || 'q.generator_entry_visits, q.generator_decoded_postings, '
        || 'q.candidate_postings, q.rerank_binary_steps, '
        || 'q.rerank_slice_hits, q.rerank_score_terms, '
        || 'q.rerank_doc_terms, q.memory_bytes, '
        || 'q.overlay_full_scan_calls, q.overlay_base_docs_scanned, '
        || 'q.overlay_delta_docs_scanned, q.delta_cache_builds, '
        || 'q.delta_cache_hits, q.delta_cache_misses, '
        || 'q.delta_cache_decoded_postings '
        || 'FROM %I('
        || '$1, $2, $3, $4, $5) AS q '
        || 'JOIN %s AS source ON source.ctid = q.ctid '
        || 'ORDER BY q.rank',
        semantic_executor,
        source_table
    ) USING
        index_name,
        query_atoms,
        query_weights,
        k,
        expected_generation_signature;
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
generation. Convergent storage uses the native mixed-extent scorer; legacy
storage keeps the generation payload scorer. Joining the source relation by ctid
filters rows deleted since the last eventual rebuild without a separate identity
or overlay lifecycle.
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
    cache_state jsonb;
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
            'delta_pressure', NULL,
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
    IF generation#>>'{layout,storage}' = 'convergent_segments' THEN
        generation := generation || jsonb_build_object(
            'sealed_docs',
                COALESCE((generation->>'docs')::int8, 0),
            'docs_scope',
                'sealed_generation'
        );
        generation := jsonb_set(
            generation,
            '{delta}',
            COALESCE(generation->'delta', '{}'::jsonb)
                || jsonb_build_object(
                    'upserts',
                        COALESCE(
                            (details->>'pending_writes')::int8,
                            0
                        ),
                    'retirements',
                        COALESCE(
                            (details->>'pending_deletes')::int8,
                            0
                        )
                )
        );
    END IF;
    IF COALESCE((options->>'sae_enabled')::boolean, false) THEN
        BEGIN
            cache_state := ii42_generation_cache_state_json(index_name);
        EXCEPTION WHEN others THEN
            cache_state := NULL;
        END;
    END IF;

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
        'delta_pressure',
            cache_state#>'{shared_preload,delta_pressure}',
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
            WHEN relation_kind = 'I' THEN '[]'::jsonb
            WHEN COALESCE(
                (options->>'sae_enabled')::boolean,
                false
            ) THEN jsonb_build_array(
                'identity_map',
                'unified_posting',
                'mutable_delta',
                'tombstones'
            )
            ELSE jsonb_build_array(
                'bm25s',
                'mutable_delta',
                'tombstones'
            )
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

-- Keep direct runtime, exact rowset, fusion, and internal diagnostics outside
-- the application top-k privilege surface. The extension owner and superusers
-- retain access for diagnostics; application retrieval uses ii42_search.
REVOKE EXECUTE ON FUNCTION ii42_query_ids(
    regclass, int4[], int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_query_tokens(
    regclass, text[], int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_field_aware_query_tokens(
    regclass, text[], text[], real[], int4
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_field_aware_query(
    regclass, text, text[], real[], int4
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_query(
    regclass, text, int4, real[], boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_prepared_query(
    regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_ranked_query(
    ii42_result_prepared_query, int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_ranked_query(
    regclass, text, int4, real[], boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_weighted_query(
    ii42_result_prepared_query, real
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_weighted_query(
    regclass, text, real, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_weighted_queries(
    regclass[], text, real[], boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_field_query(
    text, ii42_result_fusion_weighted_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_field_query(
    text, ii42_result_prepared_query, real
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_field_query(
    text, regclass, text, real, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_field_queries(
    text[], regclass[], text, real[], boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_query_prepared(
    ii42_result_prepared_query, int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_filter_query(
    ii42_result_ranked_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_order_tokens(
    ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_order_tokens(
    ii42_result_ranked_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_order_tokens(
    regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_op_match_prepared_query(
    text[], ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_op_match_prepared_query(
    varchar[], ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_op_match_prepared_query_scalar(
    text, ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_op_match_prepared_query_scalar(
    varchar, ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_prepared_query(
    text[], ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_prepared_query(
    varchar[], ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_prepared_query(
    text, ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_prepared_query(
    varchar, ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_query(
    text[], regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_query(
    varchar[], regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_query(
    text, regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_match_query(
    varchar, regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_prepared_query(
    text[], ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_prepared_query(
    varchar[], ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_prepared_query(
    text, ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_prepared_query(
    varchar, ii42_result_prepared_query
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_query(
    text[], regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_query(
    varchar[], regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_query(
    text, regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_score_query(
    varchar, regclass, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion(
    ii42_result_hit[], real, ii42_result_hit[], real, int4
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion(
    ii42_result_hit[], int4
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_query(
    text[], regclass[], text, real[], int4, int4, real[], boolean, text[],
    boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_query(
    regclass[], text, real[], int4, int4, real[], boolean, text[], boolean,
    boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_query_fields(
    ii42_result_fusion_field_query[], int4, int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_query_weighted(
    ii42_result_fusion_weighted_query[], int4, int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_fusion_query_weighted(
    ii42_result_fusion_weighted_query[], text, int4, int4, real[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_hybrid_candidate(
    text, tid, real, int4, real, text, text
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_hybrid_bm25_candidate(
    text, tid, real, int4, real, text
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_hybrid_vector_candidate(
    text, tid, real, int4, real, text
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_hybrid_bm25_candidates(
    text, regclass, text, real, int4, text, boolean, text[], boolean, boolean
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_hybrid_fuse_candidates(
    ii42_result_hybrid_candidate[], int4, text, real, real
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_generation_cache_clear() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_touch_maintenance() FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_maintain_due(integer) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_try_maintenance_lock(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_maintenance_unlock(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_maintenance_lock_held(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_onnxruntime_probe() FROM PUBLIC;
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
REVOKE EXECUTE ON FUNCTION ii42_checkout_manifest_signature_internal(jsonb)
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
REVOKE EXECUTE ON FUNCTION ii42_index_semantic_quarantine_internal(regclass)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_encode_text_internal(regclass, text)
FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_encode_document_batch_internal(
    regclass, text[]
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_semantic_query_internal(
    regclass, int4[], real[], int4, text
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_index_semantic_query_native_internal(
    regclass, int4[], real[], int4, text
) FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION ii42_search_semantic_internal(
    regclass, text, int4
) FROM PUBLIC;
