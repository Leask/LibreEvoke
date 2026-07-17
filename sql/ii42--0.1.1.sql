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
scheduler calls with worker-driven lexical and semantic posting lifecycle work.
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

CREATE FUNCTION ii42_index_model_delta_status(index_name regclass)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_model_delta_status'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

CREATE FUNCTION ii42_index_model_delta_store(
    index_name regclass,
    payload bytea,
    record_count int4,
    overlay_signature text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_model_delta_store'
LANGUAGE C VOLATILE PARALLEL UNSAFE STRICT;

CREATE FUNCTION ii42_index_model_delta_load(index_name regclass)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_index_model_delta_load'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

CREATE FUNCTION ii42_index_model_delta_load(
    index_name regclass,
    expected_overlay_signature text
)
RETURNS bytea
AS 'MODULE_PATHNAME', 'ii42_index_model_delta_load'
LANGUAGE C STABLE PARALLEL SAFE STRICT;

CREATE FUNCTION ii42_index_model_delta_clear(index_name regclass)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_index_model_delta_clear'
LANGUAGE C VOLATILE PARALLEL UNSAFE STRICT;

COMMENT ON FUNCTION ii42_index_model_delta_status(regclass) IS
$ii42_comment$
Inspect the relation-owned P2 model-delta payload. This payload shares the
index relation, maintenance lock, WAL, and rebuild lifecycle with ordinary
ii42 postings; it is not an independent semantic sidecar.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_model_delta_store(
    regclass,
    bytea,
    int4,
    text
) IS
$ii42_comment$
Publish a signature-bound EATMH model delta into the ii42 index relation.
Mutable semantic maintenance dual-writes the legacy generation row during the
product migration, but relation storage is the preferred scoring authority.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_model_delta_load(regclass, text) IS
$ii42_comment$
Load the relation-owned P2 model delta only when its overlay signature matches
the caller's expected snapshot. The signature fence prevents relation page
updates from being paired with a different SQL identity mapping.
$ii42_comment$;

COMMENT ON FUNCTION ii42_index_model_delta_clear(regclass) IS
'Remove the relation-owned P2 model-delta payload under the ii42 maintenance lifecycle.';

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
              COALESCE(d.delta_records, 0)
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
'Research read-only SAE block-max payload traversal.';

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
'Research compact read-only SAE generation traversal with runtime query dimensions.';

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
'Research read-only SAE v4 impact-head candidate generation with exact doc-vector rerank.';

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

CREATE FUNCTION ii42_sae_generation_create_table(
    schema_name text,
    table_name text
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_sae_generation_create_table'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION ii42_sae_generation_create_table(text, text) IS
'Create the SAE/evidence generation table contract used by model-backed indexes.';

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
'Insert or replace a SAE/evidence generation payload.';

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
'Delete a SAE/evidence generation payload by id.';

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
'List SAE/evidence generations and metadata.';

CREATE FUNCTION ii42_sae_generation_cache_clear()
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_sae_generation_cache_clear'
LANGUAGE C VOLATILE;

COMMENT ON FUNCTION ii42_sae_generation_cache_clear() IS
'Clear the per-backend parsed generation payload cache.';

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
'Encode text through the shared ii42 SAE runtime service using shared-holder model ownership.';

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
        'api_version', 'ii42_model_v1',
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
                    'batch_control', 'runtime_parameters.max_batch_size'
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
                    'output_decoder', 'one merged atom/weight map'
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
'Query a research block-max generation payload by id. When the generation is resident in the shared holder, the backend parses resident bytes before falling back to the durable generation table row.';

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
'Query a research SAE v4 candidate-rerank resident payload by id.';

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

CREATE FUNCTION ii42_model_manifest(
    model_path text
)
RETURNS jsonb
AS 'MODULE_PATHNAME', 'ii42_model_manifest'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_manifest(text) IS
'Read and validate an ii42 server-local model checkout manifest.json.';

CREATE FUNCTION ii42_model_create_table(
    schema_name text,
    table_name text
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_model_create_table'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_create_table(text, text) IS
'Create the ii42 model checkout registry table contract.';

CREATE FUNCTION ii42_model_register(
    model_table regclass,
    model_id text,
    model_path text,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS void
AS 'MODULE_PATHNAME', 'ii42_model_register'
LANGUAGE C VOLATILE PARALLEL UNSAFE;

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
AS 'MODULE_PATHNAME', 'ii42_model_list'
LANGUAGE C STABLE PARALLEL UNSAFE;

COMMENT ON FUNCTION ii42_model_list(regclass) IS
'List registered ii42 model checkouts.';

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

CREATE FUNCTION ii42_index_model_options(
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
            (SELECT value FROM kv WHERE key = 'model' LIMIT 1) AS model,
            (SELECT value FROM kv WHERE key = 'model_path' LIMIT 1)
                AS model_path,
            (SELECT value FROM kv
             WHERE key = 'generation_table' LIMIT 1) AS generation_table,
            (SELECT value FROM kv
             WHERE key = 'generation_id' LIMIT 1) AS generation_id,
            (SELECT value FROM kv WHERE key = 'atom_space' LIMIT 1)
                AS atom_space,
            (SELECT value FROM kv WHERE key = 'scoring_profile' LIMIT 1)
                AS scoring_profile,
            COALESCE(
                (SELECT value::boolean FROM kv
                 WHERE key = 'model_only' LIMIT 1),
                false
            ) AS model_only,
            (SELECT value FROM kv
             WHERE key = 'semantic_overlay_table' LIMIT 1)
                AS semantic_overlay_table,
            (SELECT value FROM kv
             WHERE key = 'semantic_debt_table' LIMIT 1)
                AS semantic_debt_table,
            (SELECT value FROM kv
             WHERE key = 'document_id_column' LIMIT 1)
                AS document_id_column,
            (SELECT value FROM kv
             WHERE key = 'document_identity_table' LIMIT 1)
                AS document_identity_table,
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
        'model_only', (SELECT model_only FROM resolved),
        'semantic_overlay_table',
            (SELECT semantic_overlay_table FROM resolved),
        'semantic_debt_table',
            (SELECT semantic_debt_table FROM resolved),
        'document_id_column',
            (SELECT document_id_column FROM resolved),
        'document_identity_table',
            (SELECT document_identity_table FROM resolved),
        'semantic_maintenance_max_rows',
            (SELECT semantic_maintenance_max_rows FROM resolved),
        'auto_rebuild_semantic_pending_docs',
            (SELECT auto_rebuild_semantic_pending_docs FROM resolved),
        'auto_rebuild_semantic_delta_bytes',
            (SELECT auto_rebuild_semantic_delta_bytes FROM resolved),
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
        'is_model_backed_configured',
            EXISTS (
                SELECT 1
                FROM kv
                WHERE key IN (
                    'model',
                    'model_path',
                    'generation_table',
                    'generation_id',
                    'atom_space',
                    'scoring_profile',
                    'model_only',
                    'semantic_overlay_table',
                    'semantic_debt_table',
                    'document_id_column',
                    'document_identity_table',
                    'semantic_maintenance_max_rows',
                    'auto_rebuild_semantic_pending_docs',
                    'auto_rebuild_semantic_delta_bytes'
                )
            )
    )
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
    indexed_table regclass;
    identity_sync jsonb;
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

    IF NULLIF(options->>'document_identity_table', '') IS NOT NULL THEN
        IF NULLIF(options->>'document_id_column', '') IS NULL THEN
            RAISE EXCEPTION
                'ii42 mutable identity table requires document_id_column';
        END IF;
        SELECT indrelid::regclass
        INTO indexed_table
        FROM pg_catalog.pg_index
        WHERE indexrelid = index_name::oid;
        IF indexed_table IS NULL THEN
            RAISE EXCEPTION
                'ii42 indexed relation could not be resolved for %',
                index_name;
        END IF;
        EXECUTE
            'SELECT ii42_model_mutable_identity_sync($1, $2, $3)'
        INTO identity_sync
        USING
            index_name,
            indexed_table,
            (options->>'document_id_column')::name;
    END IF;

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        PERFORM ii42_index_model_delta_clear(index_name);
        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(index_name);
        PERFORM ii42_sae_generation_delete(
            generation_table,
            semantic_delta_generation_id
        );
    END IF;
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
semantic delta generation. Semantic atoms are maintained through the same shared
sparse-posting lifecycle as lexical debt, so base replacement only updates the
base generation and clears derived semantic delta materialization. When a
mutable identity ledger is configured, publication atomically refreshes it from
the indexed source relation.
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

    -- Keep the encoded payload and identity snapshot on one source version.
    -- SELECT remains available while source DML waits for this transaction.
    EXECUTE format(
        'LOCK TABLE %s IN SHARE ROW EXCLUSIVE MODE',
        source_table
    );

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
$ii42_comment$
Encode a text table through the configured model runtime and publish a
model-backed generation. The function holds SHARE ROW EXCLUSIVE on the source
table through transaction commit so the payload and mutable identity snapshot
cannot diverge. Readers continue while source DML waits.
$ii42_comment$;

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
        PERFORM ii42_index_model_delta_clear(index_name);
        semantic_delta_generation_id :=
            ii42_model_mutable_semantic_delta_generation_id(index_name);
        PERFORM ii42_sae_generation_delete(
            generation_table,
            semantic_delta_generation_id
        );
    END IF;

    RETURN ii42_sae_generation_delete(generation_table, generation_id);
END;
$$;

COMMENT ON FUNCTION ii42_model_generation_delete(regclass) IS
$ii42_comment$
Delete the resident generation payload attached to an ii42 model-backed index.
When the index also has a mutable semantic bridge, the deterministic semantic
delta generation is cleared in the same lifecycle operation so stale semantic
materialization cannot survive base generation deletion. The SQL semantic debt
ledger remains authoritative and is converged by the shared sparse-posting
lifecycle.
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

        IF scoring_artifact IS NOT NULL
           AND scoring_profile = 'p2_unified_sparse_dot_v1' THEN
            scoring_config := jsonb_build_object(
                'api_version', 'ii42_model_v1',
                'profile', scoring_artifact->>'profile',
                'version', scoring_artifact->'version',
                'score_inputs', scoring_artifact->'score_inputs',
                'score', scoring_artifact->'score',
                'document_compiler',
                    scoring_artifact->'document_compiler',
                'query_compiler', scoring_artifact->'query_compiler',
                'tie_break', COALESCE(
                    scoring_artifact->'tie_break',
                    jsonb_build_array('score desc', 'document_id asc')
                ),
                'diagnostics', COALESCE(
                    scoring_artifact->'diagnostics',
                    '[]'::jsonb
                ),
                'dense_runtime_dependency',
                    scoring_artifact->'dense_runtime_dependency'
            );
        ELSIF scoring_artifact IS NOT NULL THEN
            scoring_config := jsonb_build_object(
                'api_version', 'ii42_model_v1',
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
            AND scoring_artifact->>'dense_runtime_dependency' = 'false'
            AND (
                (
                    scoring_profile = 'bm25sae_v1'
                    AND scoring_artifact->'score_inputs' ? 'bm25'
                    AND scoring_artifact->'score_inputs' ? 'sae'
                    AND jsonb_typeof(
                        scoring_artifact->'normalization'
                    ) = 'object'
                    AND jsonb_typeof(scoring_artifact->'weights') = 'object'
                    AND jsonb_typeof(
                        scoring_artifact->'admission_policy'
                    ) = 'object'
                    AND jsonb_typeof(
                        scoring_artifact->'fanout_policy'
                    ) = 'object'
                )
                OR (
                    scoring_profile = 'p2_unified_sparse_dot_v1'
                    AND scoring_artifact->'score_inputs'
                        ? 'lexical_postings'
                    AND scoring_artifact->'score_inputs'
                        ? 'semantic_postings'
                    AND scoring_artifact->>'score'
                        = 'sum(query_impact * document_impact)'
                    AND jsonb_typeof(
                        scoring_artifact->'document_compiler'
                    ) = 'object'
                    AND jsonb_typeof(
                        scoring_artifact->'query_compiler'
                    ) = 'object'
                )
            ),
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
'Return the deployable scoring-profile configuration for an II-42 model-backed index.';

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
'Create the generation build job table used for resumable builder status.';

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
'Record a validated generation build job without publishing a payload.';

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
'Update and return an generation build job progress/status record.';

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
'Return one generation build job record, or all records when job_id is NULL.';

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
This one-call generation build helper records lifecycle state but is not chunk-resumable.
Use the generation build chunk or batch helpers for resumable text-table builds.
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
creates a persistent staging atom table and records the generation build job plan.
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
            'api_version', 'ii42_model_v1',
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
Run one generation build runtime text-table generation chunk. Repeated calls resume from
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
            'api_version', 'ii42_model_v1',
            'batch_runner_skipped', true
        );
    END IF;

    policy := jsonb_build_object(
        'api_version', 'ii42_model_v1',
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
        jsonb_build_object('generation_build_worker_policy', policy)
            || COALESCE(metadata, '{}'::jsonb)
    );

    result := ii42_model_generation_build_job_run_text_chunk(
        job_table,
        job_id,
        max_rows,
        publish_when_complete
    );

    RETURN result || jsonb_build_object(
        'api_version', 'ii42_model_v1',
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
Run one production-oriented generation build text generation worker batch. The SQL encoder
path still calls the model runtime row by row when the runtime lacks a batch
encoder ABI, but this wrapper records batch sizing, failure policy, cleanup
policy, and concurrency semantics in the job metadata.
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
Clean up staging resources for a finished generation build job. The helper
keeps cleanup explicit so operators can inspect staging tables before dropping
them.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_maintenance_contract()
RETURNS jsonb
LANGUAGE SQL IMMUTABLE PARALLEL SAFE
SET search_path FROM CURRENT
AS $$
    SELECT jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'status', 'shared_sparse_lifecycle_contract',
        'goal', 'mutable BM25+SAE index maintenance',
        'lifecycle_model', jsonb_build_object(
            'single_index_maintenance_lifecycle', true,
            'lexical_and_semantic_share_sparse_posting_lifecycle', true,
            'semantic_encoder_queue_owner', 'shared_holder',
            'semantic_encoder_queue_required', true,
            'product_query_encoder_owner', 'shared_runtime_service'
        ),
        'scheduler_model', jsonb_build_object(
            'uses_existing_ii42_maintenance_workers', true,
            'single_scheduler_for_lexical_and_semantic', true,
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
        'product_scope', jsonb_build_object(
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
                'eventual_insert_update_encode_debt_to_sql_ledger',
            'index_am_vacuum_semantic_delete_debt_recording_attached', true,
            'index_am_vacuum_semantic_delete_debt_recording_scope',
                'vacuum_exact_delete_debt_to_sql_ledger',
            'index_am_vacuum_semantic_delete_debt_batch_helper_attached', true,
            'index_am_vacuum_semantic_delete_debt_batch_helper',
                'ii42_model_semantic_debt_record_index_batch',
            'adds_compaction_finalizer', true,
            'adds_shared_semantic_generation_delta', true,
            'lightweight_multi_delta_fold_lifecycle_complete', true,
            'semantic_encoder_queue_owner', 'shared_holder',
            'semantic_encoder_queue_is_only_sae_specific_lifecycle',
                true
        ) || jsonb_build_object(
            'query_time_encoder_integration_path',
                'sql_and_c_spi_shared_runtime_service',
            'c_spi_query_time_encoder_invocation_attached', true,
            'c_spi_query_time_encoder_failure_accounting_attached', true,
            'index_am_owns_query_encoder', false,
            'product_query_model_session_owner',
                'shared_runtime_service',
            'model_artifact_validation_path',
                'manifest_and_generation_publish_contract',
            'stress_coverage_scope',
                'crash_restart_vacuum_concurrency_and_shared_sparse_lifecycle',
            'semantic_delta_hot_path',
                'shared_holder_generation_delta'
        ),
        'next_steps', jsonb_build_array(
            'keep BM25 and SAE on one sparse posting maintenance lifecycle; '
                || 'route all model encoding through the shared holder queue; '
                || 'keep model-specific work at the encoder queue boundary'
        )
    )
$$;

COMMENT ON FUNCTION ii42_model_mutable_maintenance_contract() IS
$ii42_comment$
Return the mutable BM25+model-posting maintenance contract. Model atoms are
weighted sparse postings that share the same ii42 maintenance lifecycle as BM25
tokens. The only model-specific asynchronous boundary is the shared-holder
encoder queue, because only the shared holder may own model sessions for product
query and maintenance paths.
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
Create the mutable lifecycle SQL delta/tombstone overlay table contract. The overlay feeds
the shared sparse posting generation lifecycle; it is not a second native
semantic storage path.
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
        'api_version', 'ii42_model_v1',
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
Upsert one mutable lifecycle semantic delta document into the mutable overlay. Maintenance
publishes these rows through the same shared sparse posting lifecycle as the
lexical path.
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
        'api_version', 'ii42_model_v1',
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
Record one mutable lifecycle tombstone in the mutable overlay. Query helpers use these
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
    relation_model_delta_status jsonb;
    stats record;
BEGIN
    options := ii42_index_model_options(index_name);
    generation_id := options->>'generation_id';
    IF NULLIF(generation_id, '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing generation_id option',
            index_name;
    END IF;

    relation_model_delta_status := ii42_index_model_delta_status(index_name);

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
        'api_version', 'ii42_model_v1',
        'index_name', index_name::text,
        'overlay_table', overlay_table::text,
        'generation_id', generation_id,
        'semantic_delta_overlay_attached', true,
        'physical_index_am_delta_attached',
            COALESCE(
                (relation_model_delta_status->>'present')::boolean,
                false
            )
            AND COALESCE(
                (relation_model_delta_status->>'valid')::boolean,
                false
            ),
        'relation_model_delta_status', relation_model_delta_status,
        'single_sparse_posting_lifecycle', true,
        'semantic_ingestion_source',
            'sql_overlay_to_relation_model_delta_with_generation_fallback',
        'delta_rows', COALESCE(stats.delta_rows, 0),
        'tombstone_rows', COALESCE(stats.tombstone_rows, 0),
        'delta_postings', COALESCE(stats.delta_postings, 0),
        'semantic_delta_bytes', COALESCE(stats.semantic_delta_bytes, 0),
        'latest_update', stats.latest_update,
        'query_uses_base_plus_delta_overlay', true,
        'lifecycle_status', 'relation_owned_sparse_lifecycle_active'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_overlay_status(regclass, regclass) IS
$ii42_comment$
Return mutable lifecycle overlay counters for a model-backed ii42 index. These
counters represent the SQL identity/tombstone map feeding the relation-owned
model-delta payload. A generation-table copy remains available during the
migration and rebuild fallback window.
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
Return the deterministic mutable lifecycle semantic delta generation id for a model-backed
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
        'api_version', 'ii42_model_v1',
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
Return the mutable lifecycle semantic overlay identity used to decide whether a published
semantic delta generation still matches the SQL overlay. This is the SQL
bridge used by the shared sparse-posting lifecycle.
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
    model_delta_signature text;
    model_delta_status jsonb := '{}'::jsonb;
    delta_rows int8;
    generation bytea;
    deleted_old boolean := false;
    shared_resident_holder_available boolean := false;
    shared_resident_published boolean := false;
    publish_metadata jsonb;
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

    -- Bind the payload and its doc-ordinal mapping to one overlay snapshot.
    -- Readers continue while overlay writers wait for this short publish.
    EXECUTE format('LOCK TABLE %s IN SHARE MODE', overlay_table);

    overlay_signature := ii42_model_mutable_overlay_signature(
        overlay_table,
        index_name
    );
    model_delta_signature := md5(overlay_signature::text);
    delta_rows := (overlay_signature->>'delta_rows')::int8;

    IF delta_rows = 0 THEN
        model_delta_status := ii42_index_model_delta_clear(index_name);
        deleted_old := ii42_sae_generation_delete(
            generation_table,
            delta_generation_id
        );
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'semantic_delta_publish',
            'published', false,
            'reason', 'no_semantic_delta_rows',
            'deleted_old_generation', deleted_old,
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'overlay_signature', overlay_signature,
            'relation_model_delta', model_delta_status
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
        model_delta_status := ii42_index_model_delta_clear(index_name);
        deleted_old := ii42_sae_generation_delete(
            generation_table,
            delta_generation_id
        );
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'semantic_delta_publish',
            'published', false,
            'reason', 'all_delta_rows_tombstoned',
            'deleted_old_generation', deleted_old,
            'index_name', index_name::text,
            'generation_table', generation_table::text,
            'base_generation_id', generation_id,
            'delta_generation_id', delta_generation_id,
            'overlay_signature', overlay_signature,
            'relation_model_delta', model_delta_status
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
        'api_version', 'ii42_model_v1',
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
        'overlay_signature', overlay_signature,
        'model_delta_signature', model_delta_signature
    );

    model_delta_status := ii42_index_model_delta_store(
        index_name,
        generation,
        delta_rows::int4,
        model_delta_signature
    );

    PERFORM ii42_sae_generation_upsert(
        generation_table,
        delta_generation_id,
        generation,
        publish_metadata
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
            COALESCE((model_delta_status->>'valid')::boolean, false),
        'relation_model_delta', model_delta_status
    );

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'semantic_delta_publish',
        'published', true,
        'shared_resident_published', shared_resident_published,
        'reason', 'relation_model_delta_and_fallback_published',
        'index_name', index_name::text,
        'generation_table', generation_table::text,
        'base_generation_id', generation_id,
        'delta_generation_id', delta_generation_id,
        'delta_rows', delta_rows,
        'generation_bytes', octet_length(generation),
        'overlay_signature', overlay_signature,
        'model_delta_signature', model_delta_signature,
        'relation_model_delta', model_delta_status,
        'metadata', publish_metadata
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_publish(
    regclass,
    int4
) IS
$ii42_comment$
Materialize the current mutable lifecycle SQL semantic overlay into a
relation-owned model delta. The resulting EATMH payload shares the ii42 index
relation, WAL, maintenance lock, and rebuild lifecycle with lexical postings.
During migration, the function also writes the generation-table/shared-holder
fallback so an older query route remains safe.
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
    generation_bytes int8;
    model_delta_status jsonb := '{}'::jsonb;
    model_delta_signature text;
    model_delta_exists boolean := false;
    model_delta_structurally_valid boolean := false;
    model_delta_payload_valid boolean := false;
    model_delta_payload_validation text;
    model_delta_payload_error text;
    model_delta_current boolean := false;
    materialized_exists boolean := false;
    materialized_current boolean := false;
    generation_table_materialized_exists boolean := false;
    generation_table_materialized_current boolean := false;
    generation_table_payload_validation text;
    generation_table_payload_valid boolean := false;
    generation_table_payload_error text;
    shared_preload_resident boolean := false;
    shared_resident_holder_available boolean := false;
    shared_resident_current boolean := false;
    overlay_delta_rows int8 := 0;
    overlay_signature_complete boolean := false;
    foreground_query_semantic_delta_complete boolean := false;
    foreground_query_offloads_semantic_delta boolean := false;
    foreground_avoids_backend_local_semantic_delta_rebuild boolean := true;
    foreground_semantic_delta_query_source text;
    generation_table_query_usable boolean := false;
    consistency_policy text := 'realtime';
    realtime_semantic_delta_ready boolean := true;
    realtime_semantic_delta_blocker text := 'none';
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_overlay_table', '') IS NULL
        OR NULLIF(options->>'generation_table', '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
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

    model_delta_status := ii42_index_model_delta_status(index_name);
    model_delta_exists := COALESCE(
        (model_delta_status->>'present')::boolean,
        false
    );
    model_delta_structurally_valid := COALESCE(
        (model_delta_status->>'valid')::boolean,
        false
    );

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
    materialized_exists :=
        model_delta_exists OR generation_table_materialized_exists;
    IF materialized_exists AND overlay_delta_rows > 0 THEN
        /*
         * The full overlay signature serializes atom arrays. Status callers
         * only need that cost when a generation-table row may be current and
         * needs an exact identity comparison.
         */
        overlay_signature := ii42_model_mutable_overlay_signature(
            overlay_table,
            index_name
        );
        model_delta_signature := md5(overlay_signature::text);
        overlay_signature_complete := true;
    ELSE
        overlay_signature := jsonb_build_object(
            'api_version', 'ii42_model_v1',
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
    model_delta_current :=
        model_delta_exists
        AND model_delta_structurally_valid
        AND overlay_signature_complete
        AND model_delta_status->>'signature' = model_delta_signature
        AND COALESCE(
            (model_delta_status->>'record_count')::int8 = overlay_delta_rows,
            false
        );
    IF model_delta_current THEN
        BEGIN
            model_delta_payload_validation := ii42_evidence_atom_validate(
                ii42_index_model_delta_load(
                    index_name,
                    model_delta_signature
                )
            );
            model_delta_payload_valid :=
                model_delta_payload_validation LIKE '%valid=true%';
        EXCEPTION WHEN others THEN
            model_delta_payload_validation := NULL;
            model_delta_payload_valid := false;
            model_delta_payload_error := SQLERRM;
        END;
        model_delta_current :=
            model_delta_current AND model_delta_payload_valid;
    END IF;
    materialized_current :=
        model_delta_current OR generation_table_materialized_current;
    shared_preload_resident := ii42_index_shared_preload_resident(index_name);
    shared_resident_holder_available := ii42_sae_shared_resident_available();
    IF generation_table_materialized_current THEN
        shared_resident_current := ii42_sae_generation_shared_resident(
            generation_table,
            delta_generation_id,
            'evidence_atom'
        );
    END IF;
    generation_table_query_usable :=
        generation_table_materialized_current;
    foreground_query_semantic_delta_complete :=
        overlay_delta_rows = 0
        OR model_delta_current
        OR generation_table_query_usable;
    foreground_query_offloads_semantic_delta :=
        overlay_delta_rows > 0
        AND NOT foreground_query_semantic_delta_complete;
    foreground_avoids_backend_local_semantic_delta_rebuild :=
        overlay_delta_rows = 0
        OR model_delta_current
        OR generation_table_query_usable
        OR shared_resident_current
        OR foreground_query_offloads_semantic_delta;
    realtime_semantic_delta_ready :=
        consistency_policy IS DISTINCT FROM 'realtime'
        OR foreground_query_semantic_delta_complete;
    realtime_semantic_delta_blocker := CASE
        WHEN consistency_policy IS DISTINCT FROM 'realtime' THEN 'none'
        WHEN foreground_query_semantic_delta_complete THEN 'none'
        ELSE 'semantic_delta_generation_not_materialized_for_realtime'
    END;
    foreground_semantic_delta_query_source := CASE
        WHEN overlay_delta_rows = 0 THEN
            'base_only_no_semantic_delta'
        WHEN model_delta_current THEN
            'relation_model_delta'
        WHEN generation_table_materialized_current
            AND shared_preload_resident
            AND shared_resident_holder_available
            AND shared_resident_current THEN
            'shared_resident_semantic_delta'
        WHEN generation_table_query_usable THEN
            'generation_table_semantic_delta'
        WHEN NOT materialized_current THEN
            'base_eventual_worker_wakeup'
        WHEN foreground_query_offloads_semantic_delta THEN
            'base_eventual_worker_wakeup'
        ELSE
            'base_only_semantic_delta_unavailable'
    END;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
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
        'semantic_product_query_route',
            'relation_model_delta_with_generation_fallback',
        'relation_model_delta_exists', model_delta_exists,
        'relation_model_delta_current', model_delta_current,
        'relation_model_delta_status', model_delta_status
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
            AND NOT model_delta_current,
        'safe_to_delete_materialized_delta',
            ((overlay_signature->>'delta_rows')::int8 = 0)
            AND (
                materialized_exists
            ),
        'generation_bytes', COALESCE(generation_bytes, 0),
        'relation_model_delta_bytes', COALESCE(
            (model_delta_status->>'bytes')::int8,
            0
        ),
        'model_delta_signature', model_delta_signature,
        'payload_format', COALESCE(
            delta_metadata->>'payload_format',
            'unknown'
        ),
        'compact_payload', COALESCE(
            (delta_metadata->>'compact_payload')::boolean,
            false
        ),
        'overlay_signature', overlay_signature,
        'overlay_signature_complete', overlay_signature_complete,
        'generation_metadata', COALESCE(delta_metadata, '{}'::jsonb),
        'foreground_semantic_delta_query_source',
            foreground_semantic_delta_query_source,
        'foreground_query_semantic_delta_complete',
            foreground_query_semantic_delta_complete,
        'foreground_query_offloads_semantic_delta',
            foreground_query_offloads_semantic_delta,
        'foreground_avoids_backend_local_semantic_delta_rebuild',
            foreground_avoids_backend_local_semantic_delta_rebuild,
        'query_prefers_materialized_semantic_delta',
            model_delta_current
            OR generation_table_query_usable,
        'foreground_query_offloads_until_shared_resident',
            false
    )
    || jsonb_build_object(
        'generation_table_payload_valid',
            generation_table_payload_valid,
        'generation_table_payload_validation',
            generation_table_payload_validation,
        'generation_table_payload_error',
            generation_table_payload_error,
        'relation_model_delta_structurally_valid',
            model_delta_structurally_valid,
        'relation_model_delta_payload_valid', model_delta_payload_valid,
        'relation_model_delta_payload_validation',
            model_delta_payload_validation,
        'relation_model_delta_payload_error', model_delta_payload_error
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_semantic_delta_status(regclass) IS
$ii42_comment$
Report whether the relation-owned mutable model delta and its migration
fallback match the current SQL overlay signature. The relation payload is the
preferred product query source and does not depend on shared-holder residency.
Both relation and generation-table payloads must parse as evidence-atom
payloads before they count as current. The status path remains counts-first:
it computes the full atom-array overlay signature only when an existing
materialization needs an exact identity comparison.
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
        'api_version', 'ii42_model_v1',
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
Return the narrow mutable lifecycle realtime semantic-readiness preflight for mutable model
queries. It reads only index reloptions, semantic debt counters, and semantic
delta currentness. It short-circuits before semantic-delta status when eventual
policy or pending semantic debt already determines the result; it intentionally
does not read deployment/runtime/query encoder status and does not require a
caller-owned model session.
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
            'api_version', 'ii42_model_v1',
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
            'api_version', 'ii42_model_v1',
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
            'api_version', 'ii42_model_v1',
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
        'api_version', 'ii42_model_v1',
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
Publish the current materialized mutable lifecycle semantic delta generation into the shared
resident holder without rebuilding the generation row. Maintenance uses this
when the durable generation table is current but shared memory lost or evicted
its resident copy. The index base generation must already be shared-resident;
otherwise explicit SQL publish stays durable-only so cold indexes cannot bypass
the hot-holder policy and consume shared memory.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_identity_create_table(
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
            'ii42 mutable identity schema and table names must not be empty';
    END IF;

    qualified_name := format('%I.%I', schema_name, table_name);
    EXECUTE format(
        'CREATE TABLE IF NOT EXISTS %s ('
        || 'identity_id bigserial PRIMARY KEY, '
        || 'index_oid oid NOT NULL, '
        || 'index_name text NOT NULL, '
        || 'doc_key text NOT NULL, '
        || 'heap_tid tid NOT NULL, '
        || 'base_doc_ord int4, '
        || 'state text NOT NULL CHECK '
        || '(state IN (''current'', ''superseded'', ''deleted'')), '
        || 'metadata jsonb NOT NULL DEFAULT ''{}''::jsonb, '
        || 'created_at timestamptz NOT NULL DEFAULT now(), '
        || 'updated_at timestamptz NOT NULL DEFAULT now(), '
        || 'UNIQUE (index_oid, heap_tid))',
        qualified_name
    );
    EXECUTE format(
        'CREATE UNIQUE INDEX IF NOT EXISTS %I ON %s '
        || '(index_oid, doc_key) WHERE state = ''current''',
        table_name || '_current_doc_key_idx',
        qualified_name
    );
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON %s '
        || '(index_oid, state, updated_at)',
        table_name || '_state_idx',
        qualified_name
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_identity_create_table(text, text) IS
$ii42_comment$
Create the relation-owned mutable identity ledger. The ledger preserves stable
document ids across PostgreSQL heap TID changes so UPDATE and DELETE can drive
the semantic delta/tombstone lifecycle without relying on dead heap tuples.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_identity_track(
    index_name regclass,
    doc_key text,
    doc_ctid tid,
    base_doc_ord int4 DEFAULT NULL,
    metadata jsonb DEFAULT '{}'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    identity_table regclass;
    superseded_rows int8 := 0;
    tracked_rows int8 := 0;
BEGIN
    IF NULLIF(doc_key, '') IS NULL OR doc_ctid IS NULL THEN
        RAISE EXCEPTION
            'ii42 mutable identity requires doc_key and heap TID';
    END IF;
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'document_identity_table', '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'mutable_identity_track',
            'configured', false,
            'tracked', false
        );
    END IF;
    identity_table :=
        (options->>'document_identity_table')::regclass;

    PERFORM pg_advisory_xact_lock_shared(
        hashtextextended(format('ii42_identity_sync:%s', index_name::oid), 0)
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended(
            format('ii42_identity:%s:%s', index_name::oid, doc_key),
            0
        )
    );
    EXECUTE format(
        'UPDATE %s SET state = ''superseded'', updated_at = now() '
        || 'WHERE index_oid = $1 AND doc_key = $2 '
        || 'AND state = ''current'' AND heap_tid <> $3',
        identity_table
    )
    USING index_name::oid, doc_key, doc_ctid;
    GET DIAGNOSTICS superseded_rows = ROW_COUNT;

    EXECUTE format(
        'INSERT INTO %s ('
        || 'index_oid, index_name, doc_key, heap_tid, base_doc_ord, '
        || 'state, metadata, updated_at'
        || ') VALUES ($1, $2, $3, $4, $5, ''current'', $6, now()) '
        || 'ON CONFLICT (index_oid, heap_tid) DO UPDATE SET '
        || 'index_name = EXCLUDED.index_name, '
        || 'doc_key = EXCLUDED.doc_key, '
        || 'base_doc_ord = EXCLUDED.base_doc_ord, '
        || 'state = ''current'', '
        || 'metadata = EXCLUDED.metadata, '
        || 'updated_at = now()',
        identity_table
    )
    USING
        index_name::oid,
        index_name::text,
        doc_key,
        doc_ctid,
        base_doc_ord,
        COALESCE(metadata, '{}'::jsonb);
    GET DIAGNOSTICS tracked_rows = ROW_COUNT;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'mutable_identity_track',
        'configured', true,
        'identity_table', identity_table::text,
        'doc_key', doc_key,
        'heap_tid', doc_ctid::text,
        'superseded_rows', superseded_rows,
        'tracked_rows', tracked_rows
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_identity_track(
    regclass,
    text,
    tid,
    int4,
    jsonb
) IS
'Track a current logical document identity and supersede its prior heap TID.';

CREATE FUNCTION ii42_model_mutable_identity_lookup(
    index_name regclass,
    doc_ctid tid
)
RETURNS TABLE(doc_key text, state text)
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    identity_table regclass;
    overlay_table regclass;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'document_identity_table', '') IS NULL THEN
        RETURN;
    END IF;
    identity_table :=
        (options->>'document_identity_table')::regclass;
    RETURN QUERY EXECUTE format(
        'SELECT identity.doc_key, identity.state FROM %s AS identity '
        || 'WHERE identity.index_oid = $1 AND identity.heap_tid = $2',
        identity_table
    )
    USING index_name::oid, doc_ctid;
    IF FOUND THEN
        RETURN;
    END IF;

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        overlay_table :=
            (options->>'semantic_overlay_table')::regclass;
        RETURN QUERY EXECUTE format(
            'SELECT overlay.doc_key, ''orphan_overlay''::text '
            || 'FROM %s AS overlay '
            || 'WHERE overlay.index_oid = $1 '
            || 'AND overlay.generation_id = $2 '
            || 'AND overlay.heap_tid = $3 '
            || 'LIMIT 1',
            overlay_table
        )
        USING index_name::oid, options->>'generation_id', doc_ctid;
    END IF;
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_identity_lookup(regclass, tid) IS
'Resolve one heap TID through the stable identity ledger and detect orphan overlay state.';

CREATE FUNCTION ii42_model_mutable_identity_sync(
    index_name regclass,
    source_table regclass,
    doc_id_column name
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    identity_table regclass;
    indexed_table regclass;
    deleted_rows int8 := 0;
    inserted_rows int8 := 0;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'document_identity_table', '') IS NULL THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'mutable_identity_sync',
            'configured', false,
            'synced', false
        );
    END IF;
    identity_table :=
        (options->>'document_identity_table')::regclass;
    SELECT indrelid::regclass
    INTO indexed_table
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;
    IF indexed_table IS DISTINCT FROM source_table THEN
        RAISE EXCEPTION
            'ii42 identity source % does not match indexed table %',
            source_table,
            indexed_table;
    END IF;
    IF NULLIF(options->>'document_id_column', '') IS NOT NULL
        AND options->>'document_id_column' <> doc_id_column::text THEN
        RAISE EXCEPTION
            'ii42 identity column mismatch: index expects %, build uses %',
            options->>'document_id_column',
            doc_id_column;
    END IF;

    PERFORM pg_advisory_xact_lock(
        hashtextextended(format('ii42_identity_sync:%s', index_name::oid), 0)
    );
    EXECUTE format(
        'DELETE FROM %s WHERE index_oid = $1',
        identity_table
    ) USING index_name::oid;
    GET DIAGNOSTICS deleted_rows = ROW_COUNT;

    EXECUTE format(
        'INSERT INTO %1$s ('
        || 'index_oid, index_name, doc_key, heap_tid, base_doc_ord, '
        || 'state, metadata'
        || ') SELECT $1, $2, source.%2$I::text, source.ctid, '
        || '(row_number() OVER (ORDER BY source.%2$I::text) - 1)::int4, '
        || '''current'', jsonb_build_object(''source'', ''base_sync'') '
        || 'FROM %3$s AS source '
        || 'WHERE source.%2$I IS NOT NULL',
        identity_table,
        doc_id_column,
        source_table
    ) USING index_name::oid, index_name::text;
    GET DIAGNOSTICS inserted_rows = ROW_COUNT;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'mutable_identity_sync',
        'configured', true,
        'synced', true,
        'identity_table', identity_table::text,
        'source_table', source_table::text,
        'doc_id_column', doc_id_column::text,
        'deleted_rows', deleted_rows,
        'inserted_rows', inserted_rows
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_identity_sync(
    regclass,
    regclass,
    name
) IS
$ii42_comment$
Replace an index's mutable identity ledger from its authoritative source table.
Generation rebuild and rotation use this to bind logical document ids to the
new live heap TIDs before retired overlay state is removed.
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
Create the mutable lifecycle semantic debt ledger table. This table is keyed by ii42 index
OID and generation id so it can participate in the same maintenance status and
worker scheduling model as lexical debt.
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
    semantic_debt_sync jsonb;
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
        || 'attempt_count = 0, '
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
    semantic_debt_sync := jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'semantic_debt_record_deferred_maintenance',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'sql_ledger_authoritative', true,
        'sync_deferred', true,
        'reason', 'deferred_until_post_commit_maintenance'
    );

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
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
        'semantic_debt_sync', semantic_debt_sync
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
Record or replace one mutable lifecycle semantic debt row for a model-backed ii42 index.
This helper is intentionally SQL-ledger-only: it must not publish semantic
generation bytes from the caller's transaction. Existing ii42 maintenance
workers consume the SQL ledger after commit while they hold the per-index
maintenance lock.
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
C/SPI implementation of the mutable lifecycle semantic debt state transition. The public
SQL wrapper validates state and resolves model options, while this helper owns
the guarded row update and attempt/error accounting.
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
    IF new_state NOT IN ('pending', 'encoded', 'failed', 'cleared') THEN
        RAISE EXCEPTION 'unsupported ii42 semantic debt resolved state: %',
            new_state;
    END IF;
    IF new_state IN ('pending', 'failed')
        AND NULLIF(error_message, '') IS NULL THEN
        RAISE EXCEPTION
            '% semantic debt resolution requires error_message',
            new_state;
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
Resolve pending mutable lifecycle semantic debt rows as retried, encoded, cleared, or failed. This
is the worker-facing state transition used by mutable lifecycle semantic maintenance
paths. Callers may pass
`expected_debt_id`, `expected_operation`, `expected_input_text_hash`, or
`expected_base_doc_ord` in metadata to make a worker resolve only the exact row
it consumed. The guarded update is implemented by the C/SPI helper.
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
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND updated_at <= now()'
        || ') AS pending_ready_rows, '
        || 'count(*) FILTER ('
        || 'WHERE state = ''pending'' AND updated_at > now()'
        || ') AS pending_retry_rows, '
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
        || 'min(updated_at) FILTER ('
        || 'WHERE state = ''pending'' AND updated_at > now()'
        || ') AS next_retry_at, '
        || 'max(last_error) FILTER ('
        || 'WHERE state IN (''pending'', ''failed'')'
        || ') '
        || 'AS latest_error '
        || 'FROM %s WHERE index_oid = $1 AND generation_id = $2',
        debt_table
    )
    INTO stats
    USING index_name::oid, generation_id;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'debt_ledger_attached', true,
        'sql_ledger_authoritative', true,
        'single_sparse_posting_lifecycle', true,
        'semantic_encoder_queue_owner', 'shared_holder',
        'semantic_debt_ingestion_source', 'sql_debt_ledger',
        'pending_encode_tuples', COALESCE(stats.pending_encode_rows, 0),
        'pending_replace_tuples', COALESCE(stats.pending_replace_rows, 0),
        'pending_delete_tuples', COALESCE(stats.pending_delete_rows, 0),
        'pending_total_tuples', COALESCE(stats.pending_rows, 0),
        'pending_ready_tuples', COALESCE(stats.pending_ready_rows, 0),
        'pending_retry_tuples', COALESCE(stats.pending_retry_rows, 0),
        'pending_encode_bytes_estimate',
            COALESCE(stats.pending_bytes_estimate, 0),
        'failed_tuples', COALESCE(stats.failed_rows, 0),
        'encoded_tuples', COALESCE(stats.encoded_rows, 0),
        'cleared_tuples', COALESCE(stats.cleared_rows, 0),
        'semantic_stale',
            COALESCE(stats.pending_rows, 0) > 0
            OR COALESCE(stats.failed_rows, 0) > 0,
        'latest_update', stats.latest_update,
        'next_retry_at', stats.next_retry_at,
        'last_semantic_encode_error', stats.latest_error,
        'lifecycle_status', 'shared_sparse_lifecycle_active'
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_semantic_debt_status(regclass, regclass) IS
$ii42_comment$
Return mutable lifecycle semantic debt ledger counters for a model-backed ii42 index. The SQL
ledger is authoritative and is consumed by the normal ii42 maintenance worker
path; SAE does not add a separate debt log or counter store.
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
    pending_ready int8 := 0;
    pending_encode_total int8 := 0;
    pending_replace_total int8 := 0;
    pending_delete_total int8 := 0;
    pending_bytes int8 := 0;
    failed_rows int8 := 0;
    delta_rows int8 := 0;
    tombstone_rows int8 := 0;
    delta_bytes int8 := 0;
    lexical_doc_threshold int4;
    lexical_delta_threshold int4;
    semantic_doc_threshold int4;
    semantic_delta_threshold int4;
    worker_max_rows int4;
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
            pending_ready := COALESCE(
                (debt_status->>'pending_ready_tuples')::int8,
                pending_total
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
        EXCEPTION WHEN others THEN
            semantic_delta_error := SQLERRM;
        END;

        SELECT c.relpersistence = 'p'
        INTO overlay_wal_backed
        FROM pg_catalog.pg_class c
        WHERE c.oid = overlay_table;
    END IF;

    maintenance_due :=
        pending_ready > 0
        OR materialized_delta_needs_publish
        OR materialized_delta_needs_delete
        OR materialized_delta_shared_publish_due;
    urgent_due :=
        pending_ready >= semantic_doc_threshold
        OR pending_bytes >= semantic_delta_threshold
        OR delta_bytes >= semantic_delta_threshold;
    compaction_due :=
        delta_rows > 0
        AND (
            delta_rows >= semantic_doc_threshold
            OR delta_bytes >= semantic_delta_threshold
        );
    reason := CASE
        WHEN overlay_table IS NULL OR debt_table IS NULL
            THEN 'semantic_overlay_or_debt_unconfigured'
        WHEN failed_rows > 0 AND pending_total = 0
            THEN 'failed_semantic_debt'
        WHEN compaction_due
            THEN 'semantic_compaction_due'
        WHEN materialized_delta_needs_publish
            THEN 'semantic_delta_generation_publish_due'
        WHEN materialized_delta_shared_publish_due
            THEN 'semantic_delta_shared_resident_publish_due'
        WHEN materialized_delta_needs_delete
            THEN 'semantic_delta_generation_delete_due'
        WHEN pending_ready > 0 AND urgent_due
            THEN 'semantic_threshold_due'
        WHEN pending_ready > 0
            THEN 'pending_semantic_debt'
        WHEN pending_total > 0
            THEN 'semantic_retry_backoff'
        ELSE 'no_pending'
    END;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'semantic_maintenance_plan',
        'index_name', index_name::text,
        'maintenance_due', maintenance_due,
        'urgent_due', urgent_due,
        'compaction_due', compaction_due,
        'reason', reason,
        'maintenance_priority', jsonb_build_object(
            'shared_resident_repair',
                materialized_delta_shared_publish_due,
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
            GREATEST(1, LEAST(worker_max_rows, GREATEST(pending_ready, 1))::int4),
        'maintenance_policy', jsonb_build_object(
            'single_sparse_posting_lifecycle', true,
            'semantic_encoder_queue_owner', 'shared_holder',
            'default_worker_route', 'shared_sparse_debt_ledger',
            'default_preserves_hot_shared_resident_policy', true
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
                'pending_ready_tuples', pending_ready,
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
        'semantic_delta_generation', COALESCE(
            semantic_delta_status,
            jsonb_build_object(
                'api_version', 'ii42_model_v1',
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
            'single_sparse_posting_lifecycle', true,
            'semantic_encoder_queue_owner', 'shared_holder'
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
Return the mutable lifecycle semantic maintenance plan for a model-backed ii42 index. The
plan derives worker batch size and semantic debt/delta pressure for the single
ii42 sparse-posting lifecycle. The only SAE-specific stage is the shared-holder
encoder queue that produces the same kind of semantic debt rows consumed by this
worker path.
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
    identity_table regclass;
    identity_result jsonb := '{}'::jsonb;
    identity_deleted_rows int8 := 0;
    result jsonb;
BEGIN
    options := ii42_index_model_options(index_name);
    IF NULLIF(options->>'semantic_debt_table', '') IS NULL THEN
        RAISE EXCEPTION
            'ii42 model index % is missing semantic_debt_table option',
            index_name;
    END IF;

    debt_table := (options->>'semantic_debt_table')::regclass;
    IF operation IN ('encode', 'replace')
        AND doc_ctid IS NOT NULL
        AND NULLIF(options->>'document_identity_table', '') IS NOT NULL THEN
        identity_result := ii42_model_mutable_identity_track(
            index_name,
            doc_key,
            doc_ctid,
            base_doc_ord,
            jsonb_build_object(
                'recorded_by',
                'ii42_model_semantic_debt_record_index'
            )
        );
    ELSIF operation = 'delete'
        AND doc_ctid IS NOT NULL
        AND NULLIF(options->>'document_identity_table', '') IS NOT NULL THEN
        identity_table :=
            (options->>'document_identity_table')::regclass;
        PERFORM pg_advisory_xact_lock_shared(
            hashtextextended(
                format('ii42_identity_sync:%s', index_name::oid),
                0
            )
        );
        EXECUTE format(
            'UPDATE %s SET state = ''deleted'', updated_at = now() '
            || 'WHERE index_oid = $1 AND heap_tid = $2 '
            || 'AND state = ''current''',
            identity_table
        ) USING index_name::oid, doc_ctid;
        GET DIAGNOSTICS identity_deleted_rows = ROW_COUNT;
        identity_result := jsonb_build_object(
            'configured', true,
            'operation', 'mutable_identity_delete',
            'deleted_rows', identity_deleted_rows
        );
    END IF;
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
        'api_version', 'ii42_model_v1',
        'configured_debt_table', debt_table::text,
        'foreground_dml_bridge', true,
        'mutable_identity', identity_result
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
mutable lifecycle bridge is the foreground DML-facing SQL contract for the shared
sparse-posting lifecycle.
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
    identity_table regclass;
    generation_id text;
    requested_rows int4 := 0;
    row_count int8 := 0;
    identity_deleted_rows int8 := 0;
    semantic_debt_sync jsonb;
BEGIN
    requested_rows := COALESCE(cardinality(doc_keys), 0);
    IF requested_rows = 0 THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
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
    IF operation IN ('encode', 'replace') AND EXISTS (
        SELECT 1
        FROM unnest(input_texts) AS input_text
        WHERE NULLIF(input_text, '') IS NULL
    ) THEN
        RAISE EXCEPTION
            'ii42 semantic debt operation % requires every input_text',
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
        || '    attempt_count = 0, '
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

    IF operation = 'delete'
        AND doc_ctids IS NOT NULL
        AND NULLIF(options->>'document_identity_table', '') IS NOT NULL THEN
        identity_table :=
            (options->>'document_identity_table')::regclass;
        PERFORM pg_advisory_xact_lock_shared(
            hashtextextended(
                format('ii42_identity_sync:%s', index_name::oid),
                0
            )
        );
        EXECUTE format(
            'UPDATE %s SET state = ''deleted'', updated_at = now() '
            || 'WHERE index_oid = $1 AND heap_tid = ANY($2) '
            || 'AND state = ''current''',
            identity_table
        ) USING index_name::oid, doc_ctids;
        GET DIAGNOSTICS identity_deleted_rows = ROW_COUNT;
    END IF;

    semantic_debt_sync := jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'semantic_debt_record_deferred_maintenance',
        'index_name', index_name::text,
        'debt_table', debt_table::text,
        'generation_id', generation_id,
        'sql_ledger_authoritative', true,
        'sync_deferred', true,
        'reason', 'deferred_until_post_commit_maintenance'
    );

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'semantic_debt_record_index_batch',
        'index_name', index_name::text,
        'configured_debt_table', debt_table::text,
        'generation_id', generation_id,
        'debt_operation', operation,
        'state', 'pending',
        'requested_rows', requested_rows,
        'rows_affected', row_count,
        'identity_deleted_rows', identity_deleted_rows,
        'foreground_dml_bridge', true,
        'semantic_debt_sync', semantic_debt_sync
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
debt-table reloption. mutable lifecycle uses this from VACUUM exact-delete callbacks so one
bulk-delete pass can record all semantic delete debt while preserving the SQL
ledger as the current authority. Debt synchronization is deferred to the normal
maintenance path so foreground index-AM callbacks never publish non-MVCC
generation state from a transaction that can still roll back.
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
    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'mutable_compaction_plan',
        'index_name', index_name::text,
        'active_generation_id', active_generation_id,
        'physical_storage_state', 'shared_sparse_posting_lifecycle',
        'configured_foreground_debt_bridge', true,
        'retired_generation_finalizer_available', true,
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
Return the mutable lifecycle compaction plan for mutable model-backed indexes. Active
generation compaction still requires publishing a rebuilt generation; this
function exposes whether the SQL overlay/debt state is ready for that step,
and whether retired generation rows can be finalized.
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
    generation_table regclass;
    indexed_table regclass;
    active_generation_id text;
    overlay_deleted int8 := 0;
    debt_deleted int8 := 0;
    stale_delta_generation_id text;
    stale_delta_generations_deleted int8 := 0;
    stale_delta_generation_ids text[] := ARRAY[]::text[];
    semantic_delta_status jsonb := '{}'::jsonb;
    semantic_delta_finalize jsonb := '{}'::jsonb;
    semantic_delta_finalize_error text;
    identity_sync jsonb := '{}'::jsonb;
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

    SELECT indrelid::regclass
    INTO indexed_table
    FROM pg_catalog.pg_index
    WHERE indexrelid = index_name::oid;
    IF indexed_table IS NULL THEN
        RAISE EXCEPTION
            'ii42 indexed relation could not be resolved for %',
            index_name;
    END IF;
    EXECUTE format(
        'LOCK TABLE %s IN SHARE ROW EXCLUSIVE MODE',
        indexed_table
    );

    IF NULLIF(options->>'document_identity_table', '') IS NOT NULL THEN
        IF NULLIF(options->>'document_id_column', '') IS NULL THEN
            RAISE EXCEPTION
                'ii42 mutable identity table requires document_id_column';
        END IF;
        identity_sync := ii42_model_mutable_identity_sync(
            index_name,
            indexed_table,
            (options->>'document_id_column')::name
        );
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

    IF NULLIF(options->>'generation_table', '') IS NOT NULL THEN
        generation_table := (options->>'generation_table')::regclass;
        FOR stale_delta_generation_id IN EXECUTE format(
            'SELECT generation_id FROM %s '
            || 'WHERE metadata->>''role'' = ''semantic_delta'' '
            || 'AND metadata->>''base_generation_id'' IS DISTINCT FROM $1',
            generation_table
        ) USING active_generation_id LOOP
            IF ii42_sae_generation_delete(
                generation_table,
                stale_delta_generation_id
            ) THEN
                stale_delta_generations_deleted :=
                    stale_delta_generations_deleted + 1;
                stale_delta_generation_ids := array_append(
                    stale_delta_generation_ids,
                    stale_delta_generation_id
                );
            END IF;
        END LOOP;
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
                semantic_delta_finalize :=
                    ii42_model_mutable_semantic_delta_publish(index_name);
            END IF;
        EXCEPTION WHEN others THEN
            semantic_delta_finalize_error := SQLERRM;
            semantic_delta_finalize := jsonb_build_object(
                'api_version', 'ii42_model_v1',
                'operation', 'semantic_delta_finalize',
                'cleared', false,
                'error', semantic_delta_finalize_error
            );
        END;
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'mutable_compaction_finalize',
        'index_name', index_name::text,
        'active_generation_id', active_generation_id,
        'retired_generation_id', retired_generation_id,
        'overlay_table', overlay_table::text,
        'debt_table', debt_table::text,
        'overlay_rows_deleted', overlay_deleted,
        'debt_rows_deleted', debt_deleted,
        'stale_delta_generations_deleted',
            stale_delta_generations_deleted,
        'stale_delta_generation_ids', stale_delta_generation_ids,
        'mutable_identity_sync', identity_sync,
        'semantic_delta_finalize', semantic_delta_finalize,
        'semantic_delta_finalize_error', semantic_delta_finalize_error,
        'metadata', COALESCE(metadata, '{}'::jsonb),
        'source_write_lock', 'share_row_exclusive',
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
Finalize mutable lifecycle SQL overlay/debt rows for retired semantic generations after an
operator or worker has published a rebuilt active generation. The helper refuses
to clear rows for the current active generation. Semantic delta cleanup uses the
same generation-table/shared-resident path as normal semantic maintenance.
$ii42_comment$;

CREATE FUNCTION ii42_model_semantic_debt_maintain_internal(
    index_name regclass,
    max_rows int4 DEFAULT NULL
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
    retry_rows int4 := 0;
    failed_rows int4 := 0;
    max_attempts int4 := 5;
    retry_delay_seconds int4;
    effective_max_rows int4;
    maintenance_plan jsonb;
    semantic_delta_publish jsonb := '{}'::jsonb;
    semantic_delta_converged boolean := false;
    semantic_delta_error text;
    failures jsonb := '[]'::jsonb;
    row_error text;
    resolution_state text;
    resolution_metadata jsonb;
    semantic_debt_input_source text := 'sql_debt_ledger';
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
            'api_version', 'ii42_model_v1',
            'operation', 'semantic_debt_maintain',
            'index_name', index_name::text,
            'maintained', false,
            'reason', 'semantic_overlay_or_debt_unconfigured',
            'processed_rows', 0,
            'encoded_rows', 0,
            'tombstone_rows', 0,
            'retry_rows', 0,
            'failed_rows', 0,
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

    /*
     * mutable lifecycle routes semantic debt through the ordinary ii42/BM25 maintenance
     * lifecycle. SAE adds a shared holder encoder queue before posting
     * materialization; debt selection and fold policy stay shared.
     */
    semantic_debt_input_source := 'sql_debt_ledger';

    FOR debt IN
        EXECUTE format(
            'SELECT debt_id, doc_key, heap_tid, base_doc_ord, operation, '
            || 'input_text_hash, input_text, attempt_count, metadata '
            || 'FROM %s '
            || 'WHERE index_oid = $2 '
            || 'AND generation_id = $3 '
            || 'AND state = ''pending'' '
            || 'AND updated_at <= now() '
            || 'ORDER BY updated_at, debt_id '
            || 'LIMIT $4 '
            || 'FOR UPDATE SKIP LOCKED',
            debt_table
        )
        USING index_name,
              index_name::oid,
              generation_id,
              effective_max_rows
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
            IF COALESCE(debt.attempt_count, 0) + 1 < max_attempts THEN
                resolution_state := 'pending';
                retry_rows := retry_rows + 1;
                retry_delay_seconds := LEAST(
                    300,
                    5 * power(
                        2.0,
                        LEAST(COALESCE(debt.attempt_count, 0), 6)
                    )::int4
                );
            ELSE
                resolution_state := 'failed';
                failed_rows := failed_rows + 1;
                retry_delay_seconds := 0;
            END IF;
            resolution_metadata := jsonb_build_object(
                'maintained_by', 'ii42_model_semantic_debt_maintain',
                'debt_id', debt.debt_id,
                'expected_debt_id', debt.debt_id,
                'expected_operation', debt.operation,
                'expected_input_text_hash', debt.input_text_hash,
                'expected_base_doc_ord', debt.base_doc_ord,
                'semantic_debt_input_source', semantic_debt_input_source,
                'retry_delay_seconds', retry_delay_seconds,
                'max_attempts', max_attempts,
                'attempt_after_resolution',
                    COALESCE(debt.attempt_count, 0) + 1,
                'retry_scheduled', resolution_state = 'pending'
            );
            failures := failures || jsonb_build_array(
                jsonb_build_object(
                    'debt_id', debt.debt_id,
                    'semantic_debt_input_source',
                        semantic_debt_input_source,
                    'doc_key', debt.doc_key,
                    'error', row_error,
                    'resolution_state', resolution_state,
                    'retry_delay_seconds', retry_delay_seconds
                )
            );
            PERFORM ii42_model_semantic_debt_resolve(
                debt_table,
                index_name,
                debt.doc_key,
                resolution_state,
                row_error,
                resolution_metadata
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
            semantic_delta_publish :=
                ii42_model_mutable_semantic_delta_publish(index_name);
        ELSIF COALESCE(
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
            'api_version', 'ii42_model_v1',
            'operation', 'semantic_delta_publish',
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
    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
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
                WHEN retry_rows > 0 AND encoded_rows + tombstone_rows = 0
                    THEN 'retry_scheduled'
                WHEN retry_rows > 0 THEN 'partial_retry_scheduled'
                WHEN semantic_delta_error IS NOT NULL
                    THEN 'semantic_delta_publish_failed'
                WHEN semantic_delta_converged
                    THEN 'semantic_debt_processed_and_delta_published'
                WHEN processed_rows = 0 THEN 'no_pending'
                ELSE 'semantic_debt_processed'
            END,
        'processed_rows', processed_rows,
        'encoded_rows', encoded_rows,
        'tombstone_rows', tombstone_rows,
        'retry_rows', retry_rows,
        'failed_rows', failed_rows,
        'max_attempts', max_attempts,
        'failures', failures,
        'effective_max_rows', effective_max_rows,
        'semantic_debt_input_source', semantic_debt_input_source,
        'semantic_encoder_queue_owner', 'shared_holder',
        'semantic_materialization_lifecycle', 'shared_sparse_posting',
        'maintenance_plan', maintenance_plan,
        'semantic_delta_publish', semantic_delta_publish,
        'semantic_delta_materialization_source',
            CASE
                WHEN COALESCE(
                    (
                        semantic_delta_publish
                        ->'relation_model_delta'
                        ->>'present'
                    )::boolean,
                    false
                )
                AND COALESCE(
                    (
                        semantic_delta_publish
                        ->'relation_model_delta'
                        ->>'valid'
                    )::boolean,
                    false
                ) THEN 'relation_model_delta'
                WHEN COALESCE(
                    (semantic_delta_publish->>'shared_resident_published')
                        ::boolean,
                    false
                ) THEN 'shared_generation_fallback'
                WHEN COALESCE(
                    (semantic_delta_publish->>'published')::boolean,
                    false
                ) THEN 'generation_table_fallback'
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
    int4
) IS
$ii42_comment$
Internal mutable lifecycle semantic-debt maintenance implementation shared by the default
generation-table/shared-resident materialization path. It consumes the
authoritative SQL semantic debt ledger and writes semantic atom rows into the
ordinary shared sparse posting lifecycle. Callers must already hold the
per-index maintenance lock; public maintenance entrypoints acquire it before
delegating here.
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
    locked boolean := false;
    result jsonb;
BEGIN
    locked := ii42_index_try_maintenance_lock(index_name);
    IF locked IS DISTINCT FROM true THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'semantic_debt_maintain',
            'index_name', index_name::text,
            'maintained', false,
            'reason', 'maintenance_lock_busy',
            'maintenance_lock_acquired', false,
            'worker_consumes_semantic_debt', true
        );
    END IF;

    BEGIN
        result := ii42_model_semantic_debt_maintain_internal(
            index_name,
            max_rows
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

COMMENT ON FUNCTION ii42_model_semantic_debt_maintain(regclass, int4) IS
$ii42_comment$
Process pending semantic debt for one model-backed ii42 index. This is the
mutable lifecycle worker-facing semantic maintenance step: it derives batch sizing from the
configured semantic maintenance plan, takes the same per-index maintenance lock
used by C workers, locks pending rows with SKIP LOCKED, encodes text through the
shared-holder model runtime, and resolves debt through the same sparse-posting
lifecycle used by the lexical path. Public SQL helpers delegate into this
lifecycle and use the same worker scheduling policy as lexical postings.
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
    details_json jsonb := '{}'::jsonb;
    options jsonb := '{}'::jsonb;
    deployment_status jsonb;
    index_status jsonb;
    runtime_status jsonb;
    scoring_status jsonb;
    semantic_maintenance_plan jsonb;
    semantic_debt_status jsonb;
    overlay_status jsonb;
    semantic_delta_status jsonb;
    query_encoder_status jsonb;
    generation_cache_status jsonb;
    detail_error text;
    options_error text;
    deployment_error text;
    query_encoder_error text;
    semantic_debt_error text;
    generation_cache_error text;
    realtime_readiness_status jsonb;
    realtime_readiness_error text;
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
    rebuild_required boolean := false;
    lexical_rebuild_due boolean := false;
    lightweight_fold_execution_ready boolean := false;
    lightweight_fold_blocker text := 'not_fold_due';
    fold_payload_state jsonb;
    semantic_pending_rows int8 := 0;
    realtime_semantic_query_ready boolean := true;
    realtime_semantic_query_blocker text := 'none';
    semantic_materialization_strategy text := 'none';
    next_semantic_materialization_step text := 'none';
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
            'api_version', 'ii42_model_v1',
            'index_name', index_name::text,
            'generation_exists', false,
            'generation_table', NULL,
            'generation_id', NULL,
            'reason', 'model_generation_unconfigured'
        );
        runtime_status := jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'runtime_ready', false,
            'reason', 'model_runtime_unconfigured'
        );
        scoring_status := jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'scoring_ready', false,
            'reason', 'scoring_profile_unconfigured'
        );
        deployment_status := jsonb_build_object(
            'api_version', 'ii42_model_v1',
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
            'api_version', 'ii42_model_v1',
            'operation', 'model_query_encoder_status',
            'index_name', index_name::text,
            'shared_holder_encoder_queue_required', true,
            'shared_holder_encoder_queue_owner', 'shared_runtime_service',
            'product_query_model_session_owner',
                'shared_runtime_service',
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
        EXCEPTION WHEN others THEN
            semantic_debt_error := SQLERRM;
        END;
    ELSE
        semantic_maintenance_plan := jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'semantic_maintenance_plan',
            'index_name', index_name::text,
            'maintenance_due', false,
            'urgent_due', false,
            'compaction_due', false,
            'reason', 'semantic_bridge_unconfigured',
            'worker_consumes_semantic_debt', true,
            'single_sparse_posting_lifecycle', true,
            'semantic_encoder_queue_owner', 'shared_holder',
            'maintenance_priority', jsonb_build_object(
                'shared_resident_repair', false,
                'urgent', false,
                'stale_lexical_debt',
                    COALESCE((details_json->>'stale')::boolean, false),
                'hot_shared_preload_candidate', false,
                'matches_c_worker_comparator', true,
                'matches_sql_due_helper', true
            ),
            'semantic_delta_generation', jsonb_build_object(
                'api_version', 'ii42_model_v1',
                'semantic_delta_generation_available', false,
                'materialized_generation_exists', false,
                'materialized_generation_current', false,
                'reason', 'semantic_bridge_unconfigured'
            )
        );
        semantic_delta_status :=
            semantic_maintenance_plan->'semantic_delta_generation';
        semantic_debt_status := jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'source', 'semantic_debt_ledger',
            'debt_ledger_attached', false,
            'semantic_debt_ingestion_source', 'semantic_bridge_unconfigured',
            'pending_encode_tuples', 0,
            'pending_replace_tuples', 0,
            'pending_delete_tuples', 0,
            'pending_total_tuples', 0,
            'pending_encode_bytes_estimate', 0,
            'failed_tuples', 0,
            'semantic_stale', false,
            'last_semantic_generation_id', index_status->>'generation_id',
            'last_semantic_encode_error', NULL,
            'reason', 'semantic_debt_table reloption is not configured'
        );
        overlay_status := jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'semantic_delta_overlay_attached', false,
            'reason', 'semantic_bridge_unconfigured'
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
    lightweight_fold_execution_ready :=
        covered_delta_fold_due
        AND NOT rebuild_required
        AND lexical_delta_records > 0
        AND lexical_delta_records = pending_lexical_total;
    lightweight_fold_blocker := CASE
        WHEN lightweight_fold_execution_ready THEN 'none'
        WHEN rebuild_required THEN 'rebuild_required'
        WHEN pending_lexical_total > 0 AND lexical_delta_records = 0 THEN
            'counter_only_or_unrecorded_payload'
        WHEN lexical_delta_records > 0
            AND lexical_delta_records <> pending_lexical_total THEN
            'incomplete_delta_payload'
        WHEN NOT covered_delta_fold_due THEN 'not_fold_due'
        ELSE 'not_eligible'
    END;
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
        'auto_rebuild_threshold', lexical_rebuild_threshold,
        'auto_rebuild_delta_bytes', lexical_delta_bytes_threshold,
        'auto_rebuild_churn_ratio', lexical_churn_ratio_threshold
    );

    semantic_pending_rows := COALESCE(
        (semantic_debt_status->>'pending_total_tuples')::int8,
        0
    );
    semantic_materialization_strategy := CASE
        WHEN COALESCE(
            (semantic_maintenance_plan->>'maintenance_due')::boolean,
            false
        )
        THEN 'shared_sparse_generation_publish'
        ELSE 'none'
    END;
    next_semantic_materialization_step := CASE
        WHEN semantic_materialization_strategy = 'shared_sparse_generation_publish'
        THEN 'run_shared_sparse_generation_publish'
        ELSE 'none'
    END;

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
        'api_version', 'ii42_model_v1',
        'index_name', index_name::text,
        'is_model_configured', is_model_configured,
        'is_generation_configured', is_generation_configured,
        'semantic_bridge_configured', semantic_bridge_configured,
        'implementation_stage', 'single_sparse_posting_lifecycle',
        'contract', ii42_model_mutable_maintenance_contract(),
        'consistency', jsonb_build_object(
            'policy', consistency_policy,
            'recommended_for_model_backed_large_indexes', 'eventual',
            'hidden_default', false,
            'is_eventual_recommended',
                is_model_configured
                AND consistency_policy IS DISTINCT FROM 'eventual',
            'realtime_requires_synchronous_semantic_encode', true,
            'realtime_semantic_query_ready', realtime_semantic_query_ready,
            'realtime_semantic_query_blocker', realtime_semantic_query_blocker,
            'realtime_pending_semantic_rows', semantic_pending_rows,
            'realtime_readiness', COALESCE(
                realtime_readiness_status,
                jsonb_build_object(
                    'api_version', 'ii42_model_v1',
                    'operation', 'model_mutable_realtime_readiness',
                    'index_name', index_name::text,
                    'realtime_semantic_query_ready',
                        realtime_semantic_query_ready,
                    'realtime_semantic_query_blocker',
                        realtime_semantic_query_blocker,
                    'realtime_pending_semantic_rows', semantic_pending_rows,
                    'error', realtime_readiness_error,
                    'runtime_or_deployment_status_read', false,
                    'model_session_required', false
                )
            ),
            'single_policy_for_lexical_and_semantic', true
        ),
        'lexical_debt', jsonb_build_object(
            'source', 'ii42_index_details',
            'stale', COALESCE((details_json->>'stale')::boolean, false),
            'pending_writes',
                COALESCE((details_json->>'pending_writes')::int8, 0),
            'pending_deletes',
                COALESCE((details_json->>'pending_deletes')::int8, 0),
            'delta_records', lexical_delta_records,
            'delta_bytes', lexical_delta_bytes,
            'auto_rebuild_threshold', lexical_rebuild_threshold,
            'auto_rebuild_delta_bytes', lexical_delta_bytes_threshold,
            'auto_rebuild_churn_ratio', lexical_churn_ratio_threshold,
            'query_overlay_max_records', COALESCE(
                (details_json->>'query_overlay_max_records')::int4,
                0
            ),
            'query_overlay_max_bytes', COALESCE(
                (details_json->>'query_overlay_max_bytes')::int4,
                0
            )
        ),
        'semantic_debt', semantic_debt_status,
        'semantic_lifecycle', jsonb_build_object(
            'single_sparse_posting_lifecycle', true,
            'lexical_and_semantic_share_sparse_posting_lifecycle', true,
            'semantic_encoder_queue_owner', 'shared_holder',
            'semantic_encoder_queue_required', true,
            'semantic_encoder_queue_is_only_sae_specific_lifecycle', true,
            'product_query_model_session_owner',
                'shared_runtime_service',
            'semantic_materialization_strategy',
                semantic_materialization_strategy,
            'next_semantic_materialization_step',
                next_semantic_materialization_step,
            'shared_resident_repair_priority', COALESCE(
                (
                    semantic_maintenance_plan
                    #>>'{maintenance_priority,shared_resident_repair}'
                )::boolean,
                false
            )
        ),
        'segments', jsonb_build_object(
            'base_segment', jsonb_build_object(
                'generation_exists', generation_exists,
                'generation_ready', generation_ready,
                'generation_table', index_status->>'generation_table',
                'generation_id', index_status->>'generation_id'
            ),
            'delta_segment', jsonb_build_object(
                'semantic_delta_overlay_api_available', true,
                'semantic_delta_overlay_attached', overlay_status IS NOT NULL,
                'semantic_delta_generation_bridge', semantic_delta_status,
                'lexical_delta_overlay_source', 'existing ii42 delta path',
                'overlay_status', overlay_status
            ),
            'tombstone_segment', jsonb_build_object(
                'semantic_tombstone_overlay_api_available', true,
                'semantic_tombstones_attached', overlay_status IS NOT NULL,
                'delete_debt_source', 'existing ii42 pending delete counters'
            )
        ),
        'maintenance', jsonb_build_object(
            'uses_existing_ii42_workers', true,
            'single_scheduler_for_lexical_and_semantic', true,
            'worker_ready_for_semantic_debt', true,
            'single_sparse_posting_lifecycle', true,
            'semantic_encoder_queue_owner', 'shared_holder',
            'shared_holder_owns_model_sessions', true,
            'model_session_scope', 'shared_holder_only',
            'maintenance_due', COALESCE(
                (semantic_maintenance_plan->>'maintenance_due')::boolean,
                false
            ),
            'urgent_due', COALESCE(
                (semantic_maintenance_plan->>'urgent_due')::boolean,
                false
            ),
            'semantic_delta_generation_available', COALESCE(
                (
                    semantic_delta_status
                    ->>'semantic_delta_generation_available'
                )::boolean,
                false
            ),
            'semantic_delta_materialized', COALESCE(
                (
                    semantic_delta_status
                    ->>'materialized_generation_exists'
                )::boolean,
                false
            ),
            'semantic_delta_current', COALESCE(
                (
                    semantic_delta_status
                    ->>'materialized_generation_current'
                )::boolean,
                false
            ),
            'semantic_delta_needs_publish', COALESCE(
                (semantic_delta_status->>'needs_publish')::boolean,
                false
            ),
            'shared_resident_holder_available', COALESCE(
                (
                    semantic_delta_status
                    ->>'shared_resident_holder_available'
                )::boolean,
                false
            ),
            'semantic_delta_shared_resident_current', COALESCE(
                (
                    semantic_delta_status
                    ->>'shared_resident_current'
                )::boolean,
                false
            ),
            'semantic_delta_shared_resident_publish_due', COALESCE(
                (
                    semantic_delta_status
                    ->>'shared_resident_publish_due'
                )::boolean,
                false
            ),
            'semantic_delta_query_complete', COALESCE(
                (
                    semantic_delta_status
                    ->>'foreground_query_semantic_delta_complete'
                )::boolean,
                true
            ),
            'semantic_delta_foreground_offload_active', COALESCE(
                (
                    semantic_delta_status
                    ->>'foreground_query_offloads_semantic_delta'
                )::boolean,
                false
            ),
            'avoids_backend_local_semantic_delta_rebuild', COALESCE(
                (
                    semantic_delta_status
                    ->>'foreground_avoids_backend_local_semantic_delta_rebuild'
                )::boolean,
                true
            ),
            'covered_delta_fold_due', covered_delta_fold_due,
            'lightweight_multi_delta_fold_execution_ready',
                lightweight_fold_execution_ready,
            'lightweight_multi_delta_fold_blocker', lightweight_fold_blocker,
            'lightweight_multi_delta_fold_payload_state', fold_payload_state,
            'current_semantic_materialization_strategy',
                semantic_materialization_strategy,
            'target_semantic_materialization_strategy',
                semantic_materialization_strategy,
            'next_semantic_materialization_step',
                next_semantic_materialization_step,
            'semantic_bridge_error', semantic_debt_error
        ),
        'query_semantics', jsonb_build_object(
            'uses_single_hybrid_query_path', true,
            'text_query_ready', text_query_ready,
            'query_time_encoder_product_path_ready', COALESCE(
                (
                    query_encoder_status
                    ->>'query_time_encoder_product_path_ready'
                )::boolean,
                false
            ),
            'shared_holder_encoder_queue_required', true,
            'shared_holder_encoder_queue_owner', 'shared_runtime_service',
            'product_query_model_session_owner',
                'shared_runtime_service',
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
            'generation_cache_error', generation_cache_error
        )
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_maintenance_status(regclass) IS
$ii42_comment$
Return mutable BM25+model-posting maintenance status for an ii42 index. Lexical
and semantic atoms share one sparse posting lifecycle; the model adds only the
shared-holder encoder queue before relation-owned posting materialization. This
status intentionally exposes only that unified lifecycle as a product route.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_contract_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql STABLE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    lifecycle_requested boolean := false;
    product_ready boolean := false;
    blocker text := 'none';
    overlay_table regclass;
    debt_table regclass;
    identity_table regclass;
    source_table regclass;
    document_id_column name;
    document_id_attnum int2;
    document_id_not_null boolean := false;
    document_id_unique boolean := false;
    overlay_contract_valid boolean := false;
    debt_contract_valid boolean := false;
    identity_contract_valid boolean := false;
    overlay_key_valid boolean := false;
    debt_key_valid boolean := false;
    identity_tid_key_valid boolean := false;
    identity_current_key_valid boolean := false;
BEGIN
    BEGIN
        options := ii42_index_model_options(index_name);
    EXCEPTION WHEN others THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'mutable_contract_status',
            'index_name', index_name::text,
            'mutable_lifecycle_requested', false,
            'mutable_product_ready', false,
            'mutable_product_blocker', 'model_options_unavailable',
            'status_error', SQLERRM
        );
    END;

    lifecycle_requested :=
        NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL
        OR NULLIF(options->>'semantic_debt_table', '') IS NOT NULL
        OR NULLIF(options->>'document_identity_table', '') IS NOT NULL
        OR NULLIF(options->>'document_id_column', '') IS NOT NULL
        OR NULLIF(options->>'semantic_maintenance_max_rows', '') IS NOT NULL
        OR NULLIF(
            options->>'auto_rebuild_semantic_pending_docs',
            ''
        ) IS NOT NULL
        OR NULLIF(
            options->>'auto_rebuild_semantic_delta_bytes',
            ''
        ) IS NOT NULL;
    IF NOT lifecycle_requested THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'mutable_contract_status',
            'index_name', index_name::text,
            'mutable_lifecycle_requested', false,
            'mutable_product_ready', true,
            'mutable_product_blocker', 'none'
        );
    END IF;

    blocker := CASE
        WHEN NULLIF(options->>'semantic_overlay_table', '') IS NULL
            THEN 'semantic_overlay_table_unconfigured'
        WHEN NULLIF(options->>'semantic_debt_table', '') IS NULL
            THEN 'semantic_debt_table_unconfigured'
        WHEN NULLIF(options->>'document_identity_table', '') IS NULL
            THEN 'document_identity_table_unconfigured'
        WHEN NULLIF(options->>'document_id_column', '') IS NULL
            THEN 'document_id_column_unconfigured'
        ELSE 'none'
    END;
    IF blocker <> 'none' THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'mutable_contract_status',
            'index_name', index_name::text,
            'mutable_lifecycle_requested', true,
            'mutable_product_ready', false,
            'mutable_product_blocker', blocker
        );
    END IF;

    BEGIN
        overlay_table := (options->>'semantic_overlay_table')::regclass;
        debt_table := (options->>'semantic_debt_table')::regclass;
        identity_table := (options->>'document_identity_table')::regclass;
        document_id_column := (options->>'document_id_column')::name;
    EXCEPTION WHEN others THEN
        RETURN jsonb_build_object(
            'api_version', 'ii42_model_v1',
            'operation', 'mutable_contract_status',
            'index_name', index_name::text,
            'mutable_lifecycle_requested', true,
            'mutable_product_ready', false,
            'mutable_product_blocker',
                'mutable_lifecycle_relation_unavailable',
            'status_error', SQLERRM
        );
    END;

    SELECT
        indexed.indrelid::regclass,
        attribute.attnum,
        attribute.attnotnull
    INTO source_table, document_id_attnum, document_id_not_null
    FROM pg_catalog.pg_index AS indexed
    JOIN pg_catalog.pg_attribute AS attribute
      ON attribute.attrelid = indexed.indrelid
     AND attribute.attname = document_id_column
     AND NOT attribute.attisdropped
    WHERE indexed.indexrelid = index_name::oid;
    IF source_table IS NULL THEN
        blocker := 'document_id_column_unavailable';
    ELSIF NOT document_id_not_null THEN
        blocker := 'document_id_column_nullable';
    END IF;

    IF blocker = 'none' THEN
        SELECT EXISTS (
            SELECT 1
            FROM pg_catalog.pg_index AS identity_index
            WHERE identity_index.indrelid = source_table::oid
              AND identity_index.indisunique
              AND identity_index.indisvalid
              AND identity_index.indisready
              AND identity_index.indimmediate
              AND identity_index.indpred IS NULL
              AND identity_index.indexprs IS NULL
              AND identity_index.indnkeyatts = 1
              AND identity_index.indkey[0] = document_id_attnum
        )
        INTO document_id_unique;
        IF NOT document_id_unique THEN
            blocker := 'document_id_column_not_unique';
        END IF;
    END IF;

    SELECT count(*) = 12
    INTO overlay_contract_valid
    FROM (
        VALUES
            ('index_oid', 'oid'::regtype, true),
            ('index_name', 'text'::regtype, true),
            ('generation_id', 'text'::regtype, true),
            ('doc_key', 'text'::regtype, true),
            ('heap_tid', 'tid'::regtype, false),
            ('base_doc_ord', 'int4'::regtype, false),
            ('operation', 'text'::regtype, true),
            ('atom_ids', 'int4[]'::regtype, false),
            ('atom_weights', 'real[]'::regtype, false),
            ('atom_sources', 'int2[]'::regtype, false),
            ('metadata', 'jsonb'::regtype, true),
            ('updated_at', 'timestamptz'::regtype, true)
    ) AS expected(column_name, type_oid, not_null_required)
    JOIN pg_catalog.pg_attribute AS attribute
      ON attribute.attrelid = overlay_table::oid
     AND attribute.attname = expected.column_name
     AND attribute.atttypid = expected.type_oid
     AND NOT attribute.attisdropped
     AND (
        NOT expected.not_null_required
        OR attribute.attnotnull
     );

    SELECT count(*) = 16
    INTO debt_contract_valid
    FROM (
        VALUES
            ('index_oid', 'oid'::regtype, true),
            ('index_name', 'text'::regtype, true),
            ('generation_id', 'text'::regtype, true),
            ('doc_key', 'text'::regtype, true),
            ('heap_tid', 'tid'::regtype, false),
            ('base_doc_ord', 'int4'::regtype, false),
            ('operation', 'text'::regtype, true),
            ('state', 'text'::regtype, true),
            ('input_text', 'text'::regtype, false),
            ('input_text_hash', 'text'::regtype, false),
            ('input_bytes', 'int8'::regtype, true),
            ('attempt_count', 'int4'::regtype, true),
            ('last_error', 'text'::regtype, false),
            ('metadata', 'jsonb'::regtype, true),
            ('updated_at', 'timestamptz'::regtype, true),
            ('resolved_at', 'timestamptz'::regtype, false)
    ) AS expected(column_name, type_oid, not_null_required)
    JOIN pg_catalog.pg_attribute AS attribute
      ON attribute.attrelid = debt_table::oid
     AND attribute.attname = expected.column_name
     AND attribute.atttypid = expected.type_oid
     AND NOT attribute.attisdropped
     AND (
        NOT expected.not_null_required
        OR attribute.attnotnull
     );

    SELECT count(*) = 8
    INTO identity_contract_valid
    FROM (
        VALUES
            ('index_oid', 'oid'::regtype, true),
            ('index_name', 'text'::regtype, true),
            ('doc_key', 'text'::regtype, true),
            ('heap_tid', 'tid'::regtype, true),
            ('base_doc_ord', 'int4'::regtype, false),
            ('state', 'text'::regtype, true),
            ('metadata', 'jsonb'::regtype, true),
            ('updated_at', 'timestamptz'::regtype, true)
    ) AS expected(column_name, type_oid, not_null_required)
    JOIN pg_catalog.pg_attribute AS attribute
      ON attribute.attrelid = identity_table::oid
     AND attribute.attname = expected.column_name
     AND attribute.atttypid = expected.type_oid
     AND NOT attribute.attisdropped
     AND (
        NOT expected.not_null_required
        OR attribute.attnotnull
     );

    SELECT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_index AS key_index
        JOIN pg_catalog.pg_attribute AS key_1
          ON key_1.attrelid = key_index.indrelid
         AND key_1.attname = 'index_oid'
        JOIN pg_catalog.pg_attribute AS key_2
          ON key_2.attrelid = key_index.indrelid
         AND key_2.attname = 'generation_id'
        JOIN pg_catalog.pg_attribute AS key_3
          ON key_3.attrelid = key_index.indrelid
         AND key_3.attname = 'doc_key'
        WHERE key_index.indrelid = overlay_table::oid
          AND key_index.indisunique
          AND key_index.indisvalid
          AND key_index.indisready
          AND key_index.indimmediate
          AND key_index.indpred IS NULL
          AND key_index.indexprs IS NULL
          AND key_index.indnkeyatts = 3
          AND key_index.indkey[0] = key_1.attnum
          AND key_index.indkey[1] = key_2.attnum
          AND key_index.indkey[2] = key_3.attnum
    )
    INTO overlay_key_valid;

    SELECT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_index AS key_index
        JOIN pg_catalog.pg_attribute AS key_1
          ON key_1.attrelid = key_index.indrelid
         AND key_1.attname = 'index_oid'
        JOIN pg_catalog.pg_attribute AS key_2
          ON key_2.attrelid = key_index.indrelid
         AND key_2.attname = 'generation_id'
        JOIN pg_catalog.pg_attribute AS key_3
          ON key_3.attrelid = key_index.indrelid
         AND key_3.attname = 'doc_key'
        WHERE key_index.indrelid = debt_table::oid
          AND key_index.indisunique
          AND key_index.indisvalid
          AND key_index.indisready
          AND key_index.indimmediate
          AND key_index.indpred IS NULL
          AND key_index.indexprs IS NULL
          AND key_index.indnkeyatts = 3
          AND key_index.indkey[0] = key_1.attnum
          AND key_index.indkey[1] = key_2.attnum
          AND key_index.indkey[2] = key_3.attnum
    )
    INTO debt_key_valid;

    SELECT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_index AS key_index
        JOIN pg_catalog.pg_attribute AS key_1
          ON key_1.attrelid = key_index.indrelid
         AND key_1.attname = 'index_oid'
        JOIN pg_catalog.pg_attribute AS key_2
          ON key_2.attrelid = key_index.indrelid
         AND key_2.attname = 'heap_tid'
        WHERE key_index.indrelid = identity_table::oid
          AND key_index.indisunique
          AND key_index.indisvalid
          AND key_index.indisready
          AND key_index.indimmediate
          AND key_index.indpred IS NULL
          AND key_index.indexprs IS NULL
          AND key_index.indnkeyatts = 2
          AND key_index.indkey[0] = key_1.attnum
          AND key_index.indkey[1] = key_2.attnum
    )
    INTO identity_tid_key_valid;

    SELECT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_index AS key_index
        JOIN pg_catalog.pg_attribute AS key_1
          ON key_1.attrelid = key_index.indrelid
         AND key_1.attname = 'index_oid'
        JOIN pg_catalog.pg_attribute AS key_2
          ON key_2.attrelid = key_index.indrelid
         AND key_2.attname = 'doc_key'
        WHERE key_index.indrelid = identity_table::oid
          AND key_index.indisunique
          AND key_index.indisvalid
          AND key_index.indisready
          AND key_index.indimmediate
          AND key_index.indpred IS NOT NULL
          AND key_index.indexprs IS NULL
          AND key_index.indnkeyatts = 2
          AND key_index.indkey[0] = key_1.attnum
          AND key_index.indkey[1] = key_2.attnum
          AND pg_catalog.pg_get_expr(
                key_index.indpred,
                key_index.indrelid
              ) = '(state = ''current''::text)'
    )
    INTO identity_current_key_valid;

    IF blocker = 'none' AND (
        NOT overlay_contract_valid OR NOT overlay_key_valid
    ) THEN
        blocker := 'semantic_overlay_table_invalid';
    ELSIF blocker = 'none' AND (
        NOT debt_contract_valid OR NOT debt_key_valid
    ) THEN
        blocker := 'semantic_debt_table_invalid';
    ELSIF blocker = 'none' AND (
        NOT identity_contract_valid
        OR NOT identity_tid_key_valid
        OR NOT identity_current_key_valid
    ) THEN
        blocker := 'document_identity_table_invalid';
    END IF;

    product_ready := blocker = 'none';
    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'mutable_contract_status',
        'index_name', index_name::text,
        'mutable_lifecycle_requested', true,
        'mutable_product_ready', product_ready,
        'mutable_product_blocker', blocker,
        'semantic_overlay_table', overlay_table::text,
        'semantic_debt_table', debt_table::text,
        'document_identity_table', identity_table::text,
        'source_table', source_table::text,
        'document_id_column', document_id_column::text,
        'document_id_not_null', document_id_not_null,
        'document_id_unique', document_id_unique,
        'sidecar_contract_valid',
            overlay_contract_valid
            AND debt_contract_valid
            AND identity_contract_valid
            AND overlay_key_valid
            AND debt_key_valid
            AND identity_tid_key_valid
            AND identity_current_key_valid
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_contract_status(regclass) IS
$ii42_comment$
Validate the complete mutable model-index contract without scanning corpus
rows. This is the single readiness authority used by deployment status and the
public query path: any mutable-only reloption requests this contract, and all
sidecar relations, immediate keys, stable-ID constraints, and the indexed
source relation must agree before mutable product search is enabled.
$ii42_comment$;

CREATE FUNCTION ii42_model_deployment_status(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    model_options jsonb := '{}'::jsonb;
    index_status jsonb;
    runtime_status jsonb;
    scoring_status jsonb;
    status_error text;
    generation_ready boolean := false;
    scoring_ready boolean := false;
    runtime_ready boolean := false;
    mutable_lifecycle_requested boolean := false;
    mutable_product_ready boolean := true;
    mutable_product_blocker text := 'none';
    mutable_contract jsonb;
BEGIN
    BEGIN
        model_options := ii42_index_model_options(index_name);
        mutable_contract :=
            ii42_model_mutable_contract_status(index_name);
        mutable_lifecycle_requested := COALESCE(
            (
                mutable_contract
                ->>'mutable_lifecycle_requested'
            )::boolean,
            false
        );
        mutable_product_ready := COALESCE(
            (mutable_contract->>'mutable_product_ready')::boolean,
            false
        );
        mutable_product_blocker := COALESCE(
            mutable_contract->>'mutable_product_blocker',
            'mutable_contract_unavailable'
        );
    EXCEPTION WHEN others THEN
        mutable_product_ready := false;
        mutable_product_blocker := 'model_options_unavailable';
        status_error := SQLERRM;
    END;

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
            AND runtime_ready AND mutable_product_ready,
        'mutable_lifecycle_requested', mutable_lifecycle_requested,
        'mutable_product_ready', mutable_product_ready,
        'mutable_product_blocker', mutable_product_blocker,
        'mutable_contract', mutable_contract,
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
    tokenizer_artifact_name text;
    tokenizer_error text;
    runtime_name text;
    max_batch_size int4;
    max_atoms int4;
BEGIN
    runtime_options := ii42_model_runtime_options(index_name);
    runtime_name := runtime_options->>'runtime';
    tokenizer_artifact_name := CASE
        WHEN runtime_options->>'runtime_abi' =
            'ii42_p2_unified_text_atoms_v1'
            THEN 'tokenizer_config'
        ELSE 'tokenizer'
    END;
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
            tokenizer_artifact_name
        );
    EXCEPTION WHEN others THEN
        tokenizer_error := SQLERRM;
    END;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'index_name', index_name::text,
        'model_id', runtime_options->>'model_id',
        'runtime', runtime_name,
        'runtime_abi', runtime_options->>'runtime_abi',
        'model_format', runtime_options->>'model_format',
        'runtime_io', runtime_options->'runtime_io',
        'runtime_output', runtime_options->'runtime_output',
        'tokenizer', jsonb_build_object(
            'artifact_declared',
                runtime_options->'manifest'->'artifacts'
                    ? tokenizer_artifact_name,
            'artifact_name', tokenizer_artifact_name,
            'artifact_loaded', tokenizer_artifact IS NOT NULL,
            'artifact_error', tokenizer_error,
            'config', tokenizer_artifact,
            'supported_builtin_types', jsonb_build_array(
                'ii42_token_hash_v1',
                'ii42_fixture_tokenizer',
                'roberta_byte_bpe'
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
'Return the runtime decode model-agnostic tokenizer/output/batch decode contract for an II-42 model-backed index.';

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
'Atom-query helper for model-backed ii42 indexes. It resolves generation metadata from an ii42 index and queries a precomputed evidence-atom generation.';

CREATE FUNCTION ii42_model_query_atoms_with_ids(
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
        q.doc_id,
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
    FROM ii42_evidence_atom_query_by_id_with_ids(
        (config->>'generation_table')::regclass,
        config->>'generation_id',
        query_atoms,
        query_weights,
        k,
        doc_tids
    ) AS q;
END;
$$;

COMMENT ON FUNCTION ii42_model_query_atoms_with_ids(
    regclass,
    int4[],
    real[],
    int4,
    tid[]
) IS
'Atom-query helper for model-backed ii42 indexes that also returns document ids carried by the active generation.';

CREATE FUNCTION ii42_model_mutable_query_atoms(
    index_name regclass,
    overlay_table regclass,
    input_query_atoms int4[],
    input_query_weights real[],
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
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
    delta_generation_id text;
    delta_generation bytea;
    delta_metadata jsonb;
    overlay_signature jsonb;
    model_delta_signature text;
    use_relation_model_delta boolean := false;
    use_materialized_delta boolean := false;
    generation_table_delta_current boolean := false;
    generation_table_payload_validation text;
    generation_table_payload_valid boolean := false;
    generation_table_payload_error text;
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
            #>>'{generation_metadata,base_doc_ids_authoritative}'
        )::boolean,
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

    IF overlay_delta_rows = 0 AND overlay_tombstone_rows = 0 THEN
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
        RETURN;
    END IF;

    IF to_regclass('pg_temp.ii42_mutable_tombstones') IS NULL THEN
        CREATE TEMP TABLE ii42_mutable_tombstones (
            doc_key text,
            heap_tid tid,
            base_doc_ord int4
        ) ON COMMIT PRESERVE ROWS;
    ELSE
        TRUNCATE pg_temp.ii42_mutable_tombstones;
    END IF;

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

    IF to_regclass('pg_temp.ii42_mutable_delta_keys') IS NULL THEN
        CREATE TEMP TABLE ii42_mutable_delta_keys (
            doc_key text PRIMARY KEY
        ) ON COMMIT PRESERVE ROWS;
    ELSE
        TRUNCATE pg_temp.ii42_mutable_delta_keys;
    END IF;

    IF overlay_delta_rows > 0 THEN
        EXECUTE format(
            'INSERT INTO pg_temp.ii42_mutable_delta_keys (doc_key) '
            || 'SELECT doc_key FROM %s '
            || 'WHERE index_oid = $1 '
            || 'AND generation_id = $2 '
            || 'AND operation = ''delta''',
            overlay_table
        )
        USING index_name::oid, generation_id;
    END IF;

    delta_generation_id :=
        ii42_model_mutable_semantic_delta_generation_id(index_name);
    IF overlay_delta_rows > 0 THEN
        overlay_signature := ii42_model_mutable_overlay_signature(
            overlay_table,
            index_name
        );
        model_delta_signature := md5(overlay_signature::text);
        use_relation_model_delta := true;
        use_materialized_delta := true;
    END IF;
    effective_delta_rows := overlay_delta_rows;

    IF effective_delta_rows > 0 THEN
        IF to_regclass('pg_temp.ii42_mutable_delta_hits') IS NULL THEN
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
            ) ON COMMIT PRESERVE ROWS;
        ELSE
            TRUNCATE pg_temp.ii42_mutable_delta_hits;
        END IF;

        IF use_materialized_delta THEN
            /*
             * Shared/materialized delta queries should not copy full atom arrays
             * into backend temp storage. The generation row or shared holder owns
             * scoring; the backend only maps returned doc ordinals back to heap
             * identity for the final merge.
             */
            IF to_regclass('pg_temp.ii42_mutable_delta_map') IS NULL THEN
                CREATE TEMP TABLE ii42_mutable_delta_map (
                    delta_doc_ord int4 PRIMARY KEY,
                    doc_key text NOT NULL,
                    heap_tid tid
                ) ON COMMIT PRESERVE ROWS;
            ELSE
                TRUNCATE pg_temp.ii42_mutable_delta_map;
            END IF;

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

            IF use_relation_model_delta THEN
                BEGIN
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
                    FROM ii42_evidence_atom_query_relation_delta(
                        index_name,
                        model_delta_signature,
                        overlay_delta_rows,
                        input_query_atoms,
                        input_query_weights,
                        query_limit
                    ) AS d
                    JOIN pg_temp.ii42_mutable_delta_map AS m
                        ON m.delta_doc_ord = d.doc_ord;
                EXCEPTION WHEN others THEN
                    use_relation_model_delta := false;
                    PERFORM ii42_index_touch_maintenance();
                    BEGIN
                        EXECUTE format(
                            'SELECT metadata, generation FROM %s '
                            || 'WHERE generation_id = $1',
                            generation_table
                        )
                        INTO delta_metadata, delta_generation
                        USING delta_generation_id;
                        IF delta_metadata IS NOT NULL THEN
                            generation_table_payload_validation :=
                                ii42_evidence_atom_validate(delta_generation);
                            generation_table_payload_valid :=
                                generation_table_payload_validation
                                LIKE '%valid=true%';
                        END IF;
                    EXCEPTION WHEN others THEN
                        delta_metadata := NULL;
                        delta_generation := NULL;
                        generation_table_payload_validation := NULL;
                        generation_table_payload_valid := false;
                        generation_table_payload_error := SQLERRM;
                    END;
                    generation_table_delta_current :=
                        generation_table_payload_valid
                        AND COALESCE(
                            delta_metadata->>'role' = 'semantic_delta',
                            false
                        )
                        AND COALESCE(
                            delta_metadata->>'base_generation_id' =
                                generation_id,
                            false
                        )
                        AND COALESCE(
                            delta_metadata->'overlay_signature' =
                                overlay_signature,
                            false
                        );
                    IF NOT generation_table_delta_current THEN
                        use_materialized_delta := false;
                        IF consistency_policy = 'realtime' THEN
                            RAISE;
                        END IF;
                    ELSE
                        /*
                         * This is the exceptional REINDEX/rebuild window, not
                         * the normal query route. A signature-fenced generation
                         * fallback is authoritative even when it has not yet
                         * been published to the shared holder; the generation
                         * query may perform one bounded backend attachment.
                         */
                        use_materialized_delta := true;
                    END IF;
                END;
            END IF;

            IF use_materialized_delta AND NOT use_relation_model_delta THEN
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
        END IF;

        IF NOT use_materialized_delta THEN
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
                WHERE tomb.doc_key = CASE
                    WHEN base_doc_ids_authoritative THEN COALESCE(
                        NULLIF(b.doc_id, ''),
                        format('base_doc_ord:%s', b.doc_ord)
                    )
                    ELSE format('base_doc_ord:%s', b.doc_ord)
                END
                   OR tomb.base_doc_ord = b.doc_ord
                   OR (
                        b.ctid IS NOT NULL
                        AND tomb.heap_tid IS NOT NULL
                        AND tomb.heap_tid = b.ctid
                   )
            )
            AND NOT EXISTS (
                SELECT 1
                FROM pg_temp.ii42_mutable_delta_keys AS delta_key
                WHERE delta_key.doc_key = CASE
                    WHEN base_doc_ids_authoritative THEN COALESCE(
                        NULLIF(b.doc_id, ''),
                        format('base_doc_ord:%s', b.doc_ord)
                    )
                    ELSE format('base_doc_ord:%s', b.doc_ord)
                END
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
                WHERE tomb.doc_key = CASE
                    WHEN base_doc_ids_authoritative THEN COALESCE(
                        NULLIF(b.doc_id, ''),
                        format('base_doc_ord:%s', b.doc_ord)
                    )
                    ELSE format('base_doc_ord:%s', b.doc_ord)
                END
                   OR tomb.base_doc_ord = b.doc_ord
                   OR (
                        b.ctid IS NOT NULL
                        AND tomb.heap_tid IS NOT NULL
                        AND tomb.heap_tid = b.ctid
                   )
            )
            AND NOT EXISTS (
                SELECT 1
                FROM pg_temp.ii42_mutable_delta_keys AS delta_key
                WHERE delta_key.doc_key = CASE
                    WHEN base_doc_ids_authoritative THEN COALESCE(
                        NULLIF(b.doc_id, ''),
                        format('base_doc_ord:%s', b.doc_ord)
                    )
                    ELSE format('base_doc_ord:%s', b.doc_ord)
                END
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
    tid[]
) IS
$ii42_comment$
mutable lifecycle base+delta+tombstone atom query. It reads the immutable model-backed base
generation and relation-owned overlay rows through one ranking surface. The
product path never builds a caller-backend semantic delta generation; it uses a
validated relation-owned model delta when current. A validated generation row
is retained only as a migration and rebuild fallback; otherwise eventual mode
performs a base-only read and wakes the shared sparse lifecycle worker.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_query_atoms(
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
        doc_tids
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_atoms(
    regclass,
    int4[],
    real[],
    int4,
    tid[]
) IS
$ii42_comment$
mutable lifecycle configured mutable atom query. It resolves `semantic_overlay_table` from
the ii42 index reloptions and then runs the base+delta+tombstone query. It
never builds semantic delta rows in the caller backend. Realtime model-backed
indexes fail fast when pending semantic debt or unpublished overlay rows would
require an eventual base-only semantic freshness downgrade.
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
            'api_version', 'ii42_model_v1',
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
            'api_version', 'ii42_model_v1',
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
instead of propagating the exception. This is the mutable lifecycle query-time failure
accounting boundary for product helpers: normal query functions still fail fast,
while status/probe callers can record a non-mutating encoder failure without
touching semantic debt, posting storage, or mutable overlays.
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
a C entrypoint while keeping model-session ownership in the shared runtime
holder.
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
            'ii42_model_mutable_query_text(regclass,text,integer,tid[])'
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
        'api_version', 'ii42_model_v1',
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
        'query_time_encoder_integration_path',
            'sql_and_c_spi_shared_runtime_service',
        'product_query_model_session_owner', 'shared_runtime_service',
        'shared_holder_encoder_queue_required', true,
        'shared_holder_encoder_queue_owner', 'shared_runtime_service',
        'runtime_service_required_for_product_query', true,
        'query_time_encoder_service_policy',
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
Report mutable lifecycle query-time text-encoder readiness for model-backed ii42 indexes.
This status intentionally separates the SQL product helper path, which is
attached through ii42_model_query_text/ii42_model_mutable_query_text, the C/SPI
normal encode wrapper, and the C/SPI try-encode failure-accounting wrapper. The
index AM does not own model sessions on the product path; all text encoding goes
through the shared runtime-service holder.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_query_text(
    index_name regclass,
    overlay_table regclass,
    query_text text,
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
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
BEGIN
    IF k IS NULL OR k <= 0 THEN
        RAISE EXCEPTION 'ii42 mutable model query k must be positive';
    END IF;
    IF NULLIF(query_text, '') IS NULL THEN
        RAISE EXCEPTION 'ii42 mutable model query text must not be empty';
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
        doc_tids
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_text(
    regclass,
    regclass,
    text,
    int4,
    tid[]
) IS
$ii42_comment$
mutable lifecycle string-to-atoms mutable query. It uses the configured model runtime and
then queries immutable base generation plus SQL delta/tombstone overlay through
the same ranking surface. Semantic delta scoring prefers the current
relation-owned model delta and uses a validated generation row only as a
migration or rebuild fallback. Otherwise the query performs a base-only
eventual read and wakes the worker.
$ii42_comment$;

CREATE FUNCTION ii42_model_mutable_query_text(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 100,
    doc_tids tid[] DEFAULT NULL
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
        doc_tids
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_mutable_query_text(
    regclass,
    text,
    int4,
    tid[]
) IS
$ii42_comment$
mutable lifecycle configured mutable text query. It resolves `semantic_overlay_table` from
the ii42 index reloptions and then runs the base+delta+tombstone text query.
It prefers the current relation-owned model delta, uses the validated generation
row only as a migration or rebuild fallback, and otherwise uses base-only
eventual reads plus worker wakeup. Atom-query orchestration is the single
semantic freshness and materialization authority; text queries do not repeat
the expensive full delta audit before runtime encoding.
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
Lower-level string-to-atoms query boundary for model-backed ii42 indexes.
Current builds validate runtime metadata and support deterministic mock
fixtures; ONNX Runtime execution uses this contract when the runtime-enabled
build and shared runtime worker are available.
$ii42_comment$;

CREATE FUNCTION ii42_model_query_text_with_ids(
    index_name regclass,
    query_text text,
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
    FROM ii42_model_query_atoms_with_ids(
        index_name,
        query_atoms,
        query_weights,
        k,
        doc_tids
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_query_text_with_ids(
    regclass,
    text,
    int4,
    tid[]
) IS
'Product evaluation string-to-atoms query boundary that also returns document ids carried by the active generation.';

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
    mutable_contract jsonb;
    mutable_lifecycle_requested boolean := false;
    overlay_table regclass;
    identity_table regclass;
    source_table regclass;
    document_id_column name;
    document_id_type text;
BEGIN
    options := ii42_index_model_options(index_name);
    mutable_contract := ii42_model_mutable_contract_status(index_name);
    mutable_lifecycle_requested := COALESCE(
        (
            mutable_contract
            ->>'mutable_lifecycle_requested'
        )::boolean,
        false
    );
    IF NOT COALESCE(
        (mutable_contract->>'mutable_product_ready')::boolean,
        false
    ) THEN
        RAISE EXCEPTION
            'mutable model search is not ready for %',
            index_name
            USING DETAIL = format(
                'blocker=%s',
                COALESCE(
                    mutable_contract->>'mutable_product_blocker',
                    'mutable_contract_unavailable'
                )
            ),
            HINT =
                'Repair the complete mutable lifecycle contract before '
                || 'using ii42_model_search.';
    END IF;

    IF mutable_lifecycle_requested THEN
        overlay_table := (options->>'semantic_overlay_table')::regclass;
        identity_table := (options->>'document_identity_table')::regclass;
        document_id_column := (options->>'document_id_column')::name;
        SELECT
            indexed.indrelid::regclass,
            pg_catalog.format_type(attribute.atttypid, attribute.atttypmod)
        INTO source_table, document_id_type
        FROM pg_catalog.pg_index AS indexed
        JOIN pg_catalog.pg_attribute AS attribute
          ON attribute.attrelid = indexed.indrelid
         AND attribute.attname = document_id_column
         AND NOT attribute.attisdropped
        WHERE indexed.indexrelid = index_name::oid;
        IF source_table IS NULL OR document_id_type IS NULL THEN
            RAISE EXCEPTION
                'mutable model search cannot resolve document identity column % for %',
                document_id_column,
                index_name;
        END IF;
        RETURN QUERY EXECUTE format(
            'SELECT '
            || 'row_number() OVER (ORDER BY q.rank)::int4, '
            || 'source.ctid, '
            || 'q.doc_ord, q.score, q.selected_terms, '
            || 'q.candidate_docs, q.scored_docs, '
            || '0::int8, 0::int8, q.candidate_postings, '
            || '0::int8, 0::int8, 0::int8, '
            || 'q.rerank_doc_terms, q.memory_bytes '
            || 'FROM ii42_model_mutable_query_text('
            || '$1, $2, $3, $4, $5) AS q '
            || 'JOIN %s AS identity '
            || 'ON identity.index_oid = $1::oid '
            || 'AND identity.doc_key = q.doc_key '
            || 'AND identity.state = ''current'' '
            || 'JOIN %s AS source '
            || 'ON source.%I = q.doc_key::%s '
            || 'ORDER BY q.rank',
            identity_table,
            source_table,
            document_id_column,
            document_id_type
        ) USING index_name, overlay_table, query_text, k, doc_tids;
        RETURN;
    END IF;

    RETURN QUERY
    SELECT *
    FROM ii42_model_query_text(index_name, query_text, k, doc_tids);
END;
$$;

COMMENT ON FUNCTION ii42_model_search(regclass, text, int4, tid[]) IS
$ii42_comment$
The single product-facing string-first unified-posting search entrypoint. It
keeps the existing BM25-only ii42_search API unchanged. A complete mutable
contract selects the base+delta+tombstone route and projects it back to the
stable query result shape. Any mutable reloption activates that complete
contract; partial sidecar configuration, invalid sidecar schemas, or an
unstable source ID fails closed instead of falling back to immutable search. A
current identity row is mandatory for returned rows. The ledger validates
logical lifecycle state while the indexed source table resolves the current
physical TID, including after a HOT or non-indexed-column update. An index with
no mutable reloptions uses the immutable generation query.
$ii42_comment$;

CREATE FUNCTION ii42_model_drop_index(
    index_name regclass
)
RETURNS jsonb
LANGUAGE plpgsql VOLATILE PARALLEL UNSAFE
SET search_path FROM CURRENT
AS $$
DECLARE
    options jsonb;
    old_index_oid oid := index_name::oid;
    old_index_name text := index_name::text;
    index_schema name;
    index_relation name;
    overlay_table regclass;
    debt_table regclass;
    identity_table regclass;
    generation_table regclass;
    semantic_delta_generation_id text;
    overlay_rows_deleted int8 := 0;
    debt_rows_deleted int8 := 0;
    identity_rows_deleted int8 := 0;
    semantic_delta_deleted boolean := false;
BEGIN
    options := ii42_index_model_options(index_name);
    SELECT namespace.nspname, relation.relname
    INTO index_schema, index_relation
    FROM pg_catalog.pg_class AS relation
    JOIN pg_catalog.pg_namespace AS namespace
      ON namespace.oid = relation.relnamespace
    WHERE relation.oid = old_index_oid;
    IF index_schema IS NULL OR index_relation IS NULL THEN
        RAISE EXCEPTION 'ii42 model index % does not exist', old_index_name;
    END IF;

    IF NULLIF(options->>'semantic_overlay_table', '') IS NOT NULL THEN
        overlay_table := pg_catalog.to_regclass(
            options->>'semantic_overlay_table'
        );
    END IF;
    IF NULLIF(options->>'semantic_debt_table', '') IS NOT NULL THEN
        debt_table := pg_catalog.to_regclass(
            options->>'semantic_debt_table'
        );
    END IF;
    IF NULLIF(options->>'document_identity_table', '') IS NOT NULL THEN
        identity_table := pg_catalog.to_regclass(
            options->>'document_identity_table'
        );
    END IF;
    IF NULLIF(options->>'generation_table', '') IS NOT NULL THEN
        generation_table := pg_catalog.to_regclass(
            options->>'generation_table'
        );
    END IF;
    IF generation_table IS NOT NULL
        AND NULLIF(options->>'generation_id', '') IS NOT NULL THEN
        semantic_delta_generation_id := format(
            '%s.semantic_delta.%s',
            options->>'generation_id',
            old_index_oid
        );
    END IF;

    /*
     * DROP takes the relation locks before sidecar cleanup. Once it succeeds,
     * no writer or maintenance worker can publish new rows for the old OID.
     * Any later cleanup failure rolls the DDL back with this transaction.
     */
    EXECUTE format('DROP INDEX %I.%I', index_schema, index_relation);

    IF overlay_table IS NOT NULL THEN
        EXECUTE format(
            'DELETE FROM %s WHERE index_oid = $1',
            overlay_table
        ) USING old_index_oid;
        GET DIAGNOSTICS overlay_rows_deleted = ROW_COUNT;
    END IF;
    IF debt_table IS NOT NULL THEN
        EXECUTE format(
            'DELETE FROM %s WHERE index_oid = $1',
            debt_table
        ) USING old_index_oid;
        GET DIAGNOSTICS debt_rows_deleted = ROW_COUNT;
    END IF;
    IF identity_table IS NOT NULL THEN
        EXECUTE format(
            'DELETE FROM %s WHERE index_oid = $1',
            identity_table
        ) USING old_index_oid;
        GET DIAGNOSTICS identity_rows_deleted = ROW_COUNT;
    END IF;
    IF generation_table IS NOT NULL
        AND semantic_delta_generation_id IS NOT NULL THEN
        semantic_delta_deleted := ii42_sae_generation_delete(
            generation_table,
            semantic_delta_generation_id
        );
    END IF;

    RETURN jsonb_build_object(
        'api_version', 'ii42_model_v1',
        'operation', 'model_drop_index',
        'index_name', old_index_name,
        'index_oid', old_index_oid,
        'index_dropped', true,
        'overlay_rows_deleted', overlay_rows_deleted,
        'debt_rows_deleted', debt_rows_deleted,
        'identity_rows_deleted', identity_rows_deleted,
        'semantic_delta_generation_id', semantic_delta_generation_id,
        'semantic_delta_deleted', semantic_delta_deleted,
        'base_generation_preserved', true
    );
END;
$$;

COMMENT ON FUNCTION ii42_model_drop_index(regclass) IS
$ii42_comment$
Drop one model-backed ii42 index and atomically remove rows owned by its old
index OID from the configured overlay, debt, and identity relations. The
derived semantic-delta generation is removed; the immutable base generation is
preserved because generation tables may be shared or retained for rollback.
An already-missing sidecar is tolerated for recovery; any cleanup failure rolls
the drop back. This is blocking DDL and must be serialized with other schema
DDL on the same index. This is the official model-index teardown path.
$ii42_comment$;
