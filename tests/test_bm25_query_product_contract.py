from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AM = (ROOT / 'src' / 'ii42_am.c').read_text(encoding='utf-8')
PRELOAD = (ROOT / 'src' / 'ii42_am_preload.c').read_text(encoding='utf-8')
CONTROL_SQL = (ROOT / 'ii42.control').read_text(encoding='utf-8')
VERSION = CONTROL_SQL.split("default_version = '", 1)[1].split("'", 1)[0]
INSTALL_SQL = (ROOT / 'sql' / f'ii42--{VERSION}.sql').read_text(
    encoding='utf-8',
)


def function_body(name: str, next_name: str) -> str:
    start = AM.index(f'\n{name}(')
    end = AM.index(f'\n{next_name}(', start)
    return AM[start:end]


def test_backend_local_bm25_fallback_requires_no_shared_runtime() -> None:
    bounded = function_body(
        'ii42_am_bounded_bm25_snapshot_admitted',
        'ii42_am_require_bounded_bm25_snapshot',
    )
    admission = function_body(
        'ii42_am_no_shared_runtime_bm25_fallback_admitted',
        'ii42_am_query_token_ids_cached',
    )

    assert 'ii42_am_sae_enabled(index_relation)' in bounded
    assert 'ii42_workspace_cache_bytes <= 0' in bounded
    assert 'ii42_am_relation_nblocks(index_relation) *' in bounded
    assert 'relation_bytes <= (uint64) ii42_workspace_cache_bytes' in bounded
    assert 'ii42_am_preload_available()' in admission
    assert 'ii42_am_bounded_bm25_snapshot_admitted(' in admission


def test_weight_mask_snapshot_is_finitely_bounded() -> None:
    requirement = function_body(
        'ii42_am_require_bounded_bm25_snapshot',
        'ii42_am_no_shared_runtime_bm25_fallback_admitted',
    )

    assert 'ii42_am_bounded_bm25_snapshot_admitted(' in requirement
    assert 'ERRCODE_PROGRAM_LIMIT_EXCEEDED' in requirement
    assert 'ii42.workspace_cache_bytes' in requirement
    assert AM.count('"weight_mask"') >= 3


def test_backend_snapshot_cache_reuses_idle_entries_across_indexes() -> None:
    cache_entry = function_body(
        'ii42_am_cache_get_unleased_entry',
        'ii42_am_cache_get_entry',
    )

    assert 'ii42_am_cache_entry **entries;' in AM
    assert 'entry = ii42_am_cache.entries[i];' in cache_entry
    assert 'if (entry->lease_count == 0)' in cache_entry
    assert 'ii42_am_cache_entry_reset(entry);' in cache_entry
    assert 'entry->index_oid = index_oid;' in cache_entry
    assert 'II42_AM_BACKEND_SNAPSHOT_CACHE_LIMIT' in cache_entry


def test_backend_snapshot_budget_is_aggregate_and_releases_peak_entries() -> None:
    release = function_body(
        'ii42_am_cache_release_lease',
        'ii42_am_cache_workspace_bytes',
    )
    budget = function_body(
        'ii42_am_cache_require_snapshot_budget',
        'ii42_am_cache_entry_matches',
    )
    attach = function_body(
        'ii42_am_get_cached_segment_index',
        'ii42_am_get_cached_index_internal',
    )

    assert 'ii42_am_cache_has_other_idle_snapshot(entry)' in release
    assert 'ii42_am_cache_entry_reset(entry);' in release
    assert 'ii42_am_cache_active_snapshot_bytes(target_entry)' in budget
    assert 'relation_bytes > budget_bytes - active_bytes' in budget
    assert 'ii42.workspace_cache_bytes' in budget
    assert 'ii42_am_cache_require_snapshot_budget(' in attach


def test_backend_snapshot_peak_drain_keeps_one_materialized_idle_entry() -> None:
    idle = function_body(
        'ii42_am_cache_has_other_idle_snapshot',
        'ii42_am_cache_release_lease',
    )

    assert 'entry != excluded_entry' in idle
    assert 'entry->lease_count == 0' in idle
    assert 'entry->mcxt != NULL' in idle


def test_public_bm25_searches_prefer_shared_fold_then_page_native() -> None:
    assert AM.count(
        '!ii42_am_no_shared_runtime_bm25_fallback_admitted('
    ) == 3
    assert AM.count('ii42_am_prepare_page_native_search_state(') >= 3


def test_field_aware_diagnostic_uses_common_query_dispatcher() -> None:
    field_aware = function_body(
        'ii42_field_aware_query_tokens',
        'ii42_search_ids',
    )

    assert 'ii42_am_build_field_query(' in field_aware
    assert 'ii42_am_prepare_page_native_search_state(' in field_aware
    assert 'ii42_am_get_cached_segment_index(' not in field_aware
    assert 'ii42_am_get_cached_index(' not in field_aware


def test_root_embedded_resident_fold_is_rebuilt_after_reclamation() -> None:
    start = PRELOAD.index('\nii42_am_preload_kind_rekey_safe(')
    end = PRELOAD.index(
        '\nii42_am_preload_payload_size_valid(',
        start,
    )
    rekey_safe = PRELOAD[start:end]
    rekey_start = PRELOAD.index('\nii42_am_preload_rekey_generation(')
    rekey_end = PRELOAD.index(
        '\nii42_am_preload_retire_exact(',
        rekey_start,
    )
    rekey = PRELOAD[rekey_start:rekey_end]

    assert 'II42_AM_PRELOAD_RESIDENT_FOLD' not in rekey_safe
    assert 'ii42_am_preload_kind_rekey_safe(kind)' in rekey
    assert 'ii42_am_preload_retire_entry_locked(entry);' in rekey


def test_obsolete_preload_reservation_cannot_be_republished() -> None:
    publish_start = PRELOAD.index('\nii42_am_preload_publish_token(')
    publish_end = PRELOAD.index(
        '\nii42_am_preload_reserve(',
        publish_start,
    )
    publish = PRELOAD[publish_start:publish_end]

    assert 'entry->in_use && !entry->obsolete' in publish
    assert 'return published;' in publish
    assert 'bool\nii42_am_preload_reservation_commit(' in PRELOAD


def test_preload_eviction_preserves_higher_priority_relations() -> None:
    start = PRELOAD.index(
        '\nii42_am_preload_entry_relation_evictable('
    )
    end = PRELOAD.index(
        '\nii42_am_preload_has_evictable_relation_locked(',
        start,
    )
    eviction = PRELOAD[start:end]

    assert 'entry->auto_preload_priority >' in eviction
    assert 'ii42_am_auto_preload_priority(index_relation)' in eviction
    assert eviction.index(
        'ii42_am_preload_entry_same_generation('
    ) < eviction.rindex('entry->auto_preload_priority >')


def test_resident_fold_materialization_has_admission_preflight() -> None:
    prewarm = function_body(
        'ii42_am_prewarm_unified_generation',
        'ii42_am_cache_ensure_capacity',
    )

    preflight = prewarm.index('ii42_am_preload_status_snapshot(')
    materialize = prewarm.index('ii42_segment_pages_load_sealed_snapshot(')
    assert preflight < materialize
    assert 'resident_fold_admitted' in prewarm
    assert 'II42_AM_PRELOAD_ADMISSION_ADMISSIBLE' in prewarm
    marker_check = prewarm.index('II42_AM_PRELOAD_UNIFIED_WARM')
    assert marker_check < preflight


def test_resident_fold_publication_does_not_rescan_full_payload() -> None:
    source = (ROOT / 'src' / 'ii42_am_resident_fold.c').read_text()
    fill_start = source.index('\nii42_am_resident_fold_fill(')
    fill_end = source.index(
        '\nii42_am_resident_fold_publish(',
        fill_start,
    )
    fill = source[fill_start:fill_end]

    assert '#define II42_AM_RESIDENT_FOLD_VERSION 2' in source
    assert 'uint64 reserved;' in source
    assert 'ii42_am_resident_fold_checksum' not in source
    assert 'memset(block, 0, block_size)' not in fill
    assert 'memset(target, 0, sizeof(*target))' in fill
    assert 'ii42_am_resident_fold_block_valid(block, block_size)' in fill


def test_shared_exact_root_fold_precedes_page_native_context_loading() -> None:
    query_path = function_body(
        'ii42_am_prepare_page_native_filtered_search_state_at_root',
        'ii42_am_prepare_page_native_search_state_at_root',
    )
    resident_attempt = query_path.index(
        'ii42_am_try_shared_resident_fold_search('
    )
    page_native_load = query_path.index(
        'ii42_segment_pages_load_query_context('
    )

    assert resident_attempt < page_native_load
    resident_path = function_body(
        'ii42_am_try_shared_resident_fold_search',
        'ii42_am_try_shared_hot_fold_search',
    )
    assert 'root->active_l0.record_count != 0' in resident_path
    assert 'root->pending_l0.record_count != 0' in resident_path
    assert (
        'ii42_am_resident_fold_root_id(&view) != root->root_id'
        in resident_path
    )


def test_filtered_search_bypasses_term_major_shared_fold() -> None:
    resident = function_body(
        'ii42_am_try_shared_resident_fold_search',
        'ii42_am_try_shared_hot_fold_search',
    )
    query_path = function_body(
        'ii42_am_prepare_page_native_filtered_search_state_at_root',
        'ii42_am_prepare_page_native_search_state_at_root',
    )

    assert 'query_len == 0 || filter != NULL ||' in resident
    resolved = query_path.index('effective_filter = &cleanup->resolved_filter;')
    filtered_resident = query_path.index(
        'ii42_am_try_shared_resident_fold_search(',
        resolved,
    )
    page_topk = query_path.index('ii42_page_query_topk_filtered(')
    assert resolved < filtered_resident < page_topk


def test_page_native_projection_batches_document_block_reads() -> None:
    resolver = function_body(
        'ii42_am_resolve_page_native_ranked_tids',
        'ii42_am_tid_filter_contains',
    )

    assert 'qsort(' in resolver
    assert 'ii42_segment_pages_load_query_document_block(' in resolver
    assert 'refs[block_end].block_id == block_id' in resolver
    assert 'ii42_am_document_record_tid(' in resolver


def test_readiness_status_does_not_hash_model_artifacts() -> None:
    status_start = INSTALL_SQL.index(
        'CREATE FUNCTION ii42_index_status(index_name regclass)'
    )
    status_end = INSTALL_SQL.index(
        'CREATE FUNCTION ii42_index_audit(index_name regclass)',
        status_start,
    )
    status = INSTALL_SQL[status_start:status_end]
    audit_end = INSTALL_SQL.index(
        'CREATE FUNCTION ii42_index_drop(index_name regclass)',
        status_end,
    )
    audit = INSTALL_SQL[status_end:audit_end]

    assert 'ii42_index_checkout_validate_internal' not in status
    assert "'model_artifacts_valid', NULL" in status
    assert 'ii42_index_checkout_validate_internal' in audit
    assert 'ii42_index_generation_audit_internal' in audit


def test_structured_overlap_exposes_partial_gin_predicate() -> None:
    source = (ROOT / 'src' / 'ii42_filter.c').read_text()

    assert 'cardinality(source.%s) > 0 AND source.%s && ' in source


def test_filtered_bmp_admission_uses_predicate_domain() -> None:
    source = (ROOT / 'src' / 'ii42_page_query.c').read_text()
    start = source.index(
        'if (!ii42_test_force_semantic_bmp &&\n'
        '        !restrict_to_allowed_blocks &&'
    )
    admission = source[start:source.index('{', start)]

    assert '!restrict_to_allowed_blocks' in admission
    assert 'allowed_superblocks[ref->superblock_id] == 0' in source
    assert 'allowed_blocks[block_id] == 0' in source


def test_filtered_exact_path_prefers_bmp_before_block_cursor_fallback() -> None:
    source = (ROOT / 'src' / 'ii42_page_query.c').read_text()
    filtered_branch = source.split(
        'if (projection == NULL && filter != NULL)',
        1,
    )[1].split('else if (projection == NULL)', 1)[0]

    bmp_position = filtered_branch.find(
        'ii42_page_query_try_score_semantic_bmp('
    )
    cursor_position = filtered_branch.find(
        'ii42_page_query_score_positive_blocks('
    )

    assert bmp_position >= 0
    assert cursor_position > bmp_position
    assert 'if (result_status == II42_OK && !scored)' in filtered_branch


def test_filtered_bmp_materializes_only_allowed_document_lengths() -> None:
    source = (ROOT / 'src' / 'ii42_page_query.c').read_text()
    bmp_start = source.index('ii42_page_query_try_score_semantic_bmp(')
    bmp_end = source.index(
        '\nstatic bool\nii42_page_query_term_at_a_time_budget(',
        bmp_start,
    )
    bmp = source[bmp_start:bmp_end]
    restricted = bmp.index('if (restrict_to_allowed_blocks)')
    unrestricted = bmp.index(
        'else if (!ii42_segment_pages_load_query_document_lengths(',
        restricted,
    )

    assert 'allowed_document_bitmap[byte_index]' in bmp[
        restricted:unrestricted
    ]
    assert 'ii42_page_query_load_document(' in bmp[
        restricted:unrestricted
    ]
    assert 'ii42_segment_pages_visit_query_document_records(' not in bmp[
        restricted:unrestricted
    ]


def test_forward_row_reader_caches_each_chunk_directory() -> None:
    header = (ROOT / 'src' / 'ii42_segment_pages.h').read_text()
    source = (ROOT / 'src' / 'ii42_segment_pages.c').read_text()

    assert 'uint32 *row_offsets;' in header
    assert 'uint32 row_offset_count;' in header
    assert 'reader->row_offsets[offset_index] =' in source
    assert 'row_start = reader->row_offsets[row];' in source
    assert 'row_end = reader->row_offsets[row + UINT32_C(1)];' in source
    assert 'reader->header.row_offsets_offset +' not in source[
        source.index(
            'ii42_segment_pages_score_semantic_accelerator_forward_row_internal('
        ):source.index(
            '\nvoid\nii42_segment_pages_score_semantic_accelerator_forward_row(',
        )
    ]


def test_forward_row_reader_reuses_page_sized_payload_windows() -> None:
    header = (ROOT / 'src' / 'ii42_segment_pages.h').read_text()
    source = (ROOT / 'src' / 'ii42_segment_pages.c').read_text()

    assert 'Size row_window_offset;' in header
    assert 'Size row_window_size;' in header
    assert 'II42_SEGMENT_FORWARD_ROW_WINDOW_BYTES' in source
    assert 'row_start < reader->row_window_offset' in source
    assert 'row_end > reader->row_window_offset +' in source
    assert 'row_view = reader->row_bytes +' in source


def test_include_scope_filter_uses_same_root_and_exact_fallback() -> None:
    am = (ROOT / 'src' / 'ii42_am.c').read_text(encoding='utf-8')
    options = (
        ROOT / 'src' / 'ii42_am_options.c'
    ).read_text(encoding='utf-8')
    scope = (ROOT / 'src' / 'ii42_scope_pg.c').read_text(encoding='utf-8')
    filter_source = (
        ROOT / 'src' / 'ii42_filter.c'
    ).read_text(encoding='utf-8')

    assert 'amroutine->amcaninclude = true;' in am
    assert 'return index_relation->rd_index->indnkeyatts;' in options
    assert 'ii42_scope_build_for_index(' in scope
    assert 'source.document_tids' in (
        ROOT / 'src' / 'ii42_am_accelerator.c'
    ).read_text(encoding='utf-8')
    assert 'ii42_filter_try_scope_bitmap(' in am
    assert 'ii42_filter_collect_tid_keys(' in am
    segment_pages = (
        ROOT / 'src' / 'ii42_segment_pages.c'
    ).read_text(encoding='utf-8')
    assert 'root->active_l0.record_count != 0' in segment_pages
    assert 'root->pending_l0.record_count != 0' in segment_pages
    assert 'ii42_filter_scope_parse(' in filter_source
