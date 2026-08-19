from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AM = (ROOT / 'src' / 'ii42_am.c').read_text(encoding='utf-8')
DIRECTORY = (
    ROOT / 'src' / 'ii42_semantic_accelerator_directory.h'
).read_text(encoding='utf-8')
PAGE_QUERY = (ROOT / 'src' / 'ii42_page_query.c').read_text(
    encoding='utf-8',
)
SEGMENTS = (ROOT / 'src' / 'ii42_segments.c').read_text(
    encoding='utf-8',
)
SEGMENT_PAGES = (ROOT / 'src' / 'ii42_segment_pages.c').read_text(
    encoding='utf-8',
)


def test_promoted_accelerator_policy_is_the_product_default() -> None:
    for required in (
        '#define II42_SEMANTIC_ACCELERATOR_POLICY_BLOCK_LOCAL_FORWARD_INT8',
        '#define II42_SEMANTIC_ACCELERATOR_POLICY_ADAPTIVE_FORWARD_INT8',
        '#define II42_SEMANTIC_ACCELERATOR_POLICY_SCOPE_FORWARD_INT8',
        'II42_SEMANTIC_ACCELERATOR_POLICY_SCOPE_FORWARD_INT8',
        'II42_SEMANTIC_ACCELERATOR_RETAINED_DOCUMENT_CAP UINT32_C(64)',
    ):
        assert required in DIRECTORY

    for required in (
        'bool ii42_semantic_accelerator_disabled = false;',
        'double ii42_semantic_accelerator_heap_factor = 0.7;',
        'int ii42_semantic_accelerator_candidate_multiplier = 64;',
        'bool ii42_semantic_accelerator_bound_residual_candidates = true;',
        'bool ii42_semantic_accelerator_accumulate_residual_candidates = true;',
        'score_context.direct_rows =',
        'ii42_semantic_accelerator_bound_residual_candidates &&',
    ):
        assert required in PAGE_QUERY

    for required in (
        '"ii42.test_disable_semantic_accelerator"',
        '&ii42_semantic_accelerator_disabled',
        '&ii42_semantic_accelerator_heap_factor',
        '&ii42_semantic_accelerator_candidate_multiplier',
        '&ii42_semantic_accelerator_bound_residual_candidates',
        '&ii42_semantic_accelerator_accumulate_residual_candidates',
    ):
        assert required in AM


def test_filtered_accelerator_prefers_transposed_forward_route() -> None:
    filtered_start = PAGE_QUERY.index(
        'score_context.allowed_forward_chunk_counts ='
    )
    filtered = PAGE_QUERY[
        filtered_start:
        PAGE_QUERY.index(
            'for (size_t term_index = 0;',
            filtered_start,
        )
    ]

    assert 'ii42_page_query_score_filtered_forward_transposed(' in filtered
    assert 'ii42_page_query_score_filtered_forward(' in filtered
    assert 'ii42_page_query_score_filtered_forward_transposed(' in (
        filtered.split('ii42_page_query_score_filtered_forward(')[0]
    )


def test_unqualified_lossy_routes_remain_disabled_by_default() -> None:
    for required in (
        'bool ii42_test_semantic_accelerator_seed_bmp = false;',
        'bool ii42_test_semantic_accelerator_summarize_residual_candidates = '
        'false;',
        'double ii42_test_query_max_df_ratio = 1.0;',
        'double ii42_test_query_semantic_error_budget_ratio = 0.0;',
        'double ii42_test_query_semantic_impact_floor_ratio = 0.0;',
    ):
        assert required in PAGE_QUERY


def test_root_successors_invalidate_derived_accelerator() -> None:
    identity_start = SEGMENTS.index(
        '\nii42_segment_manifest_build_identity(',
    )
    identity_end = SEGMENTS.index(
        '\nstatic uint64_t\nii42_manifest_authority_u32(',
        identity_start,
    )
    identity = SEGMENTS[identity_start:identity_end]

    assert '~II42_SEGMENT_MANIFEST_FLAG_SEMANTIC_ACCELERATOR' in identity
    assert '&next_manifest->semantic_accelerator_directory' in identity
    assert 'memset(' in identity


def test_retirement_and_reachability_own_every_accelerator_child() -> None:
    for required in (
        'old_manifest->semantic_accelerator_directory.start_block',
        'accelerator_directory.terms[',
        'accelerator_directory.forward_chunks[',
        'accelerator_directory.scope_object',
        'ii42_segment_pages_inventory_add_object_ref(',
    ):
        assert required in SEGMENT_PAGES


def test_large_single_accelerator_retirement_is_reclaimable() -> None:
    for required in (
        '#define II42_AM_RECLAIM_RETIRED_RANGE_THRESHOLD UINT32_C(16)',
        '#define II42_AM_RECLAIM_ACTION_BLOCK_BUDGET UINT32_C(8192)',
        '#define II42_AM_RECLAIM_RETIRED_BLOCK_THRESHOLD',
        'ii42_am_retired_reclamation_due(',
        'range_blocks >= II42_AM_RECLAIM_RETIRED_BLOCK_THRESHOLD -',
        'if (!ii42_am_retired_reclamation_due(&old_manifest))',
        'ii42_am_acquire_convergent_reclamation_arena(',
        'II42_AM_RECLAIM_ACTION_BLOCK_BUDGET,',
        'due = ii42_am_retired_reclamation_due(&manifest);',
    ):
        assert required in AM

    for required in (
        'ii42_segment_pages_prepare_cow_reclaim_ranges(',
        'owner_manifest_id <= manifest->manifest_id',
        'ii42_flag_matches_inherited_object_ref(',
    ):
        assert required in SEGMENT_PAGES or required in SEGMENTS


def test_large_root_residual_workspace_fails_closed() -> None:
    for required in (
        'II42_PAGE_QUERY_TERM_AT_A_TIME_LIMIT / sizeof(float)',
        'stats->semantic_accelerator_fallback = true;',
        'ii42_test_semantic_accelerator_summarize_residual_candidates',
    ):
        assert required in PAGE_QUERY


def test_residual_lexical_candidates_use_the_product_bm25_score() -> None:
    for required in (
        'residual_lexical_neutral',
        'context->resident_document_lengths == NULL',
        'context->resident_document_length_count !=',
        'ii42_score_tfc(',
        'context->resident_document_lengths[',
        'residual_idf * tfc',
    ):
        assert required in PAGE_QUERY

    assert 'ii42_am_attach_page_native_document_lengths(' in AM
    assert '&cleanup->document_lengths_lease' in AM
