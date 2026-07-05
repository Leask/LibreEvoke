from scripts.audit_m604_p1_scorer_gap import QueryAtoms
from scripts.audit_m604_p1_scorer_gap import enrich_candidate_rows
from scripts.audit_m604_p1_scorer_gap import filter_query_ids
from scripts.audit_m604_p1_scorer_gap import missing_positive_rows
from scripts.audit_m604_p1_scorer_gap import positive_gap_category
from scripts.audit_m604_p1_scorer_gap import stable_query_sample
from scripts.audit_m604_p1_scorer_gap import summarize_positive_gaps


def test_positive_gap_category_distinguishes_miss_hit_and_under_rank() -> None:
    assert positive_gap_category(None, top_k=100) == 'candidate_miss'
    assert positive_gap_category({'fused_rank': 17}, top_k=100) == 'top100_hit'
    assert positive_gap_category(
        {'fused_rank': 250},
        top_k=100,
    ) == 'candidate_present_under_ranked'
    assert positive_gap_category(
        {'fused_rank': None, 'p1_rank': 9},
        top_k=100,
    ) == 'candidate_present_under_ranked'
    assert positive_gap_category(
        {'candidate_present': False, 'fused_rank': None},
        top_k=100,
    ) == 'candidate_miss'


def test_summarize_positive_gaps_uses_complete_qrels_for_misses() -> None:
    summary = summarize_positive_gaps(
        candidate_rows_by_query={
            'q1': [
                {
                    'doc_id': 'd1',
                    'fused_rank': 3,
                    'p1_rank': 7,
                    'bm25_rank': None,
                },
                {
                    'doc_id': 'd2',
                    'fused_rank': 140,
                    'p1_rank': None,
                    'bm25_rank': 9,
                },
            ],
        },
        qrels_by_query={
            'q1': {
                'd1': 1.0,
                'd2': 1.0,
                'd3': 1.0,
            },
        },
        top_k=100,
    )

    assert summary['positive_count'] == 3
    assert summary['positive_categories'] == {
        'candidate_miss': 1,
        'candidate_present_under_ranked': 1,
        'top100_hit': 1,
    }
    assert summary['bm25_rescue_only_positives'] == 1
    assert summary['semantic_only_positives'] == 1


def test_enrich_candidate_rows_adds_labels_and_rank_features() -> None:
    rows = enrich_candidate_rows(
        [
            {
                'doc_id': 'd1',
                'fused_rank': 1,
                'fused_score': 2.0,
                'p1_rank': 2,
                'p1_score': 10.0,
                'bm25_rank': None,
                'bm25_score': None,
            },
            {
                'doc_id': 'd2',
                'fused_rank': 2,
                'fused_score': 1.0,
                'p1_rank': None,
                'p1_score': None,
                'bm25_rank': 4,
                'bm25_score': 3.0,
            },
        ],
        dataset='toy',
        query_id='q1',
        qrels={'d2': 1.0},
    )

    assert rows[0]['label'] == 0
    assert rows[0]['candidate_present'] is True
    assert rows[0]['p1_rr'] == 0.5
    assert rows[0]['bm25_rr'] == 0.0
    assert rows[1]['label'] == 1
    assert rows[1]['bm25_rr'] == 0.25
    assert rows[1]['p1_rr'] == 0.0
    assert rows[0]['fused_zscore'] == 1.0
    assert rows[1]['fused_zscore'] == -1.0


def test_missing_positive_rows_emit_qrel_only_candidates() -> None:
    rows = missing_positive_rows(
        dataset='toy',
        query_id='q1',
        present_rows=[{'doc_id': 'd1'}],
        qrels={
            'd1': 1.0,
            'd2': 2.0,
        },
    )

    assert rows == [
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'd2',
            'candidate_present': False,
            'label': 1,
            'rel_score': 2.0,
            'fused_rank': None,
            'fused_score': None,
            'fused_zscore': None,
            'p1_rank': None,
            'p1_score': None,
            'p1_zscore': None,
            'p1_rr': 0.0,
            'bm25_rank': None,
            'bm25_score': None,
            'bm25_zscore': None,
            'bm25_rr': 0.0,
            'source_count': None,
            'source_names': None,
            'raw_values': None,
            'normalized_scores': None,
            'weighted_scores': None,
            'source_ranks': None,
        },
    ]


def test_stable_query_sample_is_deterministic_and_bounded() -> None:
    queries = [
        QueryAtoms(
            query_id=f'q{i}',
            text='text',
            atom_ids=[i],
            atom_impacts=[1.0],
        )
        for i in range(20)
    ]

    first = stable_query_sample(
        queries,
        sample_queries=5,
        sample_salt='salt',
    )
    second = stable_query_sample(
        queries,
        sample_queries=5,
        sample_salt='salt',
    )

    assert [query.query_id for query in first] == [
        query.query_id for query in second
    ]
    assert len(first) == 5


def test_filter_query_ids_keeps_requested_queries_only() -> None:
    queries = [
        QueryAtoms(
            query_id='q1',
            text='text',
            atom_ids=[1],
            atom_impacts=[1.0],
        ),
        QueryAtoms(
            query_id='q2',
            text='text',
            atom_ids=[2],
            atom_impacts=[1.0],
        ),
    ]

    filtered = filter_query_ids(queries, query_ids={'q2', 'q3'})

    assert [query.query_id for query in filtered] == ['q2']
