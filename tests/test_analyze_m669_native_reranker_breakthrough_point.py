import json

from scripts.analyze_m669_native_reranker_breakthrough_point import (
    make_recommendation,
)
from scripts.analyze_m669_native_reranker_breakthrough_point import (
    summarize_feature_separability,
)
from scripts.analyze_m669_native_reranker_breakthrough_point import (
    summarize_gaps,
)
from scripts.analyze_m669_native_reranker_breakthrough_point import (
    summarize_m605,
)


def test_gap_summary_separates_hits_under_rank_and_misses() -> None:
    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd1',
            'fused_rank': 3,
            'label': 1,
            'query_id': 'q1',
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd2',
            'fused_rank': 150,
            'label': 1,
            'query_id': 'q1',
        },
        {
            'candidate_present': False,
            'dataset': 'toy',
            'doc_id': 'd3',
            'fused_rank': None,
            'label': 1,
            'query_id': 'q1',
        },
    ]

    summary = summarize_gaps(rows, top_k=100)

    assert summary['positive_count'] == 3
    assert summary['weighted']['top100_hit'] == 1
    assert summary['weighted']['under_ranked'] == 1
    assert summary['weighted']['candidate_miss'] == 1


def test_feature_separability_uses_query_local_bottom_slots() -> None:
    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'p',
            'fused_rank': 150,
            'label': 1,
            'p1_score': 10.0,
            'query_id': 'q1',
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'n',
            'fused_rank': 95,
            'label': 0,
            'p1_score': 1.0,
            'query_id': 'q1',
        },
    ]

    summary = summarize_feature_separability(
        rows,
        bottom_start_rank=80,
        top_k=100,
    )

    assert summary['selected_feature'] == 'p1_score'
    assert summary['selected_query_pairwise_auc'] == 1.0


def test_m605_summary_counts_accepted_and_guard_harm(tmp_path) -> None:
    summary_path = tmp_path / 'summary.json'
    summary_path.write_text(
        json.dumps({
            'rows': [
                {
                    'accepted': False,
                    'delta': {
                        'map_at_100': 0.2,
                        'recall_at_100': 0.1,
                    },
                    'harmed_guard_datasets': ['cqadupstack'],
                    'status': 'rejected_guard_harm',
                },
                {
                    'accepted': True,
                    'delta': {
                        'map_at_100': 0.1,
                        'recall_at_100': 0.3,
                    },
                    'harmed_guard_datasets': [],
                    'status': 'accepted',
                },
            ],
        }),
        encoding='utf-8',
    )

    output = summarize_m605([summary_path])

    assert output['accepted_count'] == 1
    assert output['best_recall_delta'] == 0.3
    assert output['best_map_delta'] == 0.2
    assert output['harmed_guard_datasets'] == {'cqadupstack': 1}


def test_recommendation_stops_weak_feature_reranker() -> None:
    recommendation = make_recommendation(
        gap={
            'weighted': {
                'candidate_miss_rate': 0.1,
                'under_ranked_rate': 0.4,
            },
        },
        m605={
            'accepted_count': 0,
        },
        separability={
            'selected_query_pairwise_auc': 0.52,
        },
    )

    assert recommendation == 'do_not_continue_current_feature_reranker'
