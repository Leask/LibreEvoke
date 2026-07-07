from scripts.audit_m691_retrieval_teacher_proposal_expansion import (
    event_matches_mode,
)
from scripts.audit_m691_retrieval_teacher_proposal_expansion import (
    filter_grouped_events,
)
from scripts.audit_m691_retrieval_teacher_proposal_expansion import (
    source_safe_recall_count,
)


def test_event_matches_modes() -> None:
    event = {
        'dense_hit_at_100': False,
        'event_in_m675': True,
        'positive_doc_features': {'bm25_rank': 12},
        'positive_support': {'shared_atom_count': 9},
        'teacher_sources': [
            'bm25_high_rank_positive',
            'support_shared_positive',
        ],
    }

    assert event_matches_mode(event, 'all')
    assert event_matches_mode(event, 'm675_promoted')
    assert event_matches_mode(event, 'bm25_high')
    assert event_matches_mode(event, 'support_shared')
    assert event_matches_mode(event, 'dense_miss')
    assert not event_matches_mode(event, 'dense_hit')


def test_filter_grouped_events_keeps_nonempty_queries() -> None:
    grouped = {
        'd': {
            'q1': [{'event_in_m675': True}],
            'q2': [{'event_in_m675': False}],
        },
    }

    filtered = filter_grouped_events(grouped, mode='m675_promoted')

    assert set(filtered['d']) == {'q1'}


def test_source_safe_recall_count() -> None:
    baseline = {
        'metrics': {
            'candidate_upper_bound': 1.0,
            'map_at_100': 0.5,
            'mrr_at_20': 0.5,
            'ndcg_at_10': 0.5,
            'recall_at_100': 0.5,
        },
        'top95_overlap': 1.0,
    }
    candidate = {
        'metrics': {
            'candidate_upper_bound': 1.0,
            'map_at_100': 0.8,
            'mrr_at_20': 0.8,
            'ndcg_at_10': 0.8,
            'recall_at_100': 0.8,
        },
        'top95_overlap': 1.0,
    }

    counts = source_safe_recall_count(
        [{'baseline': baseline, 'rank_safe_oracle': candidate}],
        source='rank_safe_oracle',
        tolerance=1e-12,
        top95_floor=0.997,
    )

    assert counts['recall_bearing_rows'] == 1
    assert counts['safe_recall_bearing_rows'] == 1
    assert counts['safe_rows'] == 1
