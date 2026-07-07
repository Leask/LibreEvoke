from collections import Counter

from scripts.build_m681_broader_retrieval_teacher import positive_sources
from scripts.build_m681_broader_retrieval_teacher import split_name
from scripts.build_m681_broader_retrieval_teacher import stable_bucket
from scripts.build_m681_broader_retrieval_teacher import summarize_events


def test_stable_bucket_is_deterministic_and_bounded() -> None:
    left = stable_bucket(bucket_count=5, dataset='fiqa', query_id='q1')
    right = stable_bucket(bucket_count=5, dataset='fiqa', query_id='q1')

    assert left == right
    assert 0 <= left < 5


def test_positive_sources_include_retrieval_and_floor_signals() -> None:
    sources = positive_sources(
        bm25_positive_rank=50,
        dense_hit_at_100=False,
        event_in_m675=True,
        features={'bm25_rank': 12},
        support={'shared_atom_count': 9},
        support_shared_min=8,
    )

    assert sources == [
        'under_ranked_qrels_positive',
        'bm25_high_rank_positive',
        'dense_miss_retrieval_positive',
        'support_shared_positive',
        'm675_promoted_positive',
    ]


def test_summarize_events_reports_broader_teacher_counts() -> None:
    events = [
        {
            'dense_hit_at_100': False,
            'event_in_m675': False,
            'positive_doc_features': {'bm25_rank': 10},
            'positive_support': {'shared_atom_count': 12},
            'split': 'train',
            'teacher_sources': [
                'under_ranked_qrels_positive',
                'bm25_high_rank_positive',
                'dense_miss_retrieval_positive',
                'support_shared_positive',
            ],
        },
        {
            'dense_hit_at_100': True,
            'event_in_m675': True,
            'positive_doc_features': {'bm25_rank': None},
            'positive_support': {'shared_atom_count': 3},
            'split': 'holdout',
            'teacher_sources': [
                'under_ranked_qrels_positive',
                'dense_hit_floor_positive',
                'm675_promoted_positive',
            ],
        },
    ]
    counters = Counter({
        'candidate_miss_positive': 1,
        'positive_qrels': 5,
        'top100_positive': 2,
        'under_ranked_positive': 2,
    })

    summary = summarize_events(events, counters)

    assert summary['event_count'] == 2
    assert summary['dense_miss_event_share'] == 0.5
    assert summary['bm25_high_rank_event_share'] == 0.5
    assert summary['m675_overlap_share'] == 0.5
    assert summary['train_event_count'] == 1
    assert summary['holdout_event_count'] == 1


def test_split_name_marks_holdout_bucket() -> None:
    assert split_name(bucket=2, holdout_bucket=2) == 'holdout'
    assert split_name(bucket=3, holdout_bucket=2) == 'train'
