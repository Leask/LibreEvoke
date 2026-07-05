from scripts.train_m605_global_reranker import FEATURES
from scripts.train_m605_global_reranker import feature_vector
from scripts.train_m605_global_reranker import metrics_for_query
from scripts.train_m605_global_reranker import stable_query_split


def test_stable_query_split_is_deterministic() -> None:
    first = stable_query_split(
        'query-1',
        split_salt='salt',
        train_fraction=0.8,
    )
    second = stable_query_split(
        'query-1',
        split_salt='salt',
        train_fraction=0.8,
    )

    assert first == second
    assert first in {'train', 'eval'}


def test_feature_vector_excludes_dataset_identity() -> None:
    row = {
        'dataset': 'must-not-be-feature',
        'fused_rank': 2,
        'fused_score': 1.5,
        'fused_zscore': 0.7,
        'p1_rank': None,
        'p1_score': None,
        'p1_zscore': None,
        'p1_rr': 0.0,
        'bm25_rank': 4,
        'bm25_score': 3.0,
        'bm25_zscore': -0.2,
        'bm25_rr': 0.25,
        'source_count': 1,
    }

    assert 'dataset' not in FEATURES
    assert feature_vector(row) == [
        1.5,
        0.7,
        0.0,
        0.0,
        0.0,
        3.0,
        -0.2,
        0.25,
        1.0,
        1.0,
        0.0,
        1.0,
    ]


def test_metrics_for_query_counts_candidate_misses_in_denominator() -> None:
    metrics = metrics_for_query(
        ['d1'],
        {
            'd1': 1.0,
            'd2': 1.0,
        },
        {'d1'},
    )

    assert metrics['candidate_upper_bound'] == 0.5
    assert metrics['recall_at_100'] == 0.5
    assert metrics['map_at_100'] == 0.5
    assert metrics['mrr_at_20'] == 1.0
