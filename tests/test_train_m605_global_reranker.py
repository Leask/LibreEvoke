from scripts.train_m605_global_reranker import FEATURES
from scripts.train_m605_global_reranker import feature_vector
from scripts.train_m605_global_reranker import metrics_for_query
from scripts.train_m605_global_reranker import stable_query_split
from scripts.train_m605_global_reranker import train_model
from scripts.train_m605_global_reranker import evaluate_rows

import numpy as np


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


def test_train_gbdt_model_has_decision_scores() -> None:
    rows = [
        {
            'candidate_present': True,
            'fused_rank': 1,
            'label': 0,
            'p1_score': 0.0,
            'split': 'train',
        },
        {
            'candidate_present': True,
            'fused_rank': 2,
            'label': 1,
            'p1_score': 2.0,
            'split': 'train',
        },
        {
            'candidate_present': True,
            'fused_rank': 3,
            'label': 0,
            'p1_score': 0.2,
            'split': 'train',
        },
        {
            'candidate_present': True,
            'fused_rank': 4,
            'label': 1,
            'p1_score': 3.0,
            'split': 'train',
        },
    ]

    model = train_model(
        rows,
        gbdt_estimators=2,
        gbdt_learning_rate=0.05,
        gbdt_max_depth=1,
        max_iter=50,
        model_kind='gbdt',
        positive_weight_multiplier=1.0,
        regularization_c=1.0,
    )

    scores = model.predict([
        feature_vector({'fused_rank': 1, 'p1_score': 0.0}),
        feature_vector({'fused_rank': 2, 'p1_score': 3.0}),
    ])
    assert scores.shape == (2,)


def test_train_pairwise_linear_prefers_positive_candidate() -> None:
    rows = [
        {
            'candidate_present': True,
            'doc_id': 'd1',
            'fused_rank': 150,
            'label': 1,
            'p1_score': 3.0,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'candidate_present': True,
            'doc_id': 'd2',
            'fused_rank': 1,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'candidate_present': True,
            'doc_id': 'd3',
            'fused_rank': 160,
            'label': 1,
            'p1_score': 2.5,
            'query_id': 'q2',
            'split': 'train',
        },
        {
            'candidate_present': True,
            'doc_id': 'd4',
            'fused_rank': 2,
            'label': 0,
            'p1_score': 0.2,
            'query_id': 'q2',
            'split': 'train',
        },
    ]

    model = train_model(
        rows,
        gbdt_estimators=2,
        gbdt_learning_rate=0.05,
        gbdt_max_depth=1,
        max_iter=50,
        model_kind='pairwise_linear',
        pairwise_hard_negatives=2,
        pairwise_max_pairs_per_query=4,
        pairwise_positive_rank_min=101,
        positive_weight_multiplier=1.0,
        regularization_c=1.0,
    )

    scores = model.decision_function(np.asarray([
        feature_vector({'fused_rank': 1, 'p1_score': 0.0}),
        feature_vector({'fused_rank': 150, 'p1_score': 3.0}),
    ], dtype=np.float64))
    assert scores[1] > scores[0]


def test_evaluate_rows_can_preserve_top_k_before_reranking() -> None:
    class ScoreByP1:
        def decision_function(self, matrix):
            return matrix[:, FEATURES.index('p1_score')]

    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd1',
            'fused_rank': 1,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
            'split': 'eval',
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd2',
            'fused_rank': 2,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
            'split': 'eval',
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd3',
            'fused_rank': 3,
            'label': 1,
            'p1_score': 10.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'split': 'eval',
        },
    ]

    free = evaluate_rows(
        rows,
        model=ScoreByP1(),
        preserve_top_k=0,
        split='eval',
    )
    guarded = evaluate_rows(
        rows,
        model=ScoreByP1(),
        preserve_top_k=1,
        split='eval',
    )

    assert free['macro']['mrr_at_20'] == 1.0
    assert guarded['macro']['mrr_at_20'] == 0.5
