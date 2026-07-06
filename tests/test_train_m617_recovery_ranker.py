import argparse
import json

import numpy as np

from scripts.train_m617_recovery_ranker import FEATURES
from scripts.train_m617_recovery_ranker import feature_vector
from scripts.train_m617_recovery_ranker import gate_status
from scripts.train_m617_recovery_ranker import ranked_rows
from scripts.train_m617_recovery_ranker import run
from scripts.train_m617_recovery_ranker import train_pairwise_recovery_model


def test_feature_vector_excludes_dataset_and_dense_reference() -> None:
    row = {
        'bm25_rank': 10,
        'bm25_score': 4.0,
        'bm25_zscore': 2.0,
        'dataset': 'must-not-be-feature',
        'dense_hit_at_k': True,
        'dense_rank': 3,
        'fused_rank': 20,
        'fused_score': 2.5,
        'fused_zscore': 1.5,
        'p1_rank': 5,
        'p1_score': 1.0,
        'p1_zscore': 0.5,
        'source_count': 2,
    }

    assert 'dataset' not in FEATURES
    assert 'dense_rank' not in FEATURES
    assert 'dense_hit_at_k' not in FEATURES
    assert feature_vector(row) == [
        2.5,
        1.5,
        1.0,
        0.5,
        4.0,
        2.0,
        0.2,
        0.1,
        0.05,
        2.0,
        -1.5,
        1.0,
        -0.5,
        -3.0,
        1.0,
        1.0,
    ]


def test_pairwise_recovery_model_prefers_under_ranked_positive() -> None:
    rows = [
        {
            'dataset': 'toy',
            'doc_id': 'p1',
            'fused_rank': 150,
            'label': 1,
            'p1_score': 4.0,
            'query_id': 'q1',
            'recovery_target': True,
            'dense_miss_recovery_target': True,
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'doc_id': 'n1',
            'fused_rank': 1,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'doc_id': 'p2',
            'fused_rank': 140,
            'label': 1,
            'p1_score': 3.0,
            'query_id': 'q2',
            'recovery_target': True,
            'dense_miss_recovery_target': True,
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'doc_id': 'n2',
            'fused_rank': 2,
            'label': 0,
            'p1_score': 0.1,
            'query_id': 'q2',
            'split': 'train',
        },
    ]

    model, stats = train_pairwise_recovery_model(
        rows,
        dense_miss_recovery_weight=4.0,
        hard_negatives=4,
        max_iter=100,
        max_pairs_per_query=8,
        recovery_weight=2.0,
        regularization_c=1.0,
    )
    scores = model.decision_function(np.asarray([
        feature_vector(rows[1]),
        feature_vector(rows[0]),
    ], dtype=np.float64))

    assert stats['pair_count'] == 2
    assert scores[1] > scores[0]


def test_gate_rejects_when_recall_does_not_improve() -> None:
    baseline = {
        'macro': {
            'map_at_100': 0.2,
            'mrr_at_20': 0.5,
            'ndcg_at_10': 0.4,
            'recall_at_100': 0.3,
        },
    }
    candidate = {
        'macro': {
            'map_at_100': 0.3,
            'mrr_at_20': 0.5,
            'ndcg_at_10': 0.4,
            'recall_at_100': 0.3,
        },
    }

    assert gate_status(
        baseline=baseline,
        candidate=candidate,
        mrr_tolerance=0.001,
        ndcg_tolerance=0.001,
    ) == 'rejected_no_recall_map_gain'


def test_run_writes_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm616.jsonl'
    rows = [
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'p1',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 120,
            'p1_score': 4.0,
            'split': 'train',
            'recovery_target': True,
            'dense_miss_recovery_target': True,
        },
        {
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'n1',
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': 1,
            'p1_score': 0.0,
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'query_id': 'q2',
            'doc_id': 'p2',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 120,
            'p1_score': 4.0,
            'split': 'eval',
            'recovery_target': True,
            'dense_miss_recovery_target': True,
        },
        {
            'dataset': 'toy',
            'query_id': 'q2',
            'doc_id': 'n2',
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': 1,
            'p1_score': 0.0,
            'split': 'eval',
        },
    ]
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        dense_miss_recovery_weight=4.0,
        hard_negatives=4,
        input_jsonl=input_path,
        max_iter=100,
        max_pairs_per_query=8,
        model_blend_alpha=1.0,
        model_json=tmp_path / 'model.json',
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        output_root=tmp_path,
        preserve_top_k=0,
        rerank_max_rank=0,
        recovery_weight=2.0,
        regularization_c=1.0,
    ))

    assert payload['m617_ranker']['macro']['mrr_at_20'] == 1.0
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.md').exists()


def test_ranked_rows_keeps_rows_outside_rerank_window_in_tail() -> None:
    class ScoreByP1:
        def decision_function(self, matrix):
            return matrix[:, FEATURES.index('p1_score')]

    rows = [
        {'doc_id': 'd1', 'fused_rank': 1, 'p1_score': 0.0},
        {'doc_id': 'd2', 'fused_rank': 50, 'p1_score': 0.0},
        {'doc_id': 'd3', 'fused_rank': 500, 'p1_score': 999.0},
    ]

    ranked = ranked_rows(
        rows,
        model=ScoreByP1(),
        model_blend_alpha=1.0,
        preserve_top_k=1,
        rerank_max_rank=100,
    )

    assert [row['doc_id'] for row in ranked] == ['d1', 'd2', 'd3']
