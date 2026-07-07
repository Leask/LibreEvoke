import argparse

import numpy as np
import pytest

from scripts.train_m667_m661_boundary_linear_reranker import blended_order
from scripts.train_m667_m661_boundary_linear_reranker import gate_result
from scripts.train_m667_m661_boundary_linear_reranker import metric_deltas


def args() -> argparse.Namespace:
    return argparse.Namespace(
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        top100_overlap_floor=0.8,
    )


def test_metric_deltas_include_core_metrics() -> None:
    baseline = {
        'candidate_upper_bound': 1.0,
        'dense_overlap_at_100': 1.0,
        'map_at_100': 0.3,
        'mrr_at_20': 0.4,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.6,
    }
    candidate = dict(baseline)
    candidate['recall_at_100'] = 0.7

    output = metric_deltas(baseline, candidate)

    assert output['candidate_upper_bound'] == 0.0
    assert output['recall_at_100'] == pytest.approx(0.1)


def test_gate_accepts_recall_gain_without_cub_change() -> None:
    baseline = {
        'candidate_upper_bound': 1.0,
        'dense_overlap_at_100': 1.0,
        'map_at_100': 0.3,
        'mrr_at_20': 0.4,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.6,
    }
    candidate = dict(baseline)
    candidate['recall_at_100'] = 0.61

    output = gate_result(
        args=args(),
        baseline=baseline,
        candidate=candidate,
    )

    assert output['status'] == 'accepted'
    assert not output['failed_checks']


def test_gate_rejects_map_regression() -> None:
    baseline = {
        'candidate_upper_bound': 1.0,
        'dense_overlap_at_100': 1.0,
        'map_at_100': 0.3,
        'mrr_at_20': 0.4,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.6,
    }
    candidate = dict(baseline)
    candidate['recall_at_100'] = 0.61
    candidate['map_at_100'] = 0.29

    output = gate_result(
        args=args(),
        baseline=baseline,
        candidate=candidate,
    )

    assert output['status'] == 'rejected'
    assert 'map_non_negative' in output['failed_checks']


def test_blended_order_preserves_top_k() -> None:
    pack = {
        'm658_scores': np.asarray([5.0, 4.0, 3.0, 2.0], dtype=np.float32),
    }
    model_score = np.asarray([0.0, 0.0, 10.0, 9.0], dtype=np.float32)

    output = blended_order(
        alpha=1.0,
        model_score=model_score,
        pack=pack,
        preserve_top_k=2,
        rerank_max_rank=4,
    )

    assert output.tolist()[:2] == [0, 1]
    assert output.tolist()[2:] == [2, 3]
