import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.probe_m653_support_safe_query_update import (  # noqa: E402
    _accept_update,
    _boundary_and_protected,
    solve_support_safe_delta,
)


def test_accept_update_rejects_dense_overlap_drop() -> None:
    args = argparse.Namespace(
        accept_map_drop=0.0,
        accept_mrr_drop=0.0,
        accept_ndcg_drop=0.0,
        accept_overlap_drop=0.0,
    )
    baseline = {
        'dense_overlap_at_100': 0.99,
        'map_at_100': 0.5,
        'mrr_at_20': 0.5,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.5,
    }
    candidate = dict(baseline)
    candidate['dense_overlap_at_100'] = 0.98
    candidate['recall_at_100'] = 0.51

    accepted, failed = _accept_update(
        args=args,
        baseline_metrics=baseline,
        candidate_metrics=candidate,
    )

    assert accepted is False
    assert failed == ['dense_overlap_safe']


def test_boundary_and_protected_sets_use_dense_and_baseline_top() -> None:
    qrels = {'d3': 1.0}
    doc_index = {'d0': 0, 'd1': 1, 'd2': 2, 'd3': 3}
    baseline_order = np.asarray([0, 1, 2, 3])
    dense_order = np.asarray([1, 0, 2, 3])

    boundary, protected = _boundary_and_protected(
        baseline_order=baseline_order,
        dense_order=dense_order,
        doc_index=doc_index,
        eval_top_k=4,
        qrels=qrels,
        top_k=2,
    )

    assert boundary == [3]
    assert protected == [0, 1]


def test_solve_support_safe_delta_promotes_boundary_direction() -> None:
    args = argparse.Namespace(
        boundary_margin=0.01,
        cross_weight=1.0,
        delta_l2_weight=0.01,
        device='cpu',
        hard_negatives=0,
        max_delta_norm=1.0,
        protected_drop_weight=0.1,
        protected_margin=0.0,
        solve_lr=0.05,
        solve_steps=80,
    )
    docs = np.asarray([
        [1.0, 0.0],
        [0.8, 0.0],
        [0.0, 1.0],
    ], dtype=np.float32)
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    before = docs @ query

    delta = solve_support_safe_delta(
        args=args,
        baseline_query=query,
        boundary_positives=[2],
        doc_matrix=docs,
        protected_indices=[0, 1],
        replaceable_indices=[1],
    )
    after = docs @ (query + delta)

    assert after[2] > before[2]
    assert after[2] > after[1]
