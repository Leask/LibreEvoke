import argparse
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.audit_m654_coordinate_feasibility import (  # noqa: E402
    coordinate_stats,
    replaceable_indices,
    simulate_coordinate_updates,
)


def test_replaceable_indices_uses_nonpositive_tail() -> None:
    order = np.asarray([0, 1, 2, 3, 4])
    positives = {3}

    rows = replaceable_indices(
        baseline_order=order,
        positive_set=positives,
        tail_width=3,
        top_k=5,
    )

    assert rows == [2, 4]


def test_coordinate_stats_marks_safe_positive_coordinate() -> None:
    args = argparse.Namespace(
        intruder_risk_weight=1.0,
        max_intruder_risk=1.0e-4,
        max_probe_dims=4,
        max_protected_drop=1.0e-8,
        min_unit_gain=1.0e-5,
        protected_drop_weight=2.0,
    )
    docs = np.asarray([
        [1.0, 0.0],
        [0.5, 0.0],
        [0.0, 1.0],
        [0.0, 0.1],
    ], dtype=np.float32)

    rows = coordinate_stats(
        args=args,
        boundary_positives=[2],
        doc_matrix=docs,
        outside_indices=[3],
        protected_indices=[0],
        replaceable=[1],
    )

    assert rows[0]['dim'] == 1
    assert rows[0]['safe_coord'] is True
    assert rows[0]['unit_gain'] > 0.0


def test_simulate_coordinate_updates_accepts_safe_recall_gain() -> None:
    args = argparse.Namespace(
        accept_map_drop=0.0,
        accept_mrr_drop=0.0,
        accept_ndcg_drop=0.0,
        accept_overlap_drop=0.02,
        max_probe_dims=1,
    )
    baseline_metrics = {
        'dense_overlap_at_100': 1.0,
        'map_at_100': 0.0,
        'mrr_at_20': 0.0,
        'ndcg_at_10': 0.0,
        'recall_at_100': 0.0,
    }
    # Use 101 docs so d100 starts just outside top100, then crosses in.
    docs = np.zeros((101, 2), dtype=np.float32)
    docs[:, 0] = np.linspace(101.0, 1.0, 101, dtype=np.float32)
    docs[100, 1] = 1.0
    baseline_scores = docs[:, 0].copy()
    coord_rows = [{
        'dim': 1,
        'direction': 1.0,
        'feasibility_score': 1.0,
        'intruder_risk': 0.0,
        'protected_drop': 0.0,
        'safe_coord': True,
        'unit_gain': 1.0,
    }]

    _, best, attempts = simulate_coordinate_updates(
        args=args,
        baseline_metrics=baseline_metrics,
        baseline_scores=baseline_scores,
        coord_rows=coord_rows,
        dense_order=np.arange(101),
        doc_ids=[f'd{i}' for i in range(101)],
        doc_matrix=docs,
        qrels={'d100': 1.0},
        scales=[200.0],
    )

    assert best['accepted'] is True
    assert best['dim'] == 1
    assert attempts[0]['accepted'] is True
