import argparse
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m637_rank_preserving_query_compiler import dense_rank_losses
from scripts.train_m637_rank_preserving_query_compiler import gate_decision
from scripts.train_m637_rank_preserving_query_compiler import recall_boundary_loss


def test_dense_rank_losses_prefer_dense_order() -> None:
    dense_scores = torch.tensor([3.0, 2.0, 0.0, -1.0])
    good_scores = torch.tensor([2.5, 1.5, 0.0, -0.5])
    bad_scores = torch.tensor([0.0, -0.5, 2.5, 1.5])

    good_listwise, good_margin = dense_rank_losses(
        dense_margin=0.1,
        dense_scores=dense_scores,
        dense_temperature=0.2,
        dense_top_k=2,
        generated_scores=good_scores,
        hard_negatives=2,
    )
    bad_listwise, bad_margin = dense_rank_losses(
        dense_margin=0.1,
        dense_scores=dense_scores,
        dense_temperature=0.2,
        dense_top_k=2,
        generated_scores=bad_scores,
        hard_negatives=2,
    )

    assert good_listwise < bad_listwise
    assert good_margin < bad_margin


def test_gate_decision_requires_trained_checkpoint() -> None:
    args = argparse.Namespace(
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        overlap_regression_tolerance=0.001,
    )
    baseline = {
        'dense_overlap_at_100': 0.9,
        'map_at_100': 0.5,
        'mrr_at_20': 0.5,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.5,
    }
    candidate = dict(baseline)
    candidate['recall_at_100'] = 0.51

    failed = gate_decision(
        args=args,
        baseline=baseline,
        candidate=candidate,
        selected_epoch=0,
        selected_step=0,
    )
    passed = gate_decision(
        args=args,
        baseline=baseline,
        candidate=candidate,
        selected_epoch=1,
        selected_step=10,
    )

    assert failed['status'] == 'smoke_gate_failed'
    assert failed['checks']['trained_checkpoint_selected'] is False
    assert passed['status'] == 'smoke_gate_passed'


def test_recall_boundary_loss_targets_missed_positive() -> None:
    labels = torch.tensor([0.0, 0.0, 1.0, 0.0])
    baseline_scores = torch.tensor([3.0, 2.0, 0.0, -1.0])
    good_scores = torch.tensor([1.0, 0.5, 2.0, -1.0])
    bad_scores = torch.tensor([2.0, 1.5, 0.0, -1.0])

    good = recall_boundary_loss(
        baseline_scores=baseline_scores,
        boundary_top_k=2,
        generated_scores=good_scores,
        hard_negatives=2,
        labels=labels,
        margin=0.1,
    )
    bad = recall_boundary_loss(
        baseline_scores=baseline_scores,
        boundary_top_k=2,
        generated_scores=bad_scores,
        hard_negatives=2,
        labels=labels,
        margin=0.1,
    )

    assert good < bad
