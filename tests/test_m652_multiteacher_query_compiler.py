import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m652_multiteacher_query_compiler import (  # noqa: E402
    combined_gate,
    pairwise_replacement_loss,
    tail_anchor_loss,
)


def test_pairwise_replacement_rewards_beating_each_tail_negative() -> None:
    baseline = torch.tensor([10.0, 9.0, 8.0, 1.0])
    labels = torch.tensor([0.0, 0.0, 0.0, 1.0])
    below = torch.tensor([10.0, 9.0, 8.0, 7.0])
    above = torch.tensor([10.0, 9.0, 8.0, 9.5])

    below_loss = pairwise_replacement_loss(
        baseline_scores=baseline,
        boundary_top_k=3,
        generated_scores=below,
        hard_negatives=0,
        labels=labels,
        margin=0.02,
        tail_width=2,
    )
    above_loss = pairwise_replacement_loss(
        baseline_scores=baseline,
        boundary_top_k=3,
        generated_scores=above,
        hard_negatives=0,
        labels=labels,
        margin=0.02,
        tail_width=2,
    )

    assert above_loss < below_loss


def test_pairwise_replacement_falls_back_when_tail_has_no_negative() -> None:
    baseline = torch.tensor([10.0, 9.0, 8.0, 1.0])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    generated = torch.tensor([10.0, 9.0, 8.0, 9.5])

    loss = pairwise_replacement_loss(
        baseline_scores=baseline,
        boundary_top_k=3,
        generated_scores=generated,
        hard_negatives=0,
        labels=labels,
        margin=0.02,
        tail_width=1,
    )

    assert torch.isfinite(loss)
    assert float(loss) > 0.0


def test_tail_anchor_prefers_baseline_tail_order() -> None:
    baseline = torch.tensor([10.0, 9.0, 8.0, 7.0])
    preserved = torch.tensor([1.0, 0.9, 0.8, 0.7])
    reversed_scores = torch.tensor([1.0, 0.7, 0.8, 0.9])

    preserved_loss = tail_anchor_loss(
        baseline_scores=baseline,
        boundary_top_k=4,
        generated_scores=preserved,
        margin=0.02,
        tail_width=3,
        temperature=0.5,
    )
    reversed_loss = tail_anchor_loss(
        baseline_scores=baseline,
        boundary_top_k=4,
        generated_scores=reversed_scores,
        margin=0.02,
        tail_width=3,
        temperature=0.5,
    )

    assert preserved_loss < reversed_loss


def test_combined_gate_reports_strict_boundary_ndcg_failure() -> None:
    all_gate = {
        'checks': {
            'dense_overlap_guard': True,
            'map_non_negative': True,
            'mrr_guard': True,
            'ndcg_guard': True,
            'recall_positive': True,
        },
    }
    boundary_gate = {
        'checks': {
            'map_non_negative': True,
            'mrr_guard': True,
            'ndcg_guard': False,
            'recall_positive': True,
            'trained_checkpoint_selected': True,
        },
    }

    gate = combined_gate(all_gate=all_gate, boundary_gate=boundary_gate)

    assert gate['status'] == 'smoke_gate_passed'
    assert gate['strict_promotion_status'] == 'strict_gate_failed'
    assert gate['strict_failed_checks'] == ['boundary_ndcg_guard']
