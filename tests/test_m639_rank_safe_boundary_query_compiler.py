import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m639_rank_safe_boundary_query_compiler import (
    edge_boundary_loss,
    positive_anchor_loss,
    top_anchor_loss,
)


def test_edge_boundary_loss_uses_edge_band_not_full_head() -> None:
    baseline = torch.tensor([10.0, 9.0, 8.0, 7.0, 1.0])
    labels = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    below_edge = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0])
    above_edge = torch.tensor([10.0, 9.0, 8.0, 7.0, 8.0])

    loss_low = edge_boundary_loss(
        baseline_scores=baseline,
        boundary_top_k=4,
        edge_width=1,
        generated_scores=below_edge,
        hard_negatives=8,
        labels=labels,
        margin=0.02,
    )
    loss_high = edge_boundary_loss(
        baseline_scores=baseline,
        boundary_top_k=4,
        edge_width=1,
        generated_scores=above_edge,
        hard_negatives=8,
        labels=labels,
        margin=0.02,
    )

    assert loss_high < loss_low


def test_top_anchor_loss_penalizes_reordered_head() -> None:
    baseline = torch.tensor([5.0, 4.0, 3.0, 2.0])
    preserved = torch.tensor([5.0, 4.0, 3.0, 2.0])
    reversed_head = torch.tensor([2.0, 3.0, 4.0, 5.0])

    preserved_loss = top_anchor_loss(
        anchor_top_k=4,
        baseline_scores=baseline,
        generated_scores=preserved,
        margin=0.02,
        temperature=1.0,
    )
    reversed_loss = top_anchor_loss(
        anchor_top_k=4,
        baseline_scores=baseline,
        generated_scores=reversed_head,
        margin=0.02,
        temperature=1.0,
    )

    assert reversed_loss > preserved_loss


def test_positive_anchor_keeps_existing_positive_above_boundary_positive() -> None:
    baseline = torch.tensor([5.0, 4.0, 1.0])
    labels = torch.tensor([1.0, 0.0, 1.0])
    safe = torch.tensor([5.0, 4.0, 3.0])
    unsafe = torch.tensor([3.0, 4.0, 5.0])

    safe_loss = positive_anchor_loss(
        baseline_scores=baseline,
        boundary_top_k=2,
        generated_scores=safe,
        labels=labels,
        margin=0.02,
    )
    unsafe_loss = positive_anchor_loss(
        baseline_scores=baseline,
        boundary_top_k=2,
        generated_scores=unsafe,
        labels=labels,
        margin=0.02,
    )

    assert unsafe_loss > safe_loss
