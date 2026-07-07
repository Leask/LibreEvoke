import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m640_top100_replacement_query_compiler import (
    replacement_threshold_loss,
)


def test_replacement_threshold_rewards_crossing_tail_threshold() -> None:
    baseline = torch.tensor([10.0, 9.0, 8.0, 1.0])
    labels = torch.tensor([0.0, 0.0, 0.0, 1.0])
    below = torch.tensor([10.0, 9.0, 8.0, 7.0])
    above = torch.tensor([10.0, 9.0, 8.0, 9.0])

    below_loss = replacement_threshold_loss(
        baseline_scores=baseline,
        boundary_top_k=3,
        generated_scores=below,
        labels=labels,
        margin=0.005,
        tail_width=1,
    )
    above_loss = replacement_threshold_loss(
        baseline_scores=baseline,
        boundary_top_k=3,
        generated_scores=above,
        labels=labels,
        margin=0.005,
        tail_width=1,
    )

    assert above_loss < below_loss


def test_replacement_threshold_ignores_head_negatives_outside_tail() -> None:
    baseline = torch.tensor([10.0, 9.0, 8.0, 1.0])
    labels = torch.tensor([0.0, 0.0, 0.0, 1.0])
    generated = torch.tensor([100.0, 90.0, 8.0, 9.0])

    loss = replacement_threshold_loss(
        baseline_scores=baseline,
        boundary_top_k=3,
        generated_scores=generated,
        labels=labels,
        margin=0.005,
        tail_width=1,
    )

    assert float(loss) < 0.7
