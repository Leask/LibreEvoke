from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from m1518_df_flops import (  # noqa: E402
    DocumentFrequencyEstimator,
    df_flops_loss,
    estimate_df_ratio,
    flops_loss,
    generalized_logistic_df_weight,
)


def test_df_weights_are_monotonic_and_half_at_alpha() -> None:
    ratios = torch.tensor([0.0, 0.01, 0.10, 0.20, 1.0], dtype=torch.float64)
    weights = generalized_logistic_df_weight(ratios, alpha=0.10, beta=10.0)

    assert torch.all(weights[1:] >= weights[:-1])
    assert weights[0].item() == pytest.approx(0.0)
    assert weights[2].item() == pytest.approx(0.5)
    assert weights[-1].item() == pytest.approx(1.0)


def test_unit_weights_reproduce_ordinary_flops() -> None:
    representations = torch.tensor(
        [[1.0, 2.0, 0.0], [3.0, 0.0, 4.0]],
        requires_grad=True,
    )
    unit_df = torch.ones(3)

    ordinary = flops_loss(representations)
    conditioned = df_flops_loss(representations, unit_df)

    assert conditioned.item() == pytest.approx(ordinary.item())


def test_df_flops_penalizes_high_df_dimensions_more() -> None:
    representations = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    low_high = torch.tensor([0.01, 0.80])
    high_low = torch.tensor([0.80, 0.01])

    low_high_weights = generalized_logistic_df_weight(low_high)
    high_low_weights = generalized_logistic_df_weight(high_low)

    assert low_high_weights[1] > low_high_weights[0]
    assert high_low_weights[0] > high_low_weights[1]
    assert df_flops_loss(representations, low_high).isfinite()


def test_df_estimate_and_checkpoint_round_trip() -> None:
    estimator = DocumentFrequencyEstimator(width=3)
    estimator.update(torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]]))
    estimator.update(torch.tensor([[4.0, 5.0, 0.0]]))

    assert estimator.df_ratio().tolist() == pytest.approx(
        [2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0]
    )
    restored = DocumentFrequencyEstimator.from_state_dict(
        estimator.state_dict()
    )
    assert restored.document_count == 3
    assert torch.equal(restored.active_counts, estimator.active_counts)
    assert torch.equal(restored.weights(), estimator.weights())


def test_zero_rows_have_finite_zero_loss_and_gradients() -> None:
    representations = torch.zeros((4, 3), requires_grad=True)
    ratios = estimate_df_ratio(representations)
    loss = df_flops_loss(representations, ratios)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.all(torch.isfinite(representations.grad))
    assert torch.all(representations.grad == 0.0)
