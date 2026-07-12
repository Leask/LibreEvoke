from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from train_m1651_constrained_sparse_foundation import (  # noqa: E402
    activation_costs,
    constraint_penalty,
    cost_ratios,
    update_duals,
)


def test_activation_costs_are_positive() -> None:
    queries = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    documents = torch.tensor([[[1.0, 0.0]], [[0.0, 2.0]]])
    costs = activation_costs(queries, documents)
    assert all(float(value) > 0.0 for value in costs.values())


def test_cost_ratios_equal_one_for_root_identity() -> None:
    queries = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    documents = torch.tensor([[[1.0, 0.0]], [[0.0, 2.0]]])
    costs = activation_costs(queries, documents)
    ratios = cost_ratios(costs, costs)
    assert all(float(value) == 1.0 for value in ratios.values())


def test_dual_ascent_only_retains_nonnegative_multipliers() -> None:
    duals = {
        'query_mass': 0.0,
        'query_flops': 0.2,
        'document_mass': 0.0,
        'document_flops': 0.0,
    }
    ratios = {
        'query_mass': 1.2,
        'query_flops': 0.5,
        'document_mass': 1.0,
        'document_flops': 0.8,
    }
    updated = update_duals(duals, ratios, step_size=0.1)
    assert updated['query_mass'] > 0.0
    assert updated['query_flops'] >= 0.0
    assert updated['document_mass'] == 0.0


def test_constraint_penalty_targets_only_violations() -> None:
    ratios = {
        'query_mass': torch.tensor(1.2),
        'query_flops': torch.tensor(0.8),
        'document_mass': torch.tensor(1.0),
        'document_flops': torch.tensor(1.1),
    }
    duals = {key: 1.0 for key in ratios}
    penalty = constraint_penalty(ratios, duals)
    torch.testing.assert_close(penalty, torch.tensor(0.3))
