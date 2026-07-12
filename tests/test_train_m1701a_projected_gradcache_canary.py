from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1701a_projected_gradcache_canary.py'
)
SPEC = importlib.util.spec_from_file_location('m1701a_train', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_parameter_projection_removes_negative_component() -> None:
    candidate = {
        'first': torch.tensor([1.0]),
        'second': torch.tensor([-2.0]),
    }
    reference = {
        'first': torch.tensor([0.0]),
        'second': torch.tensor([1.0]),
    }
    projected, applied = MODULE.project_parameter_gradient(
        candidate,
        reference,
    )
    assert applied
    assert abs(MODULE.parameter_dot(projected, reference)) < 1.0e-6
    assert projected['first'].item() == 1.0


def test_positive_metrics_use_candidate_zero_as_positive() -> None:
    scores = torch.tensor([[3.0, 2.0], [1.0, 2.0]])
    metrics = MODULE.positive_metrics(scores)
    assert metrics['positive_top1'] == 0.5
    assert metrics['positive_mrr'] == 0.75


def test_add_parameter_gradients_uses_union_of_parameters() -> None:
    result = MODULE.add_parameter_gradients(
        {'shared': torch.tensor([1.0]), 'left': torch.tensor([2.0])},
        {'shared': torch.tensor([3.0]), 'right': torch.tensor([4.0])},
    )
    assert result['shared'].item() == 4.0
    assert result['left'].item() == 2.0
    assert result['right'].item() == 4.0
