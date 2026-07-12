from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1700_gradcache_broad.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_broad', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_flops_loss_penalizes_shared_activation() -> None:
    disjoint = torch.eye(2)
    shared = torch.ones(2, 2)
    assert MODULE.flops_loss(shared) > MODULE.flops_loss(disjoint)


def test_author_flops_weight_uses_quadratic_ramp() -> None:
    assert MODULE.flops_weight(step=100, target=0.05, ramp_steps=200) == (
        0.0125
    )
    assert MODULE.flops_weight(step=300, target=0.05, ramp_steps=200) == 0.05


def test_learning_rate_schedule_warms_then_decays() -> None:
    scales = [
        MODULE.learning_rate_scale(step, steps=50, warmup_steps=3)
        for step in (1, 2, 3, 4, 50)
    ]
    assert scales[:3] == [1 / 3, 2 / 3, 1.0]
    assert scales[3] < scales[2]
    assert scales[-1] > 0.0
