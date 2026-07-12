from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1804_geometry_token_router.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1804_train', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_hidden_adapter_is_identity_initialized() -> None:
    codebook = torch.eye(4)
    model = MODULE.HiddenQueryAdapter(
        codebook,
        torch.zeros(4),
        logit_scale=2.0,
        rank=2,
    )
    states = torch.asarray([[1.0, 0.0, 0.0, 0.0]])
    base, logits, delta = model.components(states)
    assert torch.equal(delta, torch.zeros_like(delta))
    assert torch.allclose(logits, base)


def test_local_geometry_loss_prefers_target_above_hard_negative() -> None:
    base = torch.asarray([[0.0, 0.2, 0.1, 1.0]])
    targets = torch.asarray([[1, 2]])
    delta = torch.zeros((1, 4))
    weak_loss, _ = MODULE.local_geometry_loss(
        base,
        base,
        targets,
        delta,
        margin=0.1,
        lambda_kl=0.1,
        lambda_delta=1.0,
        hard_keys=3,
        anchor_keys=4,
    )
    strong = torch.asarray([[0.0, 2.0, 0.1, 1.0]])
    strong_loss, _ = MODULE.local_geometry_loss(
        base,
        strong,
        targets,
        delta,
        margin=0.1,
        lambda_kl=0.1,
        lambda_delta=1.0,
        hard_keys=3,
        anchor_keys=4,
    )
    assert strong_loss < weak_loss


def test_parse_milestones_adds_final_step() -> None:
    assert MODULE.parse_milestones('1,2,4', 8) == (1, 2, 4, 8)
