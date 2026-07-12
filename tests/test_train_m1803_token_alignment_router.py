from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1803_token_alignment_router.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1803_train', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_adapter_initialization_matches_frozen_router_logits() -> None:
    codebook = torch.eye(3, dtype=torch.float32)
    bias = torch.zeros(3)
    model = MODULE.QueryKeyAdapter(codebook, bias, logit_scale=2.0, rank=2)
    states = torch.asarray([[1.0, 0.0, 0.0]])
    base, correction = model.components(states)
    assert torch.equal(correction, torch.zeros_like(correction))
    assert torch.allclose(model.logits(states), base)


def test_multi_target_loss_rewards_either_target() -> None:
    correction = torch.zeros((1, 4))
    targets = torch.asarray([[1, 2]])
    weak = torch.asarray([[0.0, 0.2, 0.1, 1.0]])
    strong = torch.asarray([[0.0, 2.0, 0.1, 1.0]])
    weak_loss, _ = MODULE.multi_target_loss(
        weak,
        targets,
        correction,
        margin=0.25,
        lambda_margin=0.5,
        lambda_correction=0.001,
    )
    strong_loss, _ = MODULE.multi_target_loss(
        strong,
        targets,
        correction,
        margin=0.25,
        lambda_margin=0.5,
        lambda_correction=0.001,
    )
    assert strong_loss < weak_loss


def test_witness_dataset_uses_best_document_token_keys() -> None:
    query_states = np.asarray([[[1.0, 0.0]]], dtype=np.float32)
    query_mask = np.asarray([[True]])
    document_states = np.asarray(
        [[[0.0, 1.0], [1.0, 0.0]]],
        dtype=np.float32,
    )
    document_mask = np.asarray([[True, True]])
    routes = MODULE.TokenRoutes(
        keys=np.asarray([[[3, 4], [1, 2]]], dtype=np.int32),
        weights=np.ones((1, 2, 2), dtype=np.float32),
        mask=document_mask,
    )
    states, targets = MODULE.witness_dataset(
        query_states,
        query_mask,
        document_states,
        document_mask,
        routes,
        (0,),
    )
    assert states.shape == (1, 2)
    assert targets.tolist() == [[1, 2]]
