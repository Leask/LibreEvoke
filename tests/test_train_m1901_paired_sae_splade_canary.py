from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'train_m1901_paired_sae_splade_canary.py'
SPEC = importlib.util.spec_from_file_location('m1901_canary', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_paired_schedule_is_deterministic() -> None:
    left = MODULE.paired_schedule(rows=20, steps=3, batch_size=4, seed=7)
    right = MODULE.paired_schedule(rows=20, steps=3, batch_size=4, seed=7)
    assert np.array_equal(left, right)
    assert left.shape == (3, 4)


def test_topk_sae_reconstructs_and_keeps_decoder_normalized() -> None:
    torch.manual_seed(2)
    sae = MODULE.TopKSAE(
        hidden_size=4,
        width=16,
        topk=2,
        aux_topk=4,
        dead_token_threshold=100,
    )
    hidden = torch.randn(5, 4)
    reconstruction, auxiliary, metrics = sae.reconstruction_losses(hidden)
    assert torch.isfinite(reconstruction)
    assert torch.isfinite(auxiliary)
    assert 0.0 <= metrics['active_per_token'] <= 2.0
    reconstruction.backward()
    sae.adjust_decoder_gradient()
    sae.normalize_decoder()
    norms = sae.decoder_weight.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1.0e-6)


def test_pool_latents_uses_document_max() -> None:
    indices = torch.tensor([[[1, 2], [1, 3]]])
    values = torch.tensor([[[1.0, 4.0], [3.0, 2.0]]])
    mask = torch.ones(1, 2)
    pooled = MODULE.pool_latents(indices, values, mask, width=5)
    assert torch.allclose(pooled[0, 1], torch.log1p(torch.tensor(3.0)))
    assert torch.allclose(pooled[0, 2], torch.log1p(torch.tensor(4.0)))
    assert pooled[0, 0] == 0.0


def test_distillation_loss_matches_positive_margin_definition() -> None:
    student = torch.tensor([[3.0, 1.0, 0.0]])
    teacher = torch.tensor([[4.0, 2.0, 0.0]])
    kl, margin = MODULE.distillation_losses(student, teacher)
    assert torch.isfinite(kl)
    assert margin == torch.tensor(0.5)


def metrics(kl: float, nnz: float = 100.0) -> dict[str, object]:
    cost = {'mean_nonzero': nnz, 'flops': 10.0, 'max_df': 0.5}
    return {
        'kl': kl,
        'margin_mse': 1.0,
        'positive_top1': 0.8,
        'pairwise_agreement': 0.9,
        'query_cost': cost,
        'document_cost': cost,
        'finite': True,
    }


def test_paired_gate_requires_quality_and_cost() -> None:
    branches = {
        'standard_splade': {
            'evaluations': [{'metrics': metrics(1.0)}],
            'gate': {'pass': True},
        },
        'sae_splade': {
            'evaluations': [{'metrics': metrics(0.9)}],
            'gate': {'pass': True},
        },
    }
    assert MODULE.paired_gate(branches)['authorize_native_fiqa'] is True
    branches['sae_splade']['evaluations'][0]['metrics'] = metrics(0.9, 120.0)
    assert MODULE.paired_gate(branches)['authorize_native_fiqa'] is False


def test_branch_gate_rejects_sparse_collapse() -> None:
    baseline = metrics(2.0)
    collapsed = metrics(1.0, 1.0)
    assert MODULE.branch_gate(baseline, collapsed)['pass'] is False
