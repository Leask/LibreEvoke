import argparse
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.research_sae_m549u_official_root_compiler import build_compiler
from scripts.research_sae_m549u_official_root_compiler import compiler_losses


def compiler_args() -> argparse.Namespace:
    return argparse.Namespace(
        active_bucket_count=4,
        active_dims=4,
        active_lock_margin=1.0e-8,
        bucket_scale_limit=0.2,
        compiler_mode='active_locked_bucket_scale',
        delta_hidden_dims=0,
        delta_scale=0.1,
        dropout=0.0,
        init_gamma=1.0,
        learn_gamma=True,
        tail_identity_dims=4,
    )


def loss_args() -> argparse.Namespace:
    args = compiler_args()
    args.active_margin = 0.0
    args.active_margin_weight = 0.0
    args.active_magnitude_weight = 1.0
    args.dense_tail_false_head_margin = 0.0
    args.dense_tail_false_head_weight = 0.1
    args.inactive_weight = 0.01
    args.root_head_preservation_top_k_values = '2,4'
    args.root_head_preservation_weight = 0.1
    args.soft_support_kl_weight = 0.5
    args.support_cosine_weight = 2.0
    args.support_mse_weight = 0.5
    args.support_prefix = 8
    args.support_temperature = 0.01
    return args


def test_structured_compiler_forward_and_losses() -> None:
    torch.manual_seed(635)
    root = torch.randn(3, 16)
    target = torch.nn.functional.normalize(root.clone(), dim=1)
    compiler = build_compiler(compiler_args(), dense_dims=16)

    predicted = compiler(root)
    losses = compiler_losses(
        args=loss_args(),
        predicted=predicted,
        root=root,
        target=target,
    )

    trainable = sum(
        parameter.numel()
        for parameter in compiler.parameters()
        if parameter.requires_grad
    )
    assert predicted.shape == root.shape
    assert trainable == 5
    assert torch.allclose(
        torch.linalg.norm(predicted, dim=1),
        torch.ones(3),
        atol=1.0e-5,
    )
    assert losses['loss'].item() >= 0.0
    assert 'root_head_preservation' in losses
    assert 'dense_tail_false_head' in losses
