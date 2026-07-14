import pytest
import torch

from scripts import train_m1942_monotonic_query_expansion as train


def make_head(dimensions: int = 2) -> train.MonotonicResidualHead:
    return train.MonotonicResidualHead(
        3,
        6,
        rank=2,
        dimensions=dimensions,
        offset=-6.0,
        vocabulary_mask=torch.ones(6),
    )


def test_residual_head_only_adds_new_fixed_budget_dimensions() -> None:
    head = make_head()
    head.eval()
    hidden = torch.ones(1, 2, 3)
    mask = torch.ones(1, 2)
    parent = torch.tensor([[1.0, 0.0, 2.0, 0.0, 0.0, 0.0]])
    residual = head(hidden, mask, parent)
    assert int((residual > 0.0).sum()) == 2
    assert residual[0, 0].item() == 0.0
    assert residual[0, 2].item() == 0.0
    assert torch.all(parent + residual >= parent)


def test_straight_through_residual_propagates_gradient() -> None:
    head = make_head()
    head.train()
    hidden = torch.randn(1, 2, 3)
    mask = torch.ones(1, 2)
    parent = torch.zeros(1, 6)
    residual = head(hidden, mask, parent)
    residual.sum().backward()
    assert head.up.weight.grad is not None
    assert torch.isfinite(head.up.weight.grad).all()
    assert float(head.up.weight.grad.abs().sum()) > 0.0


def test_checkpoint_gate_rejects_unchanged_rescue() -> None:
    baseline = {
        'residual': {
            'rescue_rate_given_bm25_error': 0.50,
            'harm_rate_given_bm25_correct': 0.05,
        },
        'subset_residual': {
            'a': {
                'rescue_rate_given_bm25_error': 0.50,
                'harm_rate_given_bm25_correct': 0.05,
            },
        },
        'label': {
            'pairwise_accuracy': 0.80,
            'positive_top1': 0.70,
            'positive_mrr': 0.75,
        },
        'parent_positive_top1_retention': 1.0,
        'support_cosine': 1.0,
        'finite': True,
        'cost': {
            'queries': {'mean_nonzero': 50.0},
            'documents': {
                'mean_nonzero': 100.0,
                'max_df_ratio': 0.2,
                'flops': 1.0,
            },
            'df_weighted_query_load': 1.0,
        },
    }
    gate = train.checkpoint_gate(baseline, baseline, step=10)
    assert not gate['pass']
    assert not gate['global_rescue_pass']
    assert gate['document_exact_pass']


def test_checkpoint_gate_accepts_safe_rescue_gain() -> None:
    baseline = {
        'residual': {
            'rescue_rate_given_bm25_error': 0.50,
            'harm_rate_given_bm25_correct': 0.05,
        },
        'subset_residual': {
            'a': {
                'rescue_rate_given_bm25_error': 0.50,
                'harm_rate_given_bm25_correct': 0.05,
            },
        },
        'label': {
            'pairwise_accuracy': 0.80,
            'positive_top1': 0.70,
            'positive_mrr': 0.75,
        },
        'parent_positive_top1_retention': 1.0,
        'support_cosine': 1.0,
        'finite': True,
        'cost': {
            'queries': {'mean_nonzero': 50.0},
            'documents': {
                'mean_nonzero': 100.0,
                'max_df_ratio': 0.2,
                'flops': 1.0,
            },
            'df_weighted_query_load': 1.0,
        },
    }
    candidate = {
        **baseline,
        'residual': {
            'rescue_rate_given_bm25_error': 0.52,
            'harm_rate_given_bm25_correct': 0.05,
        },
        'subset_residual': {
            'a': {
                'rescue_rate_given_bm25_error': 0.52,
                'harm_rate_given_bm25_correct': 0.05,
            },
        },
        'cost': {
            **baseline['cost'],
            'queries': {'mean_nonzero': 58.0},
            'df_weighted_query_load': 1.05,
        },
    }
    gate = train.checkpoint_gate(candidate, baseline, step=10)
    assert gate['pass']
    assert gate['query_support_ratio'] == pytest.approx(1.16)
