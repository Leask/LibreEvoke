from __future__ import annotations

import torch
import pytest

import scripts.train_m1941_asymmetric_query_residual as train


def test_query_support_loss_is_zero_for_identical_surfaces() -> None:
    values = torch.tensor([[1.0, 2.0]])
    assert train.query_support_loss(values, values).item() == pytest.approx(
        0.0,
        abs=1e-6,
    )


def test_df_weighted_query_load_penalizes_high_df_impacts() -> None:
    document_df = torch.tensor([1.0, 0.1])
    high_df = torch.tensor([[1.0, 0.0]])
    low_df = torch.tensor([[0.0, 1.0]])
    assert train.df_weighted_query_load(
        high_df,
        document_df,
    ) > train.df_weighted_query_load(low_df, document_df)


def test_checkpoint_gate_rejects_excess_query_load() -> None:
    residual = {
        'rescue_rate_given_bm25_error': 0.50,
        'harm_rate_given_bm25_correct': 0.05,
    }
    baseline = {
        'residual': residual,
        'subset_residual': {
            subset: residual.copy() for subset in ('fever', 'hotpotqa', 'nq')
        },
        'label': {
            'pairwise_accuracy': 0.80,
            'positive_top1': 0.70,
            'positive_mrr': 0.75,
        },
        'parent_positive_top1_retention': 1.0,
        'support_cosine': 1.0,
        'cost': {
            'documents': {'mean_nonzero': 100.0, 'max_df_ratio': 0.30},
            'queries': {'mean_nonzero': 40.0},
            'df_weighted_query_load': 1.0,
        },
        'finite': True,
    }
    improved = {
        **baseline,
        'residual': {
            'rescue_rate_given_bm25_error': 0.52,
            'harm_rate_given_bm25_correct': 0.05,
        },
        'subset_residual': {
            subset: {
                'rescue_rate_given_bm25_error': 0.51,
                'harm_rate_given_bm25_correct': 0.05,
            }
            for subset in ('fever', 'hotpotqa', 'nq')
        },
        'cost': {
            'documents': {'mean_nonzero': 100.0, 'max_df_ratio': 0.30},
            'queries': {'mean_nonzero': 40.0},
            'df_weighted_query_load': 1.2,
        },
    }
    gate = train.checkpoint_gate(improved, baseline, step=32)
    assert gate['query_cost_pass'] is False
    assert gate['pass'] is False
