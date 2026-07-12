from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'evaluate_m1701a_disjoint_teacher_surface.py'
)
SPEC = importlib.util.spec_from_file_location('m1701a_eval', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_cost_accumulator_matches_direct_statistics() -> None:
    accumulator = MODULE.CostAccumulator()
    accumulator.update(torch.tensor([[1.0, 0.0], [1.0, 2.0]]))
    result = accumulator.finalize()
    assert result['mean_nonzero'] == 1.5
    assert result['max_df_ratio'] == 1.0
    assert result['flops'] == 2.0


def test_compare_requires_quality_improvement_and_cost_floor() -> None:
    root = {
        'listwise_kl': 1.0,
        'positive_top1': 0.8,
        'positive_mrr': 0.85,
        'pairwise_accuracy': 0.9,
        'cost': {
            surface: {name: 1.0 for name in MODULE.COST_METRICS}
            for surface in ('queries', 'documents')
        },
    }
    candidate = {
        'listwise_kl': 0.9,
        'positive_top1': 0.8,
        'positive_mrr': 0.86,
        'pairwise_accuracy': 0.9,
        'cost': {
            surface: {name: 1.1 for name in MODULE.COST_METRICS}
            for surface in ('queries', 'documents')
        },
    }
    assert MODULE.compare(root, candidate)['pass']


def test_compare_rejects_a_listwise_only_gain() -> None:
    root = {
        'listwise_kl': 1.0,
        'positive_top1': 0.8,
        'positive_mrr': 0.85,
        'pairwise_accuracy': 0.9,
        'cost': {
            surface: {name: 1.0 for name in MODULE.COST_METRICS}
            for surface in ('queries', 'documents')
        },
    }
    candidate = {
        **root,
        'listwise_kl': 0.9,
        'positive_mrr': 0.84,
    }
    assert not MODULE.compare(root, candidate)['pass']
