from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'train_m1681_paired_standard_splade',
    SCRIPTS / 'train_m1681_paired_standard_splade.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_paired_schedule_is_deterministic_and_complete() -> None:
    left = MODULE.paired_schedule(
        rows=100,
        steps=5,
        batch_size=4,
        accumulation=2,
        seed=3,
    )
    right = MODULE.paired_schedule(
        rows=100,
        steps=5,
        batch_size=4,
        accumulation=2,
        seed=3,
    )
    assert np.array_equal(left[0], right[0])
    assert np.array_equal(left[1], right[1])
    assert left[0].shape == (5, 2, 4)
    assert int(left[1].min()) >= 0
    assert int(left[1].max()) < 8


def metric(mse: float) -> dict[str, object]:
    cost = {'mean_nonzero': 100.0, 'flops': 10.0, 'max_df': 0.5}
    return {
        'margin_mse': mse,
        'margin_sign_accuracy': 0.8,
        'teacher_top1_agreement': 0.7,
        'query_cost': cost,
        'document_cost': cost,
        'finite': True,
    }


def test_branch_gate_requires_quality_and_cost() -> None:
    assert MODULE.branch_gate(metric(10.0), metric(9.0))['pass'] is True
    bad = metric(9.0)
    bad['document_cost'] = {
        'mean_nonzero': 120.0,
        'flops': 10.0,
        'max_df': 0.5,
    }
    assert MODULE.branch_gate(metric(10.0), bad)['pass'] is False


def test_absolute_gate_rejects_zero_collapse() -> None:
    final = metric(9.0)
    final['query_cost'] = {
        'mean_nonzero': 1.0,
        'flops': 1.0,
        'max_df': 0.01,
    }
    assert MODULE.branch_gate(
        metric(10.0),
        final,
        schedule_mode='official_absolute',
    )['pass'] is False


def test_paired_gate_requires_vt_advantage() -> None:
    branches = {
        'rescaled_k8': {
            'evaluations': [{'metrics': metric(10.0)}],
            'gate': {'pass': True},
        },
        'vt_quantile_apc': {
            'evaluations': [{'metrics': metric(9.0)}],
            'gate': {'pass': True},
        },
    }
    assert MODULE.paired_gate(branches)['authorize_fiqa_retrieval'] is True
    branches['vt_quantile_apc']['evaluations'][0]['metrics'] = metric(9.8)
    assert MODULE.paired_gate(branches)['authorize_fiqa_retrieval'] is False


def test_absolute_paired_gate_only_authorizes_long_training() -> None:
    branches = {
        'rescaled_k8': {
            'evaluations': [{'metrics': metric(10.0)}],
            'gate': {'pass': True},
        },
        'vt_quantile_apc': {
            'evaluations': [{'metrics': metric(9.0)}],
            'gate': {'pass': True},
        },
    }
    gate = MODULE.paired_gate(branches, 'official_absolute')
    assert gate['authorize_long_training'] is True
    assert gate['authorize_fiqa_retrieval'] is False
