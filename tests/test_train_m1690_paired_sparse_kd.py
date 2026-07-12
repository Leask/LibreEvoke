from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1690_paired_sparse_kd.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_train', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_candidate_kl_is_zero_for_identical_scores() -> None:
    scores = torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.isclose(
        MODULE.candidate_kl(scores, scores),
        torch.tensor(0.0),
        atol=1.0e-7,
    )


def test_absolute_flops_schedule_is_not_compressed() -> None:
    assert MODULE.flops_weight(0, target=0.08, ramp_steps=40000) == 0.0
    assert abs(
        MODULE.flops_weight(2000, target=0.08, ramp_steps=40000) - 0.0002
    ) < 1.0e-12
    assert MODULE.flops_weight(40000, target=0.08, ramp_steps=40000) == 0.08


def test_checkpoint_gate_requires_joint_pass() -> None:
    baseline = {
        'normalized_kl': 1.0,
        'top1_agreement': 0.5,
        'pairwise_agreement': 0.7,
        'row_spearman': 0.6,
        'finite': True,
        'cost': {
            surface: {
                'mean_nonzero': 100.0,
                'flops': 1.0,
                'max_df_ratio': 0.5,
            }
            for surface in ('queries', 'documents')
        },
    }
    metrics = {
        **baseline,
        'normalized_kl': 0.95,
        'top1_agreement': 0.51,
        'pairwise_agreement': 0.71,
        'row_spearman': 0.61,
    }
    gate = MODULE.checkpoint_gate(metrics, baseline, step=500)
    assert MODULE.gate_passes(gate) is True
