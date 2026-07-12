from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'compare_m1690_paired_sparse_kd.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_compare', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def payload(
    branch: str,
    *,
    kl: float,
    pair: float,
    top1: float,
    digest: str = 'same',
) -> dict:
    return {
        'branch': branch,
        'decision': 'candidate_branch_pass',
        'step_zero_scores': {'array_sha256': digest},
        'selection': {'selected_step': 500},
        'evaluations': [
            {
                'step': 500,
                'metrics': {
                    'normalized_kl': kl,
                    'pairwise_agreement': pair,
                    'top1_agreement': top1,
                },
            },
            {
                'step': 2000,
                'metrics': {
                    'normalized_kl': kl + 0.1,
                    'pairwise_agreement': pair - 0.01,
                    'top1_agreement': top1 - 0.01,
                },
            },
        ],
    }


def test_comparison_requires_two_wins_and_no_loss() -> None:
    stored = payload(
        'stored_cross_kd',
        kl=1.0,
        pair=0.7,
        top1=0.5,
    )
    ensemble = payload(
        'ensemble_kd',
        kl=0.9,
        pair=0.71,
        top1=0.5,
    )
    gate = MODULE.branch_comparison(stored, ensemble)
    assert gate['ensemble_better_count'] == 2
    assert gate['ensemble_no_loss'] is True
    assert gate['authorize_s2'] is True

    ensemble['evaluations'][0]['metrics']['top1_agreement'] = 0.49
    gate = MODULE.branch_comparison(stored, ensemble)
    assert gate['ensemble_better_count'] == 2
    assert gate['ensemble_no_loss'] is False
    assert gate['authorize_s2'] is False


def test_comparison_requires_identical_step_zero() -> None:
    stored = payload(
        'stored_cross_kd',
        kl=1.0,
        pair=0.7,
        top1=0.5,
    )
    ensemble = payload(
        'ensemble_kd',
        kl=0.9,
        pair=0.71,
        top1=0.51,
        digest='different',
    )
    gate = MODULE.branch_comparison(stored, ensemble)
    assert gate['step_zero_identity'] is False
    assert gate['authorize_s2'] is False


def test_failed_stored_control_can_remain_a_valid_comparator() -> None:
    stored = payload(
        'stored_cross_kd',
        kl=1.0,
        pair=0.7,
        top1=0.5,
    )
    stored['decision'] = 'branch_stop'
    stored['selection'] = {'selected_step': None}
    ensemble = payload(
        'ensemble_kd',
        kl=0.9,
        pair=0.71,
        top1=0.51,
    )
    gate = MODULE.branch_comparison(stored, ensemble)
    assert gate['stored_control_complete'] is True
    assert gate['ensemble_pass'] is True
    assert gate['authorize_s2'] is True
