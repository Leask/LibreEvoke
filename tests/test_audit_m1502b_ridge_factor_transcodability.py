from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1502b_ridge_factor_transcodability import balanced_numpy_loss
from audit_m1502b_ridge_factor_transcodability import binary_auc
from audit_m1502b_ridge_factor_transcodability import gate_for_seeds


def test_balanced_numpy_loss() -> None:
    target = np.asarray([[1.0, 0.0]])
    assert balanced_numpy_loss(target, target) == 0.0
    assert balanced_numpy_loss(np.zeros_like(target), target) > 0.0


def test_binary_auc_detects_active_norm() -> None:
    target = np.asarray([[1.0, 0.0], [0.0, 0.0]])
    predicted = np.asarray([[2.0, 0.0], [0.1, 0.0]])
    assert binary_auc(predicted, target) == 1.0


def seed_row(recovery: float, utility: float, improved: bool) -> dict:
    return {
        'retrieval': {
            'predicted': {'utility_delta': utility},
            'recovery': recovery,
        },
        'selection': {'improved_over_zero': improved},
    }


def test_ridge_gate_is_final_stop() -> None:
    passing = [
        seed_row(0.8, 0.1, True),
        seed_row(0.7, 0.1, True),
        seed_row(0.75, -0.1, True),
    ]
    assert gate_for_seeds(passing)['passed']

    failing = [
        seed_row(0.1, 0.1, True),
        seed_row(0.1, 0.1, True),
        seed_row(0.1, 0.1, True),
    ]
    gate = gate_for_seeds(failing)
    assert not gate['passed']
    assert gate['decision'] == 'close_m1502_m1506'
