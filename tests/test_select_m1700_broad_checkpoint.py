from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'select_m1700_broad_checkpoint.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_select', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def summary(loss: float, top1: float = 0.9) -> dict:
    return {
        'broad': {
            '2048': {
                'infonce': loss,
                'positive_top1': top1,
                'positive_mrr': 0.95,
            }
        },
        'hard': {
            'positive_top1': 0.8,
            'positive_mrr': 0.85,
            'pairwise_accuracy': 0.9,
        },
    }


def test_selects_lowest_loss_passing_checkpoint() -> None:
    root = summary(1.0)
    candidates = [
        (10, summary(0.90), '10'),
        (25, summary(0.80), '25'),
        (50, summary(0.85), '50'),
    ]
    selected = MODULE.select(root, candidates, training_pass=True)
    assert selected['decision'] == 'authorize_m1691_ordering_and_cost_gate'
    assert selected['selected_step'] == 25


def test_rejects_checkpoint_that_harms_hard_surface() -> None:
    root = summary(1.0)
    harmful = summary(0.7)
    harmful['hard']['positive_top1'] = 0.6
    selected = MODULE.select(
        root,
        [(10, harmful, '10')],
        training_pass=True,
    )
    assert selected['selected_step'] is None
    assert selected['decision'] == (
        'skip_broad_and_authorize_rlhn_mechanism_canary'
    )
