from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'select_m1701a_depth_checkpoint.py'
)
SPEC = importlib.util.spec_from_file_location('m1701a_select', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def ordering() -> dict:
    return {
        'schema': 'm1700_ordering_cost_gate_v1',
        'decision': 'authorize_native_shared3',
    }


def teacher(kl: float) -> dict:
    return {
        'schema': 'm1701a_disjoint_teacher_surface_v1',
        'candidate': {'listwise_kl': kl},
        'gate': {'pass': True, 'deltas': {'positive_mrr': 0.01}},
    }


def signal(delta: float = 0.0) -> dict:
    return {
        'schema': 'm1700_signal_observability_v1',
        'broad': {
            '2048': {'positive_top1': 1.0 + delta, 'positive_mrr': 1.0},
        },
        'hard': {
            'positive_top1': 1.0,
            'positive_mrr': 1.0 + delta,
            'pairwise_accuracy': 1.0,
        },
    }


def test_selection_chooses_lowest_teacher_kl_among_passed_depths() -> None:
    result = MODULE.select(
        training={
            'schema': 'm1701a_projected_gradcache_canary_v1',
            'gate': {'pass': True},
            'checkpoints': {'1': 'one', '2': 'two', '3': 'three'},
        },
        root_signal=signal(),
        orderings=[ordering(), ordering(), ordering()],
        teachers=[teacher(0.3), teacher(0.2), teacher(0.1)],
        signals=[signal(), signal(), signal()],
    )
    assert result['selected_step'] == 3
    assert result['selected_checkpoint'] == 'three'


def test_selection_rejects_a_broad_floor_failure() -> None:
    failed = signal(delta=-0.01)
    gate = MODULE.checkpoint_gate(
        ordering=ordering(),
        teacher=teacher(0.1),
        signal=failed,
        root_signal=signal(),
    )
    assert not gate['pass']
