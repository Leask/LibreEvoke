from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1700_ordering_cost_gate.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_ordering', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def metrics(multiplier: float = 1.0) -> dict:
    surface = {
        'mean_nonzero': 100.0 * multiplier,
        'p95_nonzero': 120.0 * multiplier,
        'max_df_ratio': 0.1 * multiplier,
        'flops': 2.0 * multiplier,
    }
    return {
        'finite': True,
        'normalized_kl': 1.0 * multiplier,
        'top1_agreement': 0.8,
        'pairwise_agreement': 0.9,
        'row_spearman': 0.85,
        'cost': {'queries': surface, 'documents': surface},
    }


def test_gate_accepts_ordering_safe_cost_safe_candidate() -> None:
    result = MODULE.gate(metrics(), metrics(1.05))
    assert result['pass'] is True
    assert result['cost_ratios']['maximum_ratio'] == 1.05


def test_gate_rejects_cost_overrun() -> None:
    result = MODULE.gate(metrics(), metrics(1.2))
    assert result['pass'] is False
    assert result['checks']['cost_floor'] is False
