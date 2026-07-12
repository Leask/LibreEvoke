from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1814_official_pruned_fp16_closure.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1814_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_m1814_schema_and_fixed_policy() -> None:
    assert MODULE.SCHEMA == 'm1814_official_pruned_fp16_closure_v1'
    assert MODULE.metric_fidelity(
        {
            'ndcg_at_10': 0.5,
            'map_at_100': 0.5,
            'recall_at_100': 0.5,
            'mrr_at_20': 0.5,
        },
        {
            'ndcg_at_10': 0.501,
            'map_at_100': 0.501,
            'recall_at_100': 0.501,
            'mrr_at_20': 0.501,
        },
        0.001,
    )


def test_conditional_overlap_accepts_identical_short_ranking() -> None:
    metrics = MODULE.conditional_overlap_metrics([[1, 2]], [[1, 2]])
    assert metrics['overlap_at_10'] == 1.0
    assert metrics['overlap_at_100'] == 1.0
    assert metrics['overlap_at_256'] == 1.0
