from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'evaluate_p1_native_atoms_pg.py'
SPEC = importlib.util.spec_from_file_location('m1916_native_eval', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_percentile_interpolates_sorted_values() -> None:
    assert MODULE.percentile([4.0, 1.0, 2.0, 3.0], 0.50) == 2.5
    assert MODULE.percentile([1.0, 3.0], 0.95) == pytest.approx(2.9)


def test_latency_summary_reports_common_quantiles() -> None:
    result = MODULE.latency_summary_ms([1.0, 2.0, 3.0, 4.0])
    assert result['mean'] == 2.5
    assert result['p50'] == 2.5
    assert result['minimum'] == 1.0
    assert result['maximum'] == 4.0


def test_latency_summary_preserves_empty_evaluation_behavior() -> None:
    result = MODULE.latency_summary_ms([])
    assert result == {
        'mean': 0.0,
        'p50': 0.0,
        'p95': 0.0,
        'p99': 0.0,
        'minimum': 0.0,
        'maximum': 0.0,
    }


def test_relevance_trace_records_positive_ranks() -> None:
    row = MODULE.relevance_trace_row(
        query_id='q1',
        ranked_docs=['d2', 'd4', 'd1'],
        qrels={'d1': 2.0, 'd3': 1.0},
    )
    assert row == {
        'candidate_count': 3,
        'query_id': 'q1',
        'relevant_docs': [
            {'doc_id': 'd1', 'grade': 2.0, 'rank': 3},
            {'doc_id': 'd3', 'grade': 1.0, 'rank': None},
        ],
    }
