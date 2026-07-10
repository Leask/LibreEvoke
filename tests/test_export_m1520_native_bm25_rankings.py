from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'export_m1520_native_bm25_rankings.py'
SPEC = importlib.util.spec_from_file_location('m1520_bm25', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_ranking_payload_preserves_order_and_scores() -> None:
    payload = MODULE.ranking_payload(
        'q1',
        ['d2', 'd1'],
        [2.0, 1.0],
    )

    assert payload == {
        'query_id': 'q1',
        'doc_ids': ['d2', 'd1'],
        'scores': [2.0, 1.0],
    }


def test_ranking_payload_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match='duplicate BM25'):
        MODULE.ranking_payload('q1', ['d1', 'd1'], [1.0, 0.5])


def test_ranking_payload_rejects_mismatched_scores() -> None:
    with pytest.raises(ValueError, match='length mismatch'):
        MODULE.ranking_payload('q1', ['d1'], [])
