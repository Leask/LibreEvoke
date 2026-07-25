from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'evaluate_m1972_native_compact_dense_pg',
    SCRIPTS / 'evaluate_m1972_native_compact_dense_pg.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_corrected_order_protects_head_and_reorders_tail() -> None:
    doc_ids = ['d0', 'd1', 'd2', 'd3']
    baseline = np.asarray([4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    correction = np.asarray([0.0, 0.0, 0.0, 10.0], dtype=np.float32)
    assert MODULE.corrected_order(
        doc_ids,
        baseline,
        correction,
        weight=5.0,
        protected_head=2,
    ) == ['d0', 'd1', 'd3', 'd2']


def test_corrected_order_cannot_promote_outside_window() -> None:
    doc_ids = ['d0', 'd1', 'd2', 'd3', 'd4']
    baseline = np.asarray([5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    correction_indices = np.asarray([0, 1, 2], dtype=np.int64)
    correction = np.asarray([0.0, 0.0, 10.0], dtype=np.float32)
    assert MODULE.corrected_order(
        doc_ids,
        baseline,
        correction,
        weight=5.0,
        protected_head=1,
        correction_indices=correction_indices,
    ) == ['d0', 'd2', 'd1', 'd3', 'd4']


def test_metric_delta_is_explicit_for_all_metrics() -> None:
    baseline = {name: 0.5 for name in MODULE.METRICS}
    candidate = {name: 0.6 for name in MODULE.METRICS}
    actual = MODULE.metric_delta(candidate, baseline)
    assert set(actual) == set(MODULE.METRICS)
    assert np.allclose(list(actual.values()), 0.1)


def test_fetch_shape_contract_matches_packed_int4() -> None:
    rows = MODULE.compact.QuantizedRows(
        values=np.asarray([[0x7E], [0xE7]], dtype=np.uint8),
        scales=np.asarray([1.0 / 7.0, 1.0 / 7.0], dtype=np.float32),
        dimensions=2,
        bits=4,
        bytes_per_row=5,
    )
    scores = MODULE.compact.packed_int4_scores(
        rows,
        np.asarray([1.0, 0.0], dtype=np.float32),
        np.arange(2, dtype=np.int64),
    )
    assert np.allclose(scores, [1.0, 0.0])
