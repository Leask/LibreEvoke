from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "audit_m1915_granite_support_boundary.py"
SPEC = importlib.util.spec_from_file_location("m1915_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_truncate_rows_keeps_highest_values_and_sorted_ids() -> None:
    matrix = sparse.csr_matrix(
        ([1.0, 5.0, 3.0], [1, 4, 7], [0, 3]),
        shape=(1, 10),
        dtype=np.float32,
    )
    result = MODULE.truncate_rows_by_value(matrix, 2)
    assert result.indices.tolist() == [4, 7]
    assert result.data.tolist() == [5.0, 3.0]


def test_candidate_scores_preserves_nine_candidate_rows() -> None:
    queries = sparse.csr_matrix([[1.0, 2.0]])
    documents = sparse.csr_matrix(
        [[float(index), 1.0] for index in range(9)]
    )
    result = MODULE.candidate_scores(queries, documents)
    assert result.shape == (1, 9)
    assert result.tolist() == [[float(index + 2) for index in range(9)]]


def test_branch_signal_requires_large_safe_gain() -> None:
    baseline = {
        "positive_pairwise": 0.8,
        "teacher_top1_agreement": 0.6,
        "positive_top1": 0.5,
    }
    small = {
        "positive_pairwise": 0.804,
        "teacher_top1_agreement": 0.604,
        "positive_top1": 0.5,
    }
    large = dict(small, positive_pairwise=0.806)
    unsafe = dict(large, positive_top1=0.494)
    assert not MODULE.branch_signal(small, baseline)
    assert MODULE.branch_signal(large, baseline)
    assert not MODULE.branch_signal(unsafe, baseline)
