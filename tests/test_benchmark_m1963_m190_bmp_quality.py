from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'benchmark_m1963_m190_bmp_quality.py'
SPEC = importlib.util.spec_from_file_location('m1963_benchmark', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_exact_topk_uses_lexical_ids_at_boundary() -> None:
    scores = np.asarray([9.0, 8.0, 8.0, 1.0])
    ids = ('z', 'b', 'a', 'm')

    actual = MODULE.exact_topk_indices(scores, ids, 2)

    assert actual.tolist() == [0, 2]


def test_exact_topk_matches_full_lexsort_without_ties() -> None:
    scores = np.asarray([1.0, 4.0, 2.0, 3.0])
    ids = ('d', 'c', 'b', 'a')

    actual = MODULE.exact_topk_indices(scores, ids, 3)

    assert actual.tolist() == [1, 3, 2]


def test_deterministic_sample_is_locked_and_even() -> None:
    assert MODULE.deterministic_sample_offsets(10, 4) == (0, 3, 6, 9)
    assert MODULE.deterministic_sample_offsets(3, 16) == (0, 1, 2)


def test_sample_recall_retention_handles_zero_reference() -> None:
    assert MODULE.sample_recall_retention(
        {'recall_at_100': 0.0},
        {'recall_at_100': 0.0},
    ) == 1.0
    assert MODULE.sample_recall_retention(
        {'recall_at_100': 0.5},
        {'recall_at_100': 0.49},
    ) == pytest.approx(0.98)


def test_query_ids_digest_matches_product_matrix_identity() -> None:
    import hashlib

    expected = hashlib.sha256(b'a\0b\0').hexdigest()

    assert MODULE.query_ids_digest(('a', 'b')) == expected
    assert MODULE.query_ids_digest(('b', 'a')) == expected
