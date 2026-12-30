"""Tests for ordinal weak supervision and overlap controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1191_weakpairs import classify, measure, pack, supply


def test_ordinal_weak_orientation_is_invariant():
    y = np.array([1, 2, 0, 0, 2, 2, 3, 0, 2, 1, 0, 1, 1, 1, 2, 2, 3, 2, 2, 1])
    rows = np.arange(20).reshape(5, 4)
    weak, r = classify(rows, y)
    assert weak.tolist() == [[1, 0, 3, 2], [6, 7, 4, 5]]
    assert r == dict(total=5, both_tied=1, one=2, opposed=1, same=1)
    assert np.array_equal(weak, classify(rows, np.array([0, 1, 8, 100])[y])[0])


def test_unseen_pair_can_reuse_an_old_corner():
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0], [0, 2], [2, 0], [2, 2]])
    stats, choice = measure(keys, np.arange(3), np.zeros(7, int),
                            np.array([[0, 4, 5, 6]]), np.array([[0, 1, 2, 3]]))
    assert stats['no_products'] == stats['no_dyad'] == 1
    assert stats['no_keys'] == stats['no_queries'] == stats['no_family'] == len(choice) == 0


def test_pack_respects_proxy_families_and_queries():
    q = np.array([[0, 1], [1, 2], [3, 4], [5, 6]])
    d = np.array([[0, 1], [2, 3], [1, 4], [5, 6]])
    pick = pack(q, d, np.array([0, 0, 0, 1]), np.arange(16).reshape(4, 4))
    assert pick.tolist() == [3, 0]


def test_held_or_missing_grade_never_creates_a_tie():
    keys = np.array([[i, j] for i in range(4) for j in range(2)])
    db = dict(group=np.zeros(8, int), links=np.array([0]), dual=np.zeros((0, 4), int))
    take = keys[:, 0] == 3
    y = np.array([1, 0, 2, 2, -1, 1, 3, 3])
    result, packed = supply(keys, np.arange(2), db, y, take)
    assert result['one'] == result['total'] == 1
    assert packed.tolist() == [[0, 1, 2, 3]]
    y[take] = -1
    assert result == supply(keys, np.arange(2), db, y, take)[0]
