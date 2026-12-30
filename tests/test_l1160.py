"""Tests for role-matched evidence transfer."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1160_concordance import neighbors, permutations, summary, targets


def test_cross_link_nearest():
    ids = np.array([[1, 2], [1, 3], [1, 4], [1, 5]])
    links = np.array([0, 0, 1, 2])
    score = np.array([[0, 5, 1, 3], [5, 0, 0, 0], [1, 0, 0, 1], [3, 0, 1, 0]])
    base, near, stats = neighbors(ids, links, score)
    assert stats == dict(matched=4, context=3, edges=10)
    assert near[0, 6] == 1. and near[0, 2] == 0.
    assert near[2, 4] == .5 and near[2, 6] == .5
    assert base[0, 4] == .5 and base[0, 6] == .5
    order = np.tile(np.arange(4), (3, 1))
    t = np.array([[1., 0.], [1., 0.], [-1., 0.], [1., 0.]])
    out, _ = summary(t, links, order, base, near)
    assert out['evidence']['paired'] == 4
    assert not out['identity']['passed']


def test_flat_and_signed():
    u = np.zeros((2, 8, 8))
    u[0, 0] = 1.
    force = np.zeros((2, 16))
    force[0, 0] = -1.
    t = targets(u, force)
    np.testing.assert_allclose(t['utility'], t['force'])
    assert t['utility'][0, 0, 0] > 0.
    assert not t['force'][1].any()


def test_null_preserves_rows():
    a = np.tile(np.arange(16., 0., -1.), (20, 1))
    order = permutations(a, 0)
    np.testing.assert_array_equal(np.sort(order, axis=1), np.tile(order[0], (len(order), 1)))
    assert not np.array_equal(order[0], order[1])
