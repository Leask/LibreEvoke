"""Check query-level influence and stratified correction moments."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1141_ranknull import center, compare, condition, order


def test_rank_order_and_ties():
    s = np.ones(16)
    pairs = np.array([[1, 0], [2, 4], [9, 14], [13, 11]])
    x = np.arange(32.).reshape(16, 2)
    key, y, values, ties = order(s, pairs, x)
    assert ties == 4
    assert key.tolist() == [1, 20, 14, 29]
    assert np.array_equal(y[:, None] * values, x[pairs[:, 0]] - x[pairs[:, 1]])
    with pytest.raises(ValueError):
        order(s, pairs[[0, 2, 1, 3]], x)


def test_rank_only_labels_vanish():
    keys = np.array([0, 1, 1, 0, 2, 1])
    y = np.array([1., -1., -1., 1., 1., -1.])
    x = np.arange(12.).reshape(6, 2)
    t, info = condition(keys, y, x, 0, np.random.default_rng(8), 100)
    assert info['active'] == 0
    assert not compare(t, t, slice(None))['passed']
    assert np.allclose(t[4], 0.) and np.allclose(t[5], 0.)


def test_mixed_cells_delete_both_pairs():
    keys = np.tile([2, 3], 4)
    y = np.array([1., 1., 1., -1., -1., 1., -1., 1.])
    x = np.stack([y, np.zeros(len(y))], axis=1)
    t, info = condition(keys, y, x, 0, np.random.default_rng(12), 200)
    assert info['active'] == 8
    assert info['error_queries'] == 3
    assert np.allclose(t[2], [.875, 0.])
    for i in range(4):
        ix = np.arange(8) // 2 != i
        assert np.allclose(t[4][i], center(keys[ix], y[ix]) @ x[ix] / 6)


def test_query_may_not_repeat_a_stratum():
    with pytest.raises(ValueError):
        condition(np.zeros(8, dtype=int), np.ones(8), np.eye(8), 0, np.random.default_rng(7))
