"""Check signed drift decomposition and matched-slot accounting."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1121_drift import action, combine, comparisons, measure, migration, switches


def test_interactions_share_and_efficiency():
    x = np.ones((8, 2, 3))
    x[7] += 3
    np.testing.assert_allclose(action(x), 1.)
    y = np.array([2. + (i & 1) - 2 * ((i >> 1) & 1) for i in range(8)])[:, None, None]
    v = combine([{'keys': measure(y)}])['keys']
    np.testing.assert_allclose(v['shares'], [-1., 2., 0.])
    assert v['reduction'] == -3.


def test_weighted_migration_and_zeros():
    source = np.arange(4)
    dest = np.array([1, 1, 2, 0])
    slots = np.array([0, 1, 3, 3])
    r = migration(source, dest, slots, np.array([2., 1., 3., 5.]))
    assert r['df'] == 1 and r['df_mass'] == 8.
    assert r['size'] == 1 and r['size_mass'] == 2.
    x = np.zeros((8, 1, 3))
    x[0] = [1., 2., 0.]
    x[7] = [-2., 0., 1.]
    v = measure(x)
    assert (v['reversed'], v['vanished']) == (1., 2.)


def test_margin_order_does_not_matter():
    x = np.random.default_rng(121).normal(size=(8, 2, 9))
    y = x[:, 0] - x[:, 1]
    assert measure(y) == measure(-y)
    rows = np.arange(8).reshape(2, 4)
    got = comparisons(rows, np.arange(8) > 3)
    np.testing.assert_array_equal(got, [[0, 1], [2, 3]])


def test_sparse_intervention_identity():
    a = np.array([1., 2., 3.])
    b = np.array([3., 2., 1.])
    hit = np.array([0, 1, 1]), None, np.array([.5, 2., 1.]), None
    got = switches(hit, np.array([2, 0, 2]), np.array([6, 5, 1]), a, b, 2)
    np.testing.assert_array_equal(got.sum(1), [-1., 2.])
    np.testing.assert_array_equal(got[1, [1, 6]], [-2., 4.])
