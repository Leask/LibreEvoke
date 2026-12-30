"""Check reference volumes, independence and pooled mismatch."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1122_rarefy import codes, combine, diff, excess, sample
from l160_common import roles


def test_hit_and_slot_measures_differ():
    a = np.array([2, 3, 5])
    b = np.array([0, 0, 5])
    w = np.array([0., .25, .75])
    np.testing.assert_allclose(diff(a, b, w), [2/3, .25, 1/3, .25, 1/3, 0.])


def test_expected_excess_matches_categorical_distance():
    from itertools import product

    p, q = [0, 1, 1], [1, 2]
    values = []
    for a, b, c, d in product(p, p, q, q):
        x = np.array([[a], [b], [c], [d]])
        values.append(excess(x[:2], x[2:], np.ones(1))[3])
    v = np.array([1/3, 2/3, 0.]) - np.array([0., .5, .5])
    target = .5 * (v @ v)
    np.testing.assert_allclose(np.mean(values, axis=0), [target, target, 0., 0., target, target])


def test_subsample_replay():
    rng = np.random.default_rng(1122)
    d = csr_matrix(rng.random((14, 9)))
    ids = np.arange(1, 13)
    target = d[[0, 13]]
    w = np.full(18, 1/18)
    y = roles(d, np.zeros(d.nnz, int), ids) // 4
    np.testing.assert_array_equal(codes(d, ids, target), np.r_[y[:9], y[-9:]])
    result = sample(d, target, ids[:4], ids[4:], w, 1122)
    assert sample(d, target, ids[:4], ids[4:], w, 1122) == result
    z = dict(result, slots=18, mass=1.)
    pooled = combine({'1': z, '2': z})
    np.testing.assert_allclose(pooled['paired'], np.mean(result['paired'], axis=0))
