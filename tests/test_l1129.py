"""Check centering, bounds and within-cell placebos."""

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

from l1129_repeats import basis, center, decode, measure, rotate


def test_recover_counts():
    x = np.array([[1., 0., np.log(2.)], [.75, 0., np.log(4.)]], dtype='f')
    n, h = decode(x)
    assert n.tolist() == [1, 3] and h.tolist() == [0., .25]


def test_crossing_is_forbidden():
    g = np.array([2, 1, 2, 4, 1, 1])
    p = rotate(g, np.arange(6))
    assert sorted(p) == list(range(6))
    assert np.array_equal(g[p], g)
    assert np.flatnonzero(p == np.arange(6)).tolist() == [3]


def test_weighted_center():
    mass = np.arange(1., 129.)
    a = np.zeros((128, 9))
    a[:, :2] = [.3, .7]
    z, v = center(mass, a, np.repeat([.2, .4], 64))
    assert np.max(abs(z)) < 1.e-14 and np.max(v) < 1.e-24
    z, v = center(mass, a, np.arange(128) / 128.)
    assert min(v) > 0 and np.max(abs(mass @ z)) < 1.e-10


def test_no_dependence_on_companions():
    q = csr_matrix(np.ones((2, 64)))
    ref = np.full(64, .1), np.ones(64)
    n = np.tile([1, 2], 64)
    h = np.linspace(0., .5, 128) * (n > 1)
    a, vals = basis(q, ref, [1, 33], n, h)
    b, other = basis(q[1:], ref, [33], n[64:], h[64:])
    assert np.array_equal(a[64:], b)
    for k in vals:
        assert np.array_equal(vals[k][64:], other[k])
    assert (vals['exact'][n == 1] == 0.).all()
    assert measure(q.data, a, n, vals)['info']['exact']['changed'] == 1.
