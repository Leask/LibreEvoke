"""Tests for radial calibration."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1164_radial import encode, feature, fit, objective


def test_held_exclusion_and_roundtrip():
    x = csr_matrix([[1., 2.], [2., 4.], [3., 4.], [0., 0.]])
    train = np.array([0, 1, 0])
    f, p, mu = feature(x, train, np.random.default_rng(4))
    assert np.isclose(mu, np.log(np.sqrt(10.)))
    assert sorted(p[:2]) == sorted(f[:2]) and p[2] == f[2] and f[3] == 0.
    y, n = encode(x, f, 1.)
    assert n == 0 and np.array_equal(y.indptr, x.indptr)
    np.testing.assert_allclose(y.toarray()[:3], x.toarray()[:3] * np.exp(f[:3, None]), rtol=.001)
    assert encode(x, f, 0.)[0] is x


def test_two_sides_and_analytic_gradient():
    terms = [(np.array([[0, 2], [1, 3]]), np.array([[1, 3], [2, 4]]),
              np.array([[.5, .75], [.5, .25]]))]
    sem = np.arange(1., 6.)
    lex = np.arange(1., 6.)[::-1] * .2
    x = np.random.default_rng(42).normal(size=(5, 2))
    beta = np.array([.3, -.6])

    def fun(b):
        y = sem * np.exp(x @ b)
        risk, grad = objective(lex + y, terms, .3)
        return risk, x.T @ (grad * y)

    step = np.eye(2) * 1.e-6
    approx = [(fun(beta + d)[0] - fun(beta - d)[0]) / 2.e-6 for d in step]
    np.testing.assert_allclose(approx, fun(beta)[1], atol=1.e-6)
    value, stats = fit(sem, lex, x, terms, .3)
    assert np.max(np.abs(value)) <= 1.
    assert stats['loss'] < fun(np.zeros(2))[0]
