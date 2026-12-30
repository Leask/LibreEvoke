"""Scalar calibration, gradient and centering tests."""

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
from scipy.special import expit

from l181_capture import alignment, measure, temperature


def test_fit_and_gradient():
    x = np.array([2., 1., 3., 5., 10.])
    i, j = np.array([0, 0, 1]), np.array([1, 2, 3])
    y = expit(1.5 * (x[i] - x[j]))
    aux = i, j, np.ones(3) / 3., dict(learned=y), {}
    assert np.isclose(temperature(x, aux), 1.5)
    assert abs(measure(dict(lexical=x), aux, 1.5)[0]['lexical']) < 1.e-10
    v = np.arange(5) - 2.
    _, g = measure(dict(lexical=x), aux, .6)
    eps = 1.e-6
    kl, _ = measure(dict(lexical=x, a=x + eps * v, b=x - eps * v), aux, .6)
    assert np.isclose((kl['b'] - kl['a']) / (2. * eps), g @ v)
    assert g[-1] == 0.


def test_centered_token_bound():
    d = csr_matrix([[1., 1., 1., 1., 5.]])
    terms = np.arange(5), np.arange(5), np.ones(5)
    pos = np.array([0, 0, 1, 2, -1])
    owner = np.zeros(3, dtype=int)
    t = np.array([.4, .5, -.5])
    g = np.array([3., -1., 4., -2., -200.])
    # Before the 1/4 factor, centered gradients are (2,-2,3,-3).
    out = alignment(d, pos, owner, terms, g, t)
    assert np.isclose(out['keep'], .6)
    assert np.isclose(out['fraction'], .5)
    assert np.isclose(out['sign'], 1.)
    assert np.isclose(out['amplitude'], .5)
