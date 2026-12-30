"""Scale-free interval and sparse dot checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse
from l125_interval import CENTERS, RADIUS, bounds, curve, line, overlap, select, target


def test_partial_ties_and_impossible():
    a = np.array([[-1., 3.], [0., 1.], [1., 1.], [0., -1.]])
    b = np.array([[3., -1.], [0., 1.], [2., 2.], [-1., 1.]])
    lo, hi = bounds(a, b)
    assert np.allclose(hi - lo, [.5, 0., 1., 0.])


def test_exact_interval_against_overlap_and_scale():
    rng = np.random.default_rng(77)
    a, b = rng.normal(size=(2, 30, 2))
    g = np.arange(30)
    actual = curve(a, b, g)
    factor = np.exp(rng.normal(size=a.shape))
    assert np.allclose(actual, curve(a * factor, b * factor, g))
    lo, hi = bounds(a, b)
    for got, center in zip(actual, CENTERS):
        x, y = max(0., center - RADIUS), min(1., center + RADIUS)
        brute = np.maximum(0., np.minimum(y, hi) - np.maximum(x, lo))
        assert np.isclose(got, brute.mean() / (y - x))


def test_frozen_on_tie_or_ordinary_loss():
    g = np.arange(10)
    m = np.ones((10, 1))
    assert select([(m, m, m, g)] * 2, .25) == (.25, 0.)
    assert select([(-m, m, -m, g), (m, -m, m, g)], 0.) == (0., 0.)


def test_quantized_sparse_mix():
    q = sparse.csr_matrix([[1., 0., .25], [.25, .5, .125]])
    d = sparse.csr_matrix([[0., .25, .125], [.25, .5, 0.]])
    pairs = np.array([[0, 0], [0, 1], [1, 0]])
    hits = overlap(q, d, pairs)
    for query in (True, False):
        for shuffled in (True, False):
            score = line(q, d, pairs, hits, query, shuffled, 123)
            for u in (0., .31, 1.):
                x = q if query else d
                z = (1. - u) * x + u * target(x, shuffled, 123)
                z.data = z.data.astype('e').astype(float)
                full = (z @ d.T if query else q @ z.T).toarray()
                assert np.allclose(score(u, True), full[tuple(pairs.T)])
