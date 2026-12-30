"""Exact subset regression: brute force, identities and gradient checks."""

from itertools import combinations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.special import logsumexp

from l1274_setrank import COLUMNS, conditional, objective, pairwise


def inputs():
    s = np.random.default_rng(1274).normal(size=(6, 7))
    mask = np.arange(7)[None, :] < np.arange(1, 7)[:, None]
    return s, mask


def test_partition_and_marginals_by_enumeration():
    s, e = inputs()
    loss, grad = conditional(s, e)
    for i, (v, m) in enumerate(zip(s, e, strict=True)):
        k, n = m.sum(), len(m)
        sets = np.array(list(combinations(range(n), k)))
        z = v[sets].sum(1)
        weights = np.exp(z - logsumexp(z))
        inc = np.bincount(sets.ravel(), np.repeat(weights, k), minlength=n)
        factor = n / (2 * k * (n - k))
        np.testing.assert_allclose(loss[i], (logsumexp(z) - v[m].sum()) * factor)
        np.testing.assert_allclose(grad[i], (inc - m) * factor, atol=1.e-12)


def test_flat_gradients_match_pairwise():
    s, e = inputs()
    np.testing.assert_allclose(conditional(s * 0., e)[1], pairwise(s * 0., e)[1], atol=1.e-13)


def test_extreme_offset_complement():
    s, e = inputs()
    loss, g = conditional(s * 80. + 900., e)
    alt, v = conditional(s * -80., ~e)
    np.testing.assert_allclose(loss, alt, atol=1.e-10)
    np.testing.assert_allclose(g, -v, atol=1.e-10)
    np.testing.assert_allclose(g.sum(1), 0., atol=1.e-10)


@pytest.mark.parametrize('name', COLUMNS)
def test_independent_finite_difference(name):
    s, e = inputs()
    rng = np.random.default_rng(38)
    beta = rng.normal(size=4)
    batch = [(np.stack([s, -s], axis=2), e, np.roll(e, 1, axis=1))]
    args = rng.normal(size=(s.size, 4)), batch, name, len(s)
    _, g = objective(beta, *args)
    eps = 1.e-5
    change = [objective(beta + d, *args)[0] - objective(beta - d, *args)[0] for d in np.eye(4) * eps]
    np.testing.assert_allclose(g, np.array(change) / (2 * eps), rtol=1.e-7, atol=1.e-9)
