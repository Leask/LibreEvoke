"""Check strict ties, attainable statuses and signed drop accounting."""

from itertools import product
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1278_winledger import components, invariant, majority, states, summarize


def test_strict_boundaries_by_enumeration():
    pairs = np.array(list(product(range(-2, 3), repeat=2)))
    for r in product(range(3), repeat=2):
        radius = np.broadcast_to(r, pairs.shape)
        expected = []
        for m in pairs:
            moves = np.array(list(product(*(range(-k, k + 1) for k in r))))
            expected.append(all(np.ptp(x) == 0 for x in states(m + moves)))
        np.testing.assert_array_equal(invariant(pairs, radius), expected)


def test_priority_and_conservation():
    before = np.array([[2, 2], [-1, 1], [-1, -1], [1, 1], [-1, -1], [0, -1]])
    after = np.array([[1, 2], [0, 1], [1, 1], [-1, -1], [0, -1], [-1, -1]])
    radius = np.full_like(before, 2)
    radius[0] = 1
    total, groups, ix = summarize(before, after, radius, 1.)
    np.testing.assert_array_equal(ix, np.arange(6))
    assert groups['repair'][2] == 2
    assert groups['damage'][2] == -2
    assert total['net'] == 0
    assert total['wins'] == 2


def test_reversal_parity():
    m, f = np.random.default_rng(1278).normal(size=(2, 64, 2))
    z, even, odd = components(m, f, .3).T
    alt, same, negated = components(-m, -f, .3).T
    np.testing.assert_allclose(same, even, atol=1.e-13)
    np.testing.assert_allclose(negated, -odd, atol=1.e-13)
    np.testing.assert_allclose(z, even + odd, atol=1.e-13)
    np.testing.assert_allclose(alt, even - odd, atol=1.e-13)


def test_majority_is_signed_and_requires_both():
    x = dict(drop=1., stationary=.6, locked=.5, even=1.2)
    y = dict(drop=2., stationary=.6, locked=.3, even=1.6)
    assert majority([x, y]) == dict(locked=False, stationary=False, even=True)
    assert not any(majority([x, dict(y, drop=-1.)]).values())
