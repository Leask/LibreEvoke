"""Check the swap envelope against enumeration."""

from itertools import combinations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l199_reserveq import best, reserve, screen


def test_reserve_identity_and_weight():
    scores = np.arange(130, 0, -1, dtype=float)
    source = np.r_[np.arange(63), 65]
    ids, n = reserve(scores, source, 64.)
    assert n == 63
    np.testing.assert_array_equal(ids, np.arange(66, 128))


def test_oracle_agrees_with_enumeration():
    rng = np.random.default_rng(199)
    x, y = rng.normal(size=(2, 6, 5))
    counts = np.arange(6)
    for limit in [1, 4]:
        cut, swap = best(x, y, counts, limit)
        for i, n in enumerate(counts):
            drop = [0.]
            both = [0.]
            for k in range(1, limit + 1):
                for idx in combinations(range(5), k):
                    v = -x[i, list(idx)].sum()
                    drop.append(v)
                    for add in combinations(range(n), k):
                        both.append(v + y[i, list(add)].sum())
            assert np.isclose(cut[i], max(drop))
            assert np.isclose(swap[i], max(both))


def test_both_sides_must_win():
    x = np.zeros((4, 4))
    y = x.copy()
    y[[0, 2], 0] = 3.
    r = np.array([[0, 1, 2, 3]])
    q = np.array([0, 0, 1, 1])
    s = np.array([0., 1., 1., 2.])
    for n in [0, 1]:
        z = screen(r, q, s, x, y, np.array([1, n]), q)
        assert z['1']['extra'] == n
        assert z['4']['swap'] == n
