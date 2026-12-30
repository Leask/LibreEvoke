"""Check one-sided crossings and equal query influence."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1266_crossblend import allocate, crossings, optimal


def test_exact_ties_and_abstention():
    g = np.array([1, 0])
    x = crossings(g, np.array([0., 1.]), np.array([1., 0.]))
    y = crossings(g, np.array([1., 0.]), np.array([0., 1.]))
    assert optimal([x], 1.) == 2.
    assert optimal([y], 1.) == .5
    assert optimal([x, y], 1.) in (.5, 2.)
    assert optimal([x, y], .75) == .75
    assert optimal([(1, [])], .3) == .3
    assert optimal([x, (3, y[1] * 2)], .5) == 2.


def test_bounds_and_wrong_query_match():
    rows = [(4, [(1, 1), (4, -1)]), (4, [(4, 1), (1, -1)]), (1, [])]
    out, supply = allocate(rows, .25)
    assert out[0, 0] == 2.
    assert out[1, 0] == .25
    np.testing.assert_array_equal(out[:, 2], .25)
    np.testing.assert_array_equal(out[:, 3], [.25, 2., .25])
    np.testing.assert_array_equal(supply, [2, 2, 0])


def test_grid_source_optimality():
    rng = np.random.default_rng(1266)
    for _ in range(100):
        g = rng.integers(0, 4, 8)
        s, l = rng.integers(-3, 4, (2, 8)).astype(float)
        i, j = np.where(g[:, None] > g[None, :])
        coef = optimal([crossings(g, s, l)], .5)
        z = s + coef * l
        scores = 100 * s + np.arange(701)[:, None] * l
        assert (z[i] > z[j]).sum() == (scores[:, i] > scores[:, j]).sum(1).max()
