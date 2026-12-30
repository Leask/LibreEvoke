"""Exhaustive and regression checks for the exact budget envelope."""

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

from l1212_reachgrid import bound, ceilings, counts, solve


def test_center_overlap_and_ties_against_integer_enumeration():
    for c in [[0, 1, 2, 1], [1, 5, 1, 1], [0, 0, 0, 0]]:
        candidates = np.array(list(product(*(range(-v, v + 1) for v in c))))
        for size in range(6):
            rows = candidates[(candidates.sum(1) == 0) & (abs(candidates).sum(1) <= 2 * size)]
            for h in product([-1, 0, 1], repeat=4):
                x = solve(np.array(c), np.array(h), size)
                assert any(np.array_equal(r, x) for r in rows)
                assert x @ h == (rows @ h).max()


def test_valid_grid_and_reflection():
    x = np.array([1., 1., 2., 4.])
    gap = np.array([1., 1., 2., -1.])
    direction = np.array([[.25, .25, -.5, 0.]])
    a = bound(x, gap, direction)
    assert np.array_equal(a, [0., 0., .5, -.5])
    assert np.array_equal(bound(x, -gap, direction), -a)
    assert not bound(x, gap, direction * 0.).any()


def test_single_and_combined_are_not_nested():
    base = np.array([-1., -1.])
    rays = np.array([[2., 0., 0., 1.], [1., 0., 2., 0.]])
    z = ceilings(base, np.array([0., -3.]), rays, np.ones(2))
    assert np.array_equal(z['single'], [1., 0.])
    assert np.array_equal(z['four'], [0., 1.])
    assert np.array_equal(z['union'], [1., 1.])
    assert np.array_equal(z['keep'], [0., -1.])


def test_partial_win_and_losses():
    base = np.array([[1., 1.], [1., 0.], [-1., -1.]])
    out = np.array([[0., 1.], [2., 1.], [1., 0.]])
    assert counts(base, out) == dict(side=[3, 2, 1, 4], joint=[1, 1, 1, 1])
