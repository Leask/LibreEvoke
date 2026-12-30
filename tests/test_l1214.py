"""Verify local constraints and the optimizer against tiny finite instances."""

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

from l1214_veto import masks, solve, summary


def test_orientation():
    x = np.array([[0, 1, 1, 0], [0, 0, -1, 0]])
    distinct, gain, veto, alt, veto_alt, *rest = masks(x)
    assert not distinct[0, 3]
    assert gain[0, 1] and veto[0, 1]
    assert gain[0, 2] and gain[2, 0]
    assert not veto[0, 2] and not veto[2, 0]
    assert alt[0, 2] and veto_alt[0, 2]
    assert np.array_equal(veto.T, rest[-1])


def test_integral_matching():
    rng = np.random.default_rng(43)
    for _ in range(12):
        gap = rng.integers(-5, 6, 4)
        cap = rng.integers(0, 3, 4)
        allowed = rng.random((4, 4)) > .25
        edges = np.argwhere(allowed & (gap[:, None] < gap[None, :]))
        best = 0
        for counts in product(range(3), repeat=len(edges)):
            dx = np.zeros((4, 4), int)
            for (i, j), count in zip(edges, counts, strict=True):
                dx[i, j] = count
            if dx.sum() > 3 or (dx.sum(1) > cap).any() or (dx.sum(0) > cap).any():
                continue
            best = max(best, (dx.sum(0) - dx.sum(1)) @ gap)
        assert solve(gap, allowed, cap, 3)[0] == best


def test_avoid_greedy_trap():
    allowed = np.zeros((4, 4), bool)
    allowed[0, 2:] = allowed[1, 3] = True
    gap = np.array([0, 2, 7, 8])
    assert solve(gap, allowed, np.ones(4, int), 2)[0] == 13


def test_cartesian_and_strict_tie():
    base = np.array([-1., 0., 1., 1.])
    y = np.ones((4, 9))
    y[0, 4:] = 0.
    y[1, 6:] = 0.
    z = summary(base, np.ones(4), base, y)
    assert z['counts']['veto']['null_joint'] == .125
    assert z['passed']
