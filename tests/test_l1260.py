"""Test exact threshold, partner, choice and private veto accounting."""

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

from l1260_decisionreach import account, barriers


def test_mutually_exclusive_and_tie():
    origin = np.array([-1., -.5, -1., 1., -1., 1., -1., 1., -1., 1.])
    change = np.array([1., 1., -.5, 0., 1., 0., -2., 0., 2., 0.])
    radius = np.full(10, 2.)
    radius[0] = 1.
    code, exposed = barriers(origin, change, radius)
    np.testing.assert_array_equal(code, [0, 1, 2, -1, 3, -1, 4, -1, 5, -1])
    assert not exposed[:2].any() and exposed[2:].all()


def test_grid_vs_exhaustive_privileged_menu():
    rng = np.random.default_rng(26)
    start = rng.integers(-3, 4, size=(100, 3)).astype(float)
    delta = rng.integers(-4, 5, size=start.shape).astype(float)
    info, flags, _, _ = account(start, delta, np.full(100, 4.))
    for r in range(50):
        v, d = start[2 * r:2 * r + 2], delta[2 * r:2 * r + 2]
        for t, choices in enumerate(((-1, 0, 1), (0, 1))):
            pool = [v + np.array(s)[:, None] * d for s in product(choices, repeat=2)]
            wins = [m for m in pool if (m[:, 0] > 0.).all() and (v[:, 0] <= 0.).any()]
            kept = [m for m in wins if ((v[:, 1:] <= 0.) | (m[:, 1:] > 0.)).all()]
            assert flags[r, 1 + 2 * t] == bool(wins)
            assert flags[r, 2 + 2 * t] == bool(kept)
    assert sum(info['wrong'].values()) == int((start[:, 0] <= 0.).sum())


def test_partner_knocked_out():
    start = np.array([[-1., 1., 1.], [1., 1., 1.]])
    move = np.array([[2., -1., 0.], [-2., 0., 0.]])
    info, _, _, _ = account(start, move, np.ones(2) * 2.)
    assert info['positive'] == info['stranded'] == info['veto'] == 1
    assert info['repair'] == info['safe'] == 0
