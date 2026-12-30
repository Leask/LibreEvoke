"""Check leverage, intervention paths and strict decision axes."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1117_leverage import ARMS, analyze, influence, split


def test_axes_ties_and_exchange_symmetry():
    x = np.array([(a, b) for a in range(-3, 4) for b in range(-3, 4)])
    y = np.roll(x, 13, axis=0)
    a, b = split(x, y)
    np.testing.assert_array_equal(a + b, (y > 0).all(1).astype(int) - (x > 0).all(1))
    np.testing.assert_array_equal(split(y, x), (-a, -b))
    np.testing.assert_array_equal(split(x[:, ::-1], y), (a, b))


def test_leverage_and_covariance():
    g = np.repeat([1, 2, 3], [1, 5, 65])
    l = g == 1
    s = g == 3
    m = {k: np.repeat(v[:, None], 2, axis=1) for k, v in zip(ARMS, [l, s, l, s], strict=True)}
    z = analyze(m, g, np.array([0, 7, 8, 8]))
    assert z['stats']['delta'] == [64., 0., -.25]
    assert z['stats']['grid'] == z['stats']['delta']
    assert z['stats']['loss_grid'] == [1., 1/3, .5]
    assert z['stats']['gain_both'][0] == 0
    assert z['cov'] == pytest.approx(64/71)
    assert z['leverage'] == dict(lo=-1., hi=.5, need=1)
    assert [x['n'] for x in z['bands']] == [1, 5, 0, 65]


def test_minimum_deletions_is_diagnostic_only():
    assert influence(np.array([-.3, -.2, .1]))['need'] == 2
    assert influence(np.array([-.2, -.1]))['need'] is None
    assert influence(np.array([-.1, .1]))['need'] == 0
