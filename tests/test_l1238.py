"""Check opening sign and matched controls and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1238_opensignal import responses, utility


@pytest.mark.parametrize('seed', [12, 19, 71, 205])
def test_against_all_assignments(seed):
    from itertools import permutations

    step = np.array([-3., 1., 2., 0., 0., 0.])
    gap = np.random.default_rng(seed).integers(-8, 9, len(step)).astype(float)
    cap = np.array([3., 3., 2., 1., 0., 3.])
    best, delta = utility(step, gap, cap)
    a = np.array(list(permutations(step)) + list(permutations(-step)))
    a = a[(abs(a) <= cap).all(1) & ((a[:, 3:] != 0.).sum(1) <= 1)]
    assert (a[~a[:, 3:].any(1)] @ gap).max() == best
    for j in range(3, 6):
        for k, sign in enumerate((1., -1.)):
            assert delta[k, j] == (a[a[:, j] * sign > 0.] @ gap).max(initial=best) - best
    flip, backward = utility(step, -gap, cap)
    assert flip == best and np.array_equal(delta, backward[::-1])


def test_capacity_ties_and_private_reversal():
    gains = np.zeros((2, 3, 2, 5))
    gains[0, :, 0, 1] = 2.
    gains[0, 1:, 0, 3] = 2.
    bins = np.array([[0., 1., 1., 2., 2.]] * 2)
    base = np.ones((2, 3))
    obs = responses(gains, bins, base)
    assert np.allclose(obs[0], [.5, .25, .25, .5, .5, 0.])
    assert not obs[1].any()
    gains[:, 1:] = gains[:, 1:, ::-1].copy()
    base[:, 1:] *= -1
    other = responses(gains, bins, base)
    assert np.array_equal(obs[:, :3], other[:, :3])
    assert np.array_equal(obs[:, 3], -other[:, 3])
    assert np.array_equal(obs[:, 4], other[:, 4])
