"""Post-storage matching, bounds, and attribution."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1203_masscurve import features
from l1204_matchedmotion import ARMS, contrast, match_mass, move, summarize


def test_replay_actual_stored_motion_and_zero():
    w = np.tile(np.arange(1., 65.), (2, 1))
    f = features(w)
    b = np.array([1., 0., 0.])
    target = move(w, (w * (1. + .125 * (f @ b))).astype('e'))
    target[0] = 0.
    x, scale = match_mass(w, f, b, target)
    assert np.array_equal(move(w, x), target)
    assert np.array_equal(x[0], w[0]) and scale[0] == 0.


def test_closest_on_quantized_steps_and_unreachable():
    w = np.ones((2, 1))
    f = np.array([[[1., 0., 0.]], [[0., 0., 0.]]])
    target = np.array([.75 / 1024., 1.])
    x, _ = match_mass(w, f, np.array([2., 0., 0.]), target)
    actual = move(w, x)
    assert np.array_equal(actual, [1. / 1024., 0.])
    assert not summarize(target, actual)['passed']


def test_match_requires_both_tails_and_total():
    goal = np.ones(100)
    assert summarize(goal, goal)['passed']
    assert not summarize(goal, goal * 1.02)['passed']
    assert not summarize(goal, np.r_[1.1, .9, goal[2:]])['passed']


def test_direction_and_magnitude_are_additive():
    main = [[6, .4, .5], [3, .2, .1]]

    def table(x):
        arms = {k: x for k in ARMS}
        return dict(dual=dict(arms=dict(arms, bridge=main)))

    out = contrast(table([[5, .3, .5], [2, .1, .09]]), table([[3, .1, .1], [1, .1, .1]]))
    assert not out['random']['rank']
    assert out['neutral']['direction'][0][0] == 1
    assert out['neutral']['matched_minus_original'][0][0] == 2
    assert 'matched_minus_original' not in out['reverse']
