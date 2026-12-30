"""Frontier checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l138_frontier import calibration, probability
from l138_run import background


def test_tenth_not_tenth_percentile():
    scores = np.arange(60.).reshape(2, 30)
    b, a = calibration(scores)
    assert b[:, 0].tolist() == [20., 50.]
    assert a[:, 0].tolist() == [10., 10.]
    assert np.all(probability(b, (b, a)) == .5)
    assert np.allclose(probability(scores, (b, a)),
                       probability(1.5 * scores + 2., calibration(1.5 * scores + 2.)))


def test_ties_finite_and_no_crossing():
    same = np.ones((5, 32))
    assert (probability(same, calibration(same)) == .5).all()
    bg = background(np.arange(2000), 1, [2001])
    assert len(np.unique(bg)) == 1024
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        background(np.arange(2000), 1, bg)


def test_ce_gradient():
    from scipy.special import expit

    t = np.array([.2, .8])
    x = np.array([-.1, .9])
    a = np.array([3., .2])

    def f(v):
        return a * (np.logaddexp(v / a, 0.) - t * v / a)

    grad = (f(x + 1.e-6) - f(x - 1.e-6)) / 2.e-6
    assert np.allclose(-grad, t - expit(x / a))
