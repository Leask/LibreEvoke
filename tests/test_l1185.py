"""Tests for exact consistent independent slot draws."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1185_slotnull import distributions, integrate


def test_singleton_and_hidden_choices():
    ids = np.array([0, 0, 0, 1])
    p = distributions(ids, np.array([1, 2, 3, 1]), np.array([2, 1]),
                      np.array([True, True, False, True]))
    np.testing.assert_allclose(p[:, 2], [.5, 0., .5, 1.])
    np.testing.assert_allclose(p[:, 3], [.5, .5, 0., 1.])


def test_consistent_choices_and_ties_match_enumeration():
    rows = np.array([[0, 1, 2, 3], [1, 0, 3, 2]])
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    base = np.array([2., 1., 2., 1.])
    y = np.array([[2., 0., 2.], [1., 0., 2.], [2., 1., 2.], [1., 0., 1.]])
    width = np.array([2, 3])
    p = np.zeros((2, 3, 4))
    p[0, :2] = .5
    p[1] = 1. / 3.
    got = integrate(rows, keys, base, y, width, p, True)
    expected = np.zeros((2, 2))
    for i in range(2):
        for j in range(3):
            x = np.array([y[0, i], y[1, j], y[2, j], y[3, i]])
            for sign, v in ((1, x), (-1, base)):
                gap = v[rows[:, ::2]] - v[rows[:, 1::2]]
                w = (gap > 0.).all(1).astype(int)
                expected += sign * np.c_[w, w - (gap < 0.).all(1)] / 6.
    for arm in range(4):
        np.testing.assert_allclose(got[:, arm], expected, atol=1.e-12)
    assert not integrate(rows, keys, base, np.tile(base[:, None], (1, 3)), width, p, True).any()
