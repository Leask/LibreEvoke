"""Two-sided support checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l165_reach import compare, reachable


def test_linear_program_crosscheck():
    from scipy.optimize import linprog

    rng = np.random.default_rng(165)
    z = rng.normal(size=(50, 2, 11))
    b = rng.normal(size=(50, 2))
    low = rng.uniform(.1, .4, 11)
    high = rng.uniform(1., 4., 11)
    got, sides = reachable(b, z, low, high)
    for i in range(len(z)):
        fit = linprog(np.r_[np.zeros(11), -1.], np.column_stack([-z[i], np.ones(2)]),
                      b[i], bounds=list(zip(low, high)) + [(None, None)])
        assert fit.success and abs(got[i] + fit.fun) < 1.e-8
        assert got[i] <= sides[i]


def test_conflict_and_tie():
    b = np.array([[1., -2.], [1., -1.], [2., -1.], [0., 0.]])
    x = np.array([[[-1.], [1.]]] * 3 + [[[0.], [0.]]])
    got, upper = reachable(b, x, .25, 4.)
    np.testing.assert_allclose(got, [-.5, 0., .5, 0.])
    assert upper[0] > 0.


def test_single_and_both():
    s = np.array([1., 0., -1., 0.])
    teacher = np.abs(s)
    boxes = {'a': (s, np.zeros((4, 2)), .5, 2.)}
    r = compare(boxes, s, teacher, np.arange(4).reshape(-1, 2))
    assert r['boxes']['a']['all'] == [1, 1, 0, 0]
    r = compare(boxes, s, teacher, np.arange(4).reshape(-1, 4))
    assert r['boxes']['a']['rescue'] == [0, 1, 0, 0]
