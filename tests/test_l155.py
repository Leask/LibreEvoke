"""Offline target checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l155_mixture import examples, solve


def test_exclusion():
    ordinary = np.array([[0, 1], [2, 3]])
    db = dict(ordinary=ordinary, group=np.array([0, 0, 1, 1]))
    held = db['group'] == 1
    x = np.array([[1., 0.], [0., 1.], [np.nan, 0.], [np.nan, 0.]])
    z, wt = examples(db, x, held, True)
    assert z.tolist() == [[1., -1.]]
    assert wt.tolist() == [1.]


def test_nonnegative_and_omitted():
    z = np.array([[1., 1., -1.], [2., 2., -2.]])
    w, _ = solve(z, np.array([.5, .5]), [1, 2])
    assert w[0] == 0. and w[1] > 0. and w[2] == 0.


def test_column_rescaling():
    x = np.random.default_rng(155).normal(size=(400, 3)) + .3
    wt = np.ones(len(x)) / len(x)
    y = x * [3., .01, 7.]
    a, _ = solve(x, wt, [0, 1, 2])
    b, _ = solve(y, wt, [0, 1, 2])
    np.testing.assert_allclose(x @ a, y @ b, atol=1.e-6)
