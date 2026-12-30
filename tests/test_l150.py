"""Calibrated ratio checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l150_calibrated import mapping, optimize, train


def test_positive_rescaling():
    x = np.random.default_rng(150).normal(size=(200, 4))
    x[:, 0] += .6
    x[:, 1] += .3
    wt = np.ones(len(x)) / len(x)
    a, stats = optimize(x, wt)
    b, scaled = optimize(x * 100., wt)
    np.testing.assert_allclose(a, b, atol=1.e-6)
    assert scaled['scale'] == pytest.approx(stats['scale'] * 100.)
    assert a.min() >= .25 and a.max() <= 4.


def test_numeric_ablations():
    x = mapping('digits')
    assert x.sum() == 1 and x[3] == 1
    x = mapping('generic')
    assert x[3] == x[5] and len(set(x)) == 9


def test_holdout_scale():
    db = dict(ordinary=np.array([[0, 1], [2, 3]]), group=np.array([0, 0, 1, 1]))
    x = np.eye(4, 10)
    sem = np.array([1., 0., 1., 0.])
    mask = db['group'] == 0
    a, first = train(sem, x, db, mask, 'scalar')
    sem[2] = 1.e9
    b, second = train(sem, x, db, mask, 'scalar')
    np.testing.assert_array_equal(a, b)
    assert first == second
