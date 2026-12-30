"""Tests for independently encoded log odds."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l191_odds import ARMS, inputs, split, train


def test_side_scores_add_once():
    x = np.array([[1., 3.]])
    z = np.array([[3., 2.]])
    m = dict(location=[0., 0., 1., 2.], scale=[1., 3., 2., 1.], coef=[1., 2., -1., 3., .4])
    assert (split(x, m, 0) + split(z, m, 2))[0] == pytest.approx(2.4)
    with pytest.raises(ValueError, match='layout'):
        split(z, m, 3)


def test_calibration_uses_only_frozen_heads():
    prior = [dict(mean=.5), dict(mean=.25)]
    x = np.eye(2)
    design = inputs(x, x, 'calibrate', prior)
    np.testing.assert_allclose(design, np.log(1. / 7.))
    assert inputs(x, x, 'separate', prior).shape == (2, 2)


def test_fold_isolation():
    rng = np.random.default_rng(191)
    x = [{k: rng.normal(size=(40, 7)) for k in ('learned', 'shuffle', 'column', 'shared')}
         for _ in range(2)]
    mask = np.arange(40) < 30
    y = rng.uniform(size=40)
    w = np.ones(30) / 30.
    prior = [dict(mean=.5), dict(mean=.25)]
    v, a = train(x, prior, y, w, mask)
    y[~mask] = 1. - y[~mask]
    z, b = train(x, prior, y, w, mask)
    assert a == b and set(v) == set(ARMS)
    for k in ARMS:
        np.testing.assert_array_equal(v[k], z[k])
