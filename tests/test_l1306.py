"""Check action confounds, silence and off-diagonal risk."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1306_crossrisk import correlation, forecast, moments, relative, target


def test_off_diagonal():
    docs = np.array([[1., 1.], [0., 0.], [2., 2.]])
    actions = np.repeat([[1., -1.], [1., 1.]], 3, axis=0)
    x = forecast(docs, actions, np.ones(2))
    np.testing.assert_equal(x[:, 0], -1.)
    np.testing.assert_equal(x[:, 1:], 0.)
    np.testing.assert_equal(relative(np.zeros((6, 4))), 0.)


def test_group_intercepts():
    x = np.arange(24.).reshape(1, 2, 3, 4).repeat(5, axis=0)
    ok = np.ones((5, 2), dtype=bool)
    ok[1, 0] = False
    y = x[..., 0].copy()
    m = moments(x, y, ok)
    np.testing.assert_equal(correlation(m.sum(0, keepdims=True)), 0.)
    x += np.arange(5)[:, None, None, None]
    m = moments(x, -x[..., 0], ok)
    np.testing.assert_allclose(correlation(m.sum(0, keepdims=True)), -1.)


def test_bootstrap_weights():
    rng = np.random.default_rng(45)
    x = rng.normal(size=(13, 2, 3, 4))
    y = rng.normal(size=(13, 2, 3))
    mask = rng.random((13, 2)) < .6
    sample = rng.integers(13, size=13)
    m = moments(x, y, mask)
    ref = moments(x[sample], y[sample], mask[sample])
    actual = np.bincount(sample, minlength=13)[None] @ m
    np.testing.assert_allclose(correlation(actual), correlation(ref.sum(0, keepdims=True)))


def test_without_grade_gaps():
    y, counts = target(np.arange(64), np.ones(64), np.ones((3, 64)),
                       np.ones(3), np.zeros((3, 4)), np.zeros((7, 64)))
    assert not y.any() and not counts.any()
