"""Tests for projection and training isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1156_projection import limit, project


def problem():
    rng = np.random.default_rng(115601)
    x = rng.normal(size=(30, 5))
    z = rng.normal(size=x.shape)
    train = np.arange(len(x)) < 20
    z[~train] = 0.
    return x, z, train


def test_normal_equation_and_residual():
    x, z, train = problem()
    y, info, matrix, direct = project(x, z, train, True)
    center = x - x[train].mean(0)
    a = center[train]
    m = a.T @ z[train]
    reg = np.eye(x.shape[1]) * info['penalty']
    np.testing.assert_allclose((a.T @ a + reg) @ matrix, m)
    np.testing.assert_allclose(limit(center @ matrix, z, train)[0], y)
    np.testing.assert_allclose(limit(center @ m, z, train)[0], direct[0])
    assert info['predicted'] > 0. and info['actual'] <= .01000001


def test_holdout_and_cap():
    x, z, train = problem()
    _, stats, coef, _ = project(x, z, train)
    x[~train] *= 1.e4
    y, same, other, _ = project(x, z, train)
    assert stats == same
    np.testing.assert_array_equal(coef, other)
    np.testing.assert_allclose(np.linalg.norm(y[~train], axis=1), .03)
    direct, _ = limit(z, z, train)
    assert not direct[~train].any()
