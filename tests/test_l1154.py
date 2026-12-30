"""Tests for centering and calibration controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1153_adapt import solve
from l1154_centered import calibration, centered, decompose


def example():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(12, 4)) + 2.
    train = np.arange(12) < 8
    z = rng.normal(size=x.shape)
    z[~train] = 0.
    return x, z, train


def test_translation_and_roles():
    x, z, train = example()
    step, info = centered(x, z, train)
    shifted, _ = centered(x + 10., z, train)
    np.testing.assert_allclose(shifted, step, atol=1.e-12)
    x[~train] *= 37.
    changed, same = centered(x, z, train)
    assert info == same
    np.testing.assert_array_equal(step[train], changed[train])


def test_parent_parts():
    x, z, train = example()
    step, info = solve(x, z, train)
    parts, frac = decompose(x, train, info)
    np.testing.assert_allclose(parts['constant'] + parts['complement'], step, atol=1.e-12)
    np.testing.assert_allclose(parts['complement'][train].mean(0), 0., atol=1.e-12)
    assert 0. < frac < 1.


def test_scale_control():
    base = np.array([1., 2., -5., 4.])
    def part(i):
        return [(np.array([[i]]), np.array([[i + 1]]), np.ones((1, 2)))]

    result = calibration(base, base * 2., part(0), part(2), 1.)
    assert result['ratio'] == 2.
    for k in ['train', 'held']:
        assert result[k] == result['scalar_' + k]
        assert result['norm_' + k] == [0., 0.]
