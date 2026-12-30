"""Test decomposition in prediction space."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1252_turnfield import FITS, fit, layout, predict, split, targets


def test_pure_scale_does_not_create_a_turn():
    x = np.random.default_rng(1).normal(size=(12, 64, 12))
    b = np.arange(12.)
    t, scale, fraction = split(x, b, -.5 * b)
    assert scale == -.5
    assert not t.any() and fraction == 0.
    with pytest.raises(ValueError):
        split(x, b * 0., b)


def test_signal_and_mirror():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(10, 64, 12))
    axes = rng.normal(size=(10, 2, 8, 64))
    y = targets(axes)
    assert tuple(y) == FITS
    assert np.array_equal(y['native_far'], axes[:, :, 2].mean(1))
    b, info = fit(x, y)
    assert 0. < info['fraction'] <= 1.
    assert np.array_equal(layout(b)['signed'], b['turn'])
    base = predict(x, b['native_far'])
    left, right = (predict(x, b[k]) for k in ('turn', 'mirror'))
    np.testing.assert_allclose(left + right, 2. * base, atol=1.e-12)
    assert np.isclose(np.linalg.norm(left), np.linalg.norm(right))
    assert abs((base * (left - base)).sum()) < 1.e-10
