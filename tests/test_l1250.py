"""Test attainable margins and ranking influence."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1250_influence import choose, direction, half, kernel


def test_grid_radius_matches_exhaustive_moves():
    w = 2. ** -20 * np.ones(4)
    d = np.array([1., -2., 3., 3.])
    step = transfer(np.arange(4), w, d)[0]
    unit = 2. ** -24
    assert abs(step).sum() == 2 * unit
    assert step @ d == max(unit * (a - b) for a in d for b in d)


def test_margin_boundary_and_null_contrast():
    radius = np.array([2., 2., 0., 1.])
    margin = np.array([1., -2., 0., .5])
    assert kernel(margin, radius).tolist() == [.25, 0., 0., .5]
    with pytest.raises(ValueError):
        kernel(margin, -radius)


def test_label_inversion_preserves_native_orientation():
    ids = np.arange(64)
    w = np.linspace(.15, .20, 64).astype('e').astype(float)
    d = np.eye(64)[:8]
    g = np.arange(8)
    a, counts = direction(ids, w, d, g)
    b, _ = direction(ids, w, d, -g)
    assert counts[:2].tolist() == [28, 28]
    np.testing.assert_allclose(a[0], -b[0])
    np.testing.assert_allclose(a[1], b[1])
    raw = transfer(ids, w, w)[0]
    assert np.array_equal(choose(ids, w, raw, np.zeros(64)), raw)
    g = g % 4
    first = half(ids, w, raw, d, g, raw, 4, 0)
    g[1::2] = 3
    other = half(ids, w, raw, d, g, raw, 4, 0)
    assert np.array_equal(first['steps'], other['steps'])
