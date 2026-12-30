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

from l192_within import decompose, preference


def test_ties_and_unequal_weights():
    row = np.array([7, 0, 7, 0, 7, 8])
    val = np.array([5., .2, 5., .6, 4., .2])
    w = np.array([.2, .7, .3, .3, .5, 1.])
    ref = [np.sum(w * (row == r) * np.sign(v - val)) for r, v in zip(row, val, strict=True)]
    np.testing.assert_allclose(preference(row, val, w), ref, atol=1.e-12)


def test_brier_and_two_independent_draws():
    y = np.array([.75, .25, 1.])
    row = np.array([1, 1, 2])
    mass = np.array([4., 4., 2.])
    t = decompose(row, row, mass, y, dict(best=y, flipped=1. - y, tied=np.ones(3) * .5))
    stats = t['arms']
    assert stats['best']['pooled'][0] == pytest.approx(.15)
    assert stats['best']['pooled'][5] == pytest.approx(.1)
    assert stats['flipped']['component'][5] == pytest.approx(-.0625)
    assert stats['tied']['pooled'][5] == pytest.approx(0.)
    assert stats['tied']['pooled'][1] == pytest.approx(.05)
    assert stats['tied']['pooled'][2] == pytest.approx(.20)


def test_no_cross_component_cells():
    x = np.ones(3)
    with pytest.raises(ValueError, match='Mixed component'):
        decompose(x, np.arange(3), x, x, dict(fixed=x))
