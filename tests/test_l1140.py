"""Check scale separation and independent score replays."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1139_reciprocal import ARMS, measure
from l1140_radial import attribute, verify


def test_positive_scale_has_no_new_wins():
    x = np.arange(8.)[None]
    stats = attribute(x, 2 * x + 7., np.array([[3, 1], [4, 3]]))
    assert stats['scale'] == pytest.approx(1.5)
    assert stats['unit'] == pytest.approx(0.)
    assert stats['cells']['both']['weight'] == 1.


def test_pure_reversal():
    x = np.arange(8.)[None]
    r = attribute(x, -x, np.array([[2, 1], [4, 7]]))
    assert r['residual'] == pytest.approx(r['raw'])
    assert r['scale'] == 0.
    assert r['cells']['rescued']['weight'] == .5
    assert r['cells']['broken']['weight'] == .5


def test_questions_are_equally_weighted():
    x = np.arange(16.)[None]
    z = x.copy()
    z[0, 8:] *= -1
    pairs = np.array([[3, 0], [3, 1], [3, 2], [8, 11]])
    stats = attribute(x, z, pairs)
    assert stats['cells']['rescued']['weight'] == .5
    with pytest.raises(ValueError):
        attribute(x, z * 0., pairs)
    with pytest.raises(ValueError):
        attribute(x, z, np.array([[0, 8]]))


def test_reference_detects_mutation():
    y = np.array([[2, 1, 3, 3, 3, 0, 1, 0], [1, 3, 0, 2, 3, 2, 2, 0]])
    p = np.array([[0, 1], [8, 10], [9, 11]])
    x = np.random.default_rng(140).integers(0, 4, size=(5, len(ARMS), 16)).astype(float)
    baseline = measure(y, p, x)
    verify(y, p, x, baseline)
    baseline['arms']['source']['ndcg'] = -1.
    with pytest.raises(ValueError):
        verify(y, p, x, baseline)
