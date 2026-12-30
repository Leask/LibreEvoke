"""Repeated-hit covariance and crossed head accounting."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l190_dependence import audit, cross, factors, predict


def test_repeated_hits():
    y = np.array([[.5, .5, .5], [.5, .5, 0.]])
    v = factors(y, np.full(2, .5), np.full(2, .5))
    np.testing.assert_allclose(v[:, :3], 0.)
    np.testing.assert_allclose(v[:, 3], [.25, -.25])
    with pytest.raises(ValueError, match='Joint bounds'):
        factors(y + [0., 0., .1], v[:, 0], v[:, 1])


def test_cross_symmetry_and_conditioning():
    y = np.array([[.5, .5, .5], [1., 0., 0.]])
    w, group = np.ones(2), np.array([0, 1])
    x = [np.array([.2, .7]), np.array([.3, .6])]
    z = [np.array([.6, .1]), np.array([.3, .2])]
    a = cross(y[:, 2], w, group, x, z)
    b = cross(y[:, 2], w, group, z, x)
    np.testing.assert_allclose(a['component'][0], b['component'][1])
    scores = [dict(base=v[0], learned=v[1], column=v[0]) for v in (x, z)]
    info = audit(y, w, group, scores)['given']
    assert info['query']['learned']['pooled'][2] == pytest.approx(1.)
    assert info['document']['learned']['pooled'][2] == pytest.approx(1. / 3.)


def test_saved_scale():
    x = np.array([[2., 1.]])
    meta = dict(location=[1., 1.], scale=[2., 1.], coef=[2., 10., -1.])
    np.testing.assert_allclose(predict(x, meta), .5)
    np.testing.assert_allclose(predict(x, dict(mean=.2)), .2)
