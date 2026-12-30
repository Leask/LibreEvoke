"""Spare range checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l170_slack import adjust, wind


def test_saturated_missing_and_singleton():
    d = csr_matrix(np.ones((1, 6)))
    band = np.array([0, 0, 0, 1, 2, 3])
    c = np.ones(9)
    c[1:3] = [.5, 1.5]
    pos = np.array([0, 1, -1, 0, 0, 1])
    t = np.array([1., -1.])
    a, counts = adjust(d, band, c, pos, t)
    np.testing.assert_allclose(a.data, [1.25, .75, 1., .5, 1.5, 1.])
    assert counts == [3, 2, 2]


def test_document_and_role_isolation():
    d = csr_matrix(np.array([[1., 1.], [1., 2.]]))
    band = np.array([0, 1, 0, 1])
    c = np.ones(9)
    c[1] = .75
    pos = np.arange(4)
    t = np.array([1., -1., -1., 1.])
    a, _ = adjust(d, band, c, pos, t)
    b, _ = adjust(d, band, c, pos, t, False)
    np.testing.assert_allclose(a.data, [1., .75, 1., 1.5])
    assert not np.allclose(a.data, b.data)
    np.testing.assert_allclose(a.sum(1), b.sum(1), atol=.001)


def test_shift_and_crossing():
    v = np.array([2., 1., 2., 0.])
    r = wind(v, v[::-1], np.arange(4).reshape(-1, 4))
    assert r == dict(changed=1, crossed=1)
