"""Peer attenuation checks."""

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

from l147_contrast import choose, edits, quantize


def test_reciprocal_difference_and_mass():
    q = csr_matrix([[1., 10., 0.], [2., 1., 3.]])
    x = edits(q, np.array([1, 0]))
    a = x['learned'].toarray()
    np.testing.assert_allclose(a[0] - a[1], (q[0] - q[1]).toarray()[0])
    np.testing.assert_allclose(a.sum(1), np.asarray(x['mass'].sum(1)).ravel())
    assert quantize(x['learned']).nnz == q.nnz
    assert x['signed'].min() < 0.


def test_distinct_banks():
    q = csr_matrix([[1., 1.], [1., 1.], [0., 1.], [1., 0.]])
    block = np.array([0, 0, 1, 1])
    p = choose(q, np.array([[0, 1], [2, 3]]), block)
    assert (p['learned'] == [1, 0, 3, 2]).all()
    assert (block[p['outside']] != block).all()
    assert (p['exclude'] != p['learned']).all()


def test_empty_lexical_channel():
    q = csr_matrix([[1.], [0.]])
    assert np.array_equal(edits(q, [1, 0])['mass'].toarray(), q.toarray())
