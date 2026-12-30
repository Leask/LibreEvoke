"""Tests of interval mass features and conditional preference fitting."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1203_masscurve import LIMIT, design, encode, features, train


def test_ties_and_equivariance():
    w = np.array([[1., 1., 2., 4.], [3., 3., 3., 3.]])
    f = features(w)
    assert np.allclose(f[0, 0], f[0, 1])
    assert np.allclose(f[1], 0.)
    assert np.allclose(f[0, :, 0] * np.sqrt(3.), [-.75, -.75, -.25, .5])
    assert np.allclose(features(w[:, ::-1] * 3.), f[:, ::-1])
    assert np.allclose((w[:, :, None] * f).sum(1), 0.)


def test_exact_affine_log_odds_and_storage():
    w = np.arange(1., 65.)
    q = sparse.csr_matrix(np.stack([w, w[::-1]]))
    d = sparse.csr_matrix(np.stack([w ** 2, w]))
    ids = np.arange(2)
    data, t = design(q, d, ids, ids, ids[::-1])
    b = np.array([.4, -.5, .3])
    f = features(q.toarray())
    x = q.toarray() * (1. + LIMIT * (f @ b))
    m = x @ d.toarray().T
    assert np.isclose((data @ np.r_[1., b])[0] * t, m.trace() - m[:, ::-1].trace())
    assert np.array_equal(encode(q, f, b).toarray(), x.astype('e'))
    assert np.array_equal(encode(q, f, b * 0.).data, q.data)


def test_direction_and_projection():
    data = np.array([[0., 1., 0., 0.], [0., 1., 0., 0.]])
    b, r = train(data, np.ones(2))
    assert r['end'] < r['start']
    assert np.allclose(b, [1., 0., 0.])
    assert np.allclose(train(data, np.zeros(2))[0], -b)
    assert np.allclose(train(data, np.full(2, .5))[0], 0.)


def test_shared_winner_is_not_a_reversal():
    q = sparse.csr_matrix(np.ones((2, 64)))
    ids = np.arange(2)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        design(q, q, ids, ids, ids)
