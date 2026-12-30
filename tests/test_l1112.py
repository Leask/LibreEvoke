"""Test off-diagonal projection and conditional directions."""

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
from l1112_crossatom import basis, operator, partial, shuffled, transfer


def test_off_diagonal_matches_explicit_product():
    rng = np.random.default_rng(991)
    u = basis(rng.normal(size=(12, 4)))
    np.testing.assert_allclose(u.mean(0), 0., atol=1.e-14)
    h = rng.normal(size=(5, 3))
    y = rng.normal(size=(3, 12))
    ids = rng.integers(12, size=(5, 7))
    pred = np.take_along_axis(h @ y, ids, axis=1)
    full, off = transfer(h, csr_matrix(y), ids, u, pred)
    proj = u @ u.T
    np.testing.assert_allclose(full, np.take_along_axis(h @ y @ proj, ids, 1))
    np.fill_diagonal(proj, 0.)
    np.testing.assert_allclose(off, np.take_along_axis(h @ y @ proj, ids, 1), atol=1.e-14)


def test_own_column_cannot_transfer_to_itself():
    u = basis(np.array([[1.], [-1.], [0.]]))
    y = csr_matrix(np.array([[3., 0., 0.], [1., 0., 0.]]))
    h = np.array([[.5, -.5]])
    arms, off = operator(h, y, np.array([[0, 1]]), u, np.array([1, 0]), np.arange(3))
    np.testing.assert_allclose(arms[0], [[2.5, -.5]])
    np.testing.assert_allclose(arms[2], [[1.5, .5]])
    np.testing.assert_allclose(arms[4], [[2.5, 0.]])
    np.testing.assert_allclose(off[0], [[0., -.5]], atol=1.e-14)
    np.testing.assert_allclose(off[2], -off[0], atol=1.e-14)


def test_training_frequency_buckets():
    df = np.arange(100, dtype=int)
    order = shuffled(df, 55)
    assert order[0] == 0
    assert set(order) == set(df)
    assert np.sum(df != order) > 50
    assert np.array_equal(np.frexp(df)[1], np.frexp(df[order])[1])


def test_remove_prior_and_exit_intercepts():
    axis = np.array([1., -1., 0., 0.])
    gold = np.array([1., 1., 1., -1.])
    u = np.array([0, 0, 1, 1])
    v = partial(np.stack([axis, gold + axis, -gold]), axis, gold + 2 * axis, u)
    np.testing.assert_allclose(v, [[0., 0.], [1., .5], [-1., -.5]], atol=1.e-14)
    assert not partial(np.empty((4, 0)), np.empty(0), np.empty(0), np.empty(0, int)).any()
