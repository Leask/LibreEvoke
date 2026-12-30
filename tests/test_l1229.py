"""Test paired contrast fitting and assignment."""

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

from l1229_contrastmap import assign_one, normalize, ridge


def test_regularized_contrast_and_exchange():
    rng = np.random.default_rng(17)
    x, y = (normalize(sparse.csr_matrix(rng.normal(size=(12, 5)))) for _ in range(2))
    inv, diag, start, end = ridge(x, y)
    a, b = x.toarray(), y.toarray()
    solution = np.linalg.solve(a.T @ a + np.eye(5), a.T @ b)
    assert np.allclose(a.T @ inv @ b, solution)
    assert np.isclose(end, np.sum((a @ solution - b) ** 2) + np.sum(solution ** 2))
    assert np.isclose(start, 12.)
    assert np.allclose(diag, (a * b).sum(0) / (1. + (a * a).sum(0)))
    sign = np.ones((12, 1))
    sign[::3] *= -1.
    reflected = ridge(sparse.csr_matrix(sign * a), sparse.csr_matrix(sign * b))
    assert np.allclose((sign * a).T @ reflected[0] @ (sign * b), solution)
    assert np.allclose(diag, reflected[1])


def test_identical_queries_have_no_direction():
    x = normalize(sparse.csr_matrix(np.zeros((4, 3))))
    inv, diag, start, end = ridge(x, sparse.csr_matrix(np.ones((4, 3))))
    assert start == end and not diag.any()
    assert np.array_equal(inv, np.eye(4))


def test_new_destination_requires_new_slot():
    w = np.ones(4)
    prior = np.array([.125, -.125, 0., 0.])
    score = np.array([0., 1., 2., -1.])
    local = assign_one(prior, score, w, True)
    full = assign_one(prior, score, w, False)
    assert local @ score == .125
    assert full @ score == .375 and full[2] > 0. and full[3] < 0.


def test_tied_direction_prefers_original_multiset():
    step = np.array([.25, -.125, -.125, 0.])
    row = assign_one(step, np.zeros(4), np.ones(4), False)
    assert np.array_equal(np.sort(step), np.sort(row))
