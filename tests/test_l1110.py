"""Test fold-local signed response algebra."""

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
from l1110_responsemap import actions, alignment, choose, contract, pool, responses, ridge


def test_peak_mix_preserves_repeated_owners():
    out = pool(np.eye(2), np.array([[0, 0, 1]]), np.array([[.5, 2.5, 4.]]))
    np.testing.assert_allclose(out, [[.6, .8]])


def test_flip_removes_label_but_not_pressure():
    pairs = np.array([[0, 1], [1, 2]])
    inputs = (np.array([.5, -.3, .1]), np.ones(3, int), np.arange(3),
              csr_matrix(np.eye(3)), np.array([1, 4]), 2.)
    y, b = list(responses(pairs, *inputs))
    flip, reverse = list(responses(pairs[:, ::-1], *inputs))
    np.testing.assert_allclose(b.toarray(), reverse.toarray(), atol=1.e-14)
    np.testing.assert_allclose((y + flip).toarray(), 2 * b.toarray(), atol=1.e-14)
    np.testing.assert_allclose((y - b).toarray(), [[.125, 0., -.125], [0., 0., 0.]], atol=1.e-14)


def test_factored_equals_primal_and_permutation():
    rng = np.random.default_rng(33)
    x, test = rng.normal(size=(11, 6)), rng.normal(size=(4, 6))
    y = rng.normal(size=(11, 17))
    slots = rng.integers(17, size=(4, 3))
    perm = rng.permutation(11)
    pred = contract(ridge(x, test), csr_matrix(y), slots, perm)
    c = x - x.mean(0)
    for a, target in [(0, y), (2, y[np.argsort(perm)])]:
        beta = np.linalg.solve(c.T @ c + np.eye(6), c.T @ (target - target.mean(0)))
        p = (test - x.mean(0)) @ beta + target.mean(0)
        np.testing.assert_allclose(pred[a], np.take_along_axis(p, slots, axis=1))
    np.testing.assert_allclose(pred[1], y.mean(0)[slots])


def test_legal_abstention_and_fixed_exit():
    df = np.array([5, 3, 4, 6, 0])
    extra = np.array([1, 2, 3, 4])
    mat = np.array([[1., 1., 2., 3., 4.]] * 4)
    u, v, g = actions(mat, np.ones(1), np.ones(4), df, np.array([0]), extra)
    assert v.tolist() == [0, 1]
    picks = choose(u, v, g, df, extra)
    assert picks['learned'] == [(0, 1)] and picks['neighbor'] == [(0, 0)]
    assert not any(choose(u, v, -g, df, extra).values())
    assert alignment(g, np.array([-1., 1.]), u)[0, 0] == pytest.approx(1.)
    assert not alignment(g[:, :0], np.array([]), u[:0]).any()
