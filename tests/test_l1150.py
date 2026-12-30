"""Check a sign-isolated response and independent encoding."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1150_bilinear import benefit, center, choose, corners, masses, project, signed, solve


def test_projection_and_bilinear_optimum():
    rng = np.random.default_rng(1150)
    h = rng.normal(size=(6, 4)).astype('f')
    a = sparse.csr_matrix(rng.normal(size=(6, 6)))
    owner = np.repeat(np.arange(2), 3)
    w = np.array([.1, .2, .7, .3, .2, .5])
    perm = np.array([1, 2, 0, 5, 3, 4])
    plain = np.column_stack([center(x, owner, w) for x in h.T])
    alt = np.column_stack([center(x, owner, w) for x in h[perm].T])
    np.testing.assert_allclose(project(a, h, owner, w, perm), a @ alt, atol=2.e-6)
    u, v, spec = solve(a, (h, owner, w), (h, owner, w), perm)
    true = plain.T @ a @ alt
    assert spec[0] == pytest.approx(np.linalg.norm(true, 2), rel=1.e-5)
    assert u @ true @ v == pytest.approx(spec[0], rel=1.e-5)
    with pytest.raises(ValueError):
        project(a, h, owner, w, perm[::-1])


def test_missing_slot_and_actual_product():
    x = sparse.csr_matrix([[1., 2., 3.], [3., 1., 0.]])
    pos = np.array([0, 1, -1, 2, 3])
    owner = np.array([0, 0, 1, 1])
    w = masses(x, pos, owner)
    q, info = signed(x, pos, owner, w, np.array([2., -3., 1., -1.]))
    assert info['drift'] < 1.e-12 and q[0].data[2] == 3.
    keys = np.array([[0, 1], [1, 1]])
    lex = np.array([.3, .25])
    same, opposite, cross, qm, dm = corners(q, q, keys, lex)
    diff = .5 * (q[0].toarray() - q[1].toarray())
    np.testing.assert_allclose(cross, diff @ diff[1])
    np.testing.assert_allclose(.5 * (same[0] - same[1]), qm + dm)
    np.testing.assert_allclose(.5 * (opposite[0] - opposite[1]), qm - dm)


def test_target_cannot_change_sign_and_benefit():
    terms = [(np.array([[0]]), np.array([[1]]), np.ones((1, 2)))]
    held = np.array([False, False, True])
    for x in (-1.e6, 1.e6):
        a = np.array([1., 0., x])
        assert choose([a, -a], terms, 1.)[1]['selected'] == 0
        grad = benefit(a, terms, 1., held)
        np.testing.assert_allclose(grad, np.array([1., -1., 0.]) / np.sqrt(2.))
    with pytest.raises(ValueError):
        benefit(a, terms, 1., ~held)
