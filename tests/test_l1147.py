"""Check the slack Jacobian, loss and common descent geometry."""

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

from l156_response import hits
from l1124_softcells import encode
from l1147_cone import direction, encode_response, linear_map, risk, tasks, train


def test_jacobian_matches_fractional_encoding():
    x = sparse.csr_matrix([[.3, .2, .1, .2], [.5, .6, .1, 0.]])
    q = sparse.csr_matrix([[.8, .3, .2, 0.], [.1, .7, 0., .2]])
    keys = np.array([[0, 0], [0, 1], [1, 0]])
    pos = np.array([0, 1, 1, -1, 2, 3, 4])
    owner = np.array([0, 0, 1, 1, 1])
    ref = (np.full(4, .064), np.full(4, .31))
    c = np.linspace(.5, 1.5, 9)
    m, grid = linear_map(x, pos, owner, ref, c, hits(q, x, keys), keys)
    assert m.nnz > 0 and np.max(abs(m @ np.ones(5))) < 1.e-12
    assert (abs(m @ np.array([1, 1, -1, -1, -1])) < 1.e-12).all()
    for u in [np.linspace(-1., 1., 5), np.array([1., -1., 0., .7, -.7])]:
        _, mat, _ = encode(x, ref, c, pos, u, 'both')
        pred = grid + m @ u
        exact = np.asarray(q[keys[:, 0]].multiply(mat[keys[:, 1]]).sum(1)).ravel()
        assert np.allclose(pred, exact, rtol=.0005, atol=1.e-8)


def test_weakest_gradient():
    i = np.array([[0, 2], [1, 0]])
    j = np.array([[1, 3], [2, 3]])
    sample = [(i, j, np.array([[.5, .25], [.5, .75]]))]
    x = np.array([1., .8, .4, .11])
    _, g = risk(x, sample, .72)
    for k in range(4):
        step = np.eye(4)[k] * 1.e-6
        a = risk(x + step, sample, .72, False)[0]
        b = risk(x - step, sample, .72, False)[0]
        assert np.allclose(g[k], (a - b) / 2.e-6)
    _, grad = risk(np.zeros(4), sample[:1], 1.)
    assert np.allclose(grad.sum(0), 0.)


def test_unequal_links_and_folds():
    edges = np.arange(8).reshape(4, 2)
    db = dict(group=np.repeat([0, 0, 1, 2], 2), links=np.array([0, 0, 1]),
              ordinary=edges, dual=edges)
    pairs = dict(agree=(edges,))
    mask = np.ones(8, bool)
    _, _, w = tasks(db, pairs, mask)[0]
    assert np.allclose(w[:, 1], [.125, .125, .25, .5])
    mask[-1] = False
    with pytest.raises(ValueError):
        tasks(db, pairs, mask)


def test_opposing_and_duplicate_normals():
    x = np.array([[1., 0.], [2., 0.], [0., 4.]])
    step, gain = direction(x)
    assert np.allclose(step, -np.ones(2) / np.sqrt(2))
    assert gain > direction(x, True)[1]
    assert np.allclose(direction(np.vstack([x, -x]))[0], 0.)


def test_bounded_residual_and_order():
    x = torch.eye(4)
    base = np.array([1., .8, -.2, -1.])
    v = np.array([40., -40., -40., 40.])
    t = encode_response(x, base, v)
    assert np.allclose(t, [1., .6, -1., -1.])
    assert np.allclose(encode_response(x, base, v, [1, 0, 3, 2]), [1., 1., .6, -1.])
    assert np.array_equal(encode_response(x, base, v * 0.), base)


def test_updates_and_holdout_invariance():
    x = torch.eye(4)
    m = sparse.eye(4, format='csr')
    base = np.zeros(4)
    scores = np.array([0., 1., 1., 0.])
    sample = [(np.array([[0]]), np.array([[1]]), np.ones((1, 2)))]
    v, row = train(x, base, m, scores, sample, 1., False, 4)
    assert row['loss'][-1][0] < row['loss'][0][0] and row['norm'] <= .50000001
    scores[2:] = [100., -100.]
    b, _ = train(x, base, m, scores, sample, 1., False, 4)
    assert np.array_equal(v, b) and np.allclose(v[2:], 0.)
