"""Semantic response checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.optimize import check_grad
from scipy.sparse import csr_matrix

from l156_response import codes, design, encode, hits, replay, stats, targets, value_grad


def test_sparse_replay():
    q = csr_matrix([[.3, 0., .1], [.1, .4, 0.]], dtype='f')
    d = csr_matrix([[.6, .2, 0.], [0., .1, .3]], dtype='f')
    keys = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
    hit = hits(q, d, keys)
    code = codes(hit, q, d, keys[:1])
    z = design(4, hit, code)
    expected = q.astype(float) @ d.astype(float).T
    np.testing.assert_allclose(z.sum(1), expected.toarray()[tuple(keys.T)])
    _, qm = stats(q, [0])
    df, dm = stats(d, [0])
    assert df.tolist() == [1., 1., 0.]
    band = np.searchsorted([.02, .2], df, side='right')
    for k in (1, 3):
        curves = np.linspace(.5, 2., 6 * k).reshape(2, k, 3)
        left = encode(q, band, qm, curves[0])
        right = encode(d, band, dm, curves[1])
        out = (left.astype(float) @ right.astype(float).T).toarray()[tuple(keys.T)]
        np.testing.assert_array_equal(out, replay(4, hit, code, curves))


def test_gradient():
    rng = np.random.default_rng(156)
    for n in (1, 3):
        params = rng.normal(size=6 * n + 1) * .3
        args = (rng.random((6, n * 9)), rng.random(6), np.array([0, 1, 1]),
                np.array([3, 4, 0]), np.ones(3) / 3, rng.random(3), 3.)
        err = check_grad(lambda p: value_grad(p, *args)[0],
                         lambda p: value_grad(p, *args)[1], params)
        assert err < 1.e-6


def test_only_training_targets():
    db = dict(ordinary=np.array([[0, 1], [4, 5]]), dual=np.array([[0, 1, 2, 3]]),
              group=np.array([0, 0, 0, 0, 1, 1]))
    v = np.array([1., 0., 0., 1., np.nan, np.nan])
    rows, mass, goals = targets(db, db['group'] == 1, v, 15)
    assert rows.max() == 3 and mass.tolist() == [.5, .25, .25]
    assert goals['learned'][1] > .75 > goals['learned'][2]
    assert goals['smooth'][2] == pytest.approx(.75)
