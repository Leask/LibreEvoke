"""Query deletion checks."""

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

from l162_prune import changes, choose, contribution, learn, prune, weak


def test_observed_flip_count():
    db = dict(ordinary=np.array([[0, 1], [2, 3]]), dual=np.array([[0, 1, 2, 3]]))
    base = np.array([1., 0., 0., 1.])
    contribution = np.zeros((4, 16))
    contribution[0, 0] = 1.
    contribution[3, 1] = 2.
    y, counts = changes(db, np.array([0, 0, 1, 1]), 2, base, contribution, np.zeros(4, bool))
    assert counts == dict(dual=2, ordinary=2)
    assert y[0, 0] == -1 and y[1, 1] == 1


def test_budget_and_immutability():
    cost = np.array([[10, 10, 10] + [0] * 13])
    choice, n = choose(cost, dict(uniform=None, learned=-cost), 4)
    assert n.tolist() == [1]
    q = csr_matrix(np.arange(1., 65.).reshape(1, 64))
    for v in choice.values():
        x = prune(q, weak(q), v)
        assert x.nnz == 61 and 3 in x.indices and 2 not in x.indices
        assert q.nnz == 64


def test_no_held_effect_on_fit():
    r = np.random.default_rng(16)
    features = r.random((6, 16, 5))
    label = r.random((6, 16))
    ids = r.integers(0, 100, (6, 16))
    train = np.arange(6) < 4
    pred = learn(features, ids, train, label)[0]
    label[~train] = np.nan
    np.testing.assert_equal(learn(features, ids, train, label)[0], pred)


def test_sparse_gather_returns_numeric_matrix():
    d = csr_matrix([[2., 3., 0.], [4., 0., 6.]])
    rows = np.array([1, 0, 1])
    ids = np.array([[2, 1], [1, 0], [2, 0]])
    weights = np.array([[2., 1.], [3., 2.], [2., 2.]])
    actual = contribution(d, rows, ids, weights)
    np.testing.assert_equal(actual, [[12., 0.], [9., 4.], [12., 8.]])
