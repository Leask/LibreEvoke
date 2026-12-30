"""Shingle substitution checks."""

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

from l161_shingle import channel, cost, matrix, phrases, remove, train


def test_ordered_and_distinct():
    assert phrases('X x Y x y 8', 4) == [('x', 'y'), ('y', 'x'), ('y', '8')]
    vocab = {}
    a = channel(['x y z'], [8], 3, vocab)
    b = channel(['x y z'], [4], 8, vocab)
    c = channel(['x y z'], [4], 8, vocab, True)
    q, d, rev = [matrix(v, len(vocab)) for v in (a, b, c)]
    assert (q.nnz, d.nnz, rev.nnz) == (2, 1, 1)
    assert cost(q, d) == 1 and cost(q, rev) == 0


def test_removal_priority_and_scope():
    x = csr_matrix([np.arange(1., 9.)])
    df = np.array([4, 6, 100, 10, 10, 10, 10, 10])
    out = remove(x, np.array([1]), df)
    assert out[0, 1] == 0. and out[0, 2] == 3.
    assert x.nnz == 8 and out.nnz == 7


def test_positive_if_informative():
    db = dict(ordinary=np.arange(8).reshape(4, 2), group=np.arange(8) // 2)
    base = np.array([.1, .2, .2, .1, .5, .1, np.nan, np.nan])
    hits = np.tile([1., 0.], 4)
    use = db['group'] == 3
    assert train(base, hits, db, use) > 0.
    assert train(base, 1. - hits, db, use) == 0.
