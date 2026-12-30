"""Check fixed-list scoring without relevance-dependent selection."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1245_listcodes import compare, decision, evaluate, inventory, measure


def test_strict_ties_and_zero_ideal():
    s = np.array([[0., 1., 0.], [0., 0., 1.]])
    hits, changed, acc, metric = compare(s, np.array([1., 0.]))
    assert hits.tolist() == [0, 1, 0]
    assert changed.tolist() == [1, 1]
    assert acc.tolist() == [0., 1., 0.]
    np.testing.assert_allclose(metric, [1., 1., 1. / np.log2(3.)])
    _, _, acc, metric = compare(s, np.zeros(2))
    assert (acc == -1).all() and (metric == -1).all()


def test_changes_across_halves_can_be_invisible_within_both():
    m = measure(np.array([[0, 2, -1], [1, 1, 1], [0, 0, 0], [1, 1, 1]]), np.array([1, 0, 1, 0]))
    assert m['delta'].tolist() == [[2, 2], [0, 0], [0, 0]]


def test_sparse_grid_and_budget():
    ids = np.arange(64, dtype=np.int32)[None, :]
    w = np.linspace(.3, .7, 64).astype('e').astype('f')[None, :]
    batch = dict(qi=ids, qw=w, di=ids[:, :8].T.copy(), dw=np.ones((8, 1), dtype='f'),
                 length=np.array([8]), grade=np.arange(8) % 4)
    batch.update(evaluate(batch))
    assert inventory(batch)['n'] == 1
    assert np.array_equal(batch['scores'][:, 0], w.ravel()[:8])
    assert np.array_equal(batch['scores'][:, 1:].mean(1), w.ravel()[:8])
    batch['qi'][0, 0] = -1
    with pytest.raises(ValueError):
        evaluate(batch)


def test_no_pooled_promotion():
    def make(n):
        return dict(base=dict(both=n), reflect=dict(both=n, full=2 * n))

    assert decision(dict(a=make(63), b=make(99))) == dict(split=[], full=False)
    assert decision(dict(a=make(64), b=make(65))) == dict(split=['base', 'reflect'], full=True)
