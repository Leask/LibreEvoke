"""Check strict ties, compensating flips and immutable postings."""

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

from l1152_pairedzero import changes, restore, verify


def test_aggregate_hides_two_changes():
    before = np.array([1., 0., 0., 1.])
    x = changes(before, -before, np.arange(4).reshape(2, 2))
    assert x['changed'] == 2 and x['gain'] == x['drop'] == 1
    assert x['losses_added'] == x['losses_removed'] == 1
    verify(x, dict(n=2, arms={k: [[1], [0]] for k in ('live', 'soft')}))


def test_tie_and_dual():
    ix = np.arange(8).reshape(2, 4)
    a = np.array([1., 0., 0., 0., 1., 0., 0., 1.])
    b = np.array([1., 0., 1., 0., 0., 1., 0., 1.])
    p = changes(a, b, ix)
    assert p['gain'] == p['losses_added'] == 1 and p['drop'] == 0
    assert p['signs'][1][2] == 1
    verify(p, dict(n=2, arms=dict(soft=[[0], [0]], live=[[1], [0]])))


def test_reject_substituted_zero():
    q = sparse.eye(2, format='csr')
    ids = np.arange(2)
    data = dict(col=q.indices, ptr=q.indptr, ids=ids, values=np.ones(2))
    assert np.array_equal(restore(data, q, ids).indices, q.indices)
    data['col'] = ids[::-1]
    with pytest.raises(ValueError):
        restore(data, q, ids)
