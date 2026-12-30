"""Check cross-bank question, pair and ranking bookkeeping."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1139_reciprocal import ARMS, inspect, measure, ndcg, panels


def fixture():
    labels = np.array([[3, 2, 1, 0, 1, 1, 1, 1], [2, 3, 3, 3, 0, 3, 3, 3],
                       [0, 0, 0, 0, 0, 0, 0, 3], [2] * 8])
    edges = np.array([[0, 1], [2, 3]])
    return labels, edges


def test_exhaustion():
    y, pairs = fixture()
    blocks = panels(y, pairs)
    for q, name in enumerate(['selected', 'unused', 'single']):
        assert (blocks[name] // 8 == q).all()
    assert len(blocks['matched']) == 2
    assert len(blocks['single']) == 7
    assert sum(map(len, blocks.values())) - 2 == (y[:, :, None] > y[:, None, :]).sum()


def test_guard_pair_ownership():
    y, pairs = fixture()
    for bad in [pairs[:, ::-1], pairs[:1], np.array([[0, 1], [2, 9]]), np.array([[0, 1], [0, 2]])]:
        with pytest.raises(ValueError):
            panels(y, bad)


def test_ties_and_order():
    y, pairs = fixture()
    assert np.allclose(ndcg(y[:1], y[None, :1].astype(float)), 1.)
    assert np.max(ndcg(y[2:3], np.zeros((2, 1, 8)))) == 0.
    s = np.zeros((5, len(ARMS), y.size))
    a = inspect(y, pairs, s)
    assert not a['passed']
    assert a['panels']['matched']['arms']['soft']['accuracy'] == 0.
    s[:, ARMS.index('guard_source')] = y.ravel()
    assert inspect(y, pairs, s)['passed']


def test_fold_then_query_not_score_average():
    y, _ = fixture()
    pairs = np.array([[0, 1], [0, 2], [15, 12]])
    s = np.zeros((2, len(ARMS), y.size))
    j = ARMS.index('source')
    s[0, j, 0] = 10.
    s[1, j, 0] = -1.
    r = measure(y, pairs, s)['arms']['source']
    assert r['accuracy'] == .25
    assert r['change'] == [0, 1, 1]
