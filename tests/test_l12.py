"""Offline invariants; require only the optional ranking dependencies."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l12_features import evidence, judgments, zscore
from l12_rank import LOSSES, Ranker, gap, inputs, measures, objective
from l12_witness import winners


def test_first_winning_ordinal_and_atom_order():
    ids = np.array([[5, 7], [7, 2], [5, 7]])
    val = np.array([[.9, .3], [.7, .4], [.9, .6]])
    assert winners(ids, val, [2, 5, 7]).tolist() == [2, 1, 2]
    with pytest.raises(ValueError):
        winners(ids, val, [1])


def test_witness_only_separates_repeated_hits():
    docs = np.array([[1., 1.], [1., 1.], [0., 0.]])
    p, w = evidence(np.ones(2), docs, np.ones(2), np.array([1, 1]),
                    np.array([[1, 1], [1, 2], [0, 0]]))
    assert np.allclose(p[0], p[1])
    assert w[:, 12].tolist() == [1, 2, 0]
    assert w[:, 15].tolist() == [1, 2, 0]
    assert np.isfinite(w).all()


def test_no_label_or_teacher_leakage():
    d = dict(p=np.ones((2, 1)), w=np.ones((2, 1)), m=np.ones((2, 1)))
    expected = inputs(d, 'W')
    d.update(teacher=np.ones(2), y=np.zeros(2))
    assert np.array_equal(expected, inputs(d, 'W'))
    assert inputs(d, 'M')[0].tolist() == [1, 0, 1]
    assert inputs(d, 'P')[0].tolist() == [1, 0, 0]
    assert np.all(zscore(np.ones((2, 3))) == 0)


def test_missing_gold_and_id_tie():
    scores = np.zeros((2, 10))
    ids = np.array([np.arange(10)[::-1], np.arange(10)])
    queries = [dict(pos=[0, 11]), dict(pos=[10])]
    d = dict(ids=ids, **judgments(queries, list(range(12)), ids))
    v = measures(d, scores)
    assert v['r100'].tolist() == [.5, 0]
    assert v['ndcg'][0] == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert v['ndcg'][1] == 0


def test_graded_partial_does_not_count_as_exact():
    ids = np.arange(10)[None, :]
    q = [dict(grades={0: 1, 2: 0, 10: 3})]
    d = dict(ids=ids, **judgments(q, list(range(11)), ids))
    v = measures(d, -ids)
    assert v['ndcg'][0] == pytest.approx(1 / (3 + 1 / np.log2(3)))
    assert v['judged10'][0] == .2
    assert v['exact10'][0] == 0


@pytest.mark.parametrize('kind', LOSSES)
def test_identity_and_finite_loss_with_all_misses(kind):
    x = torch.randn(3, 100, 5)
    base = torch.randn(3, 100)
    model = Ranker(5)
    scores = model(x, base)
    assert torch.equal(scores, base)
    loss = objective(kind, scores, base, torch.randn_like(base), base > 100.)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_uniform_pair_mse_identity():
    s, t = torch.randn(2, 100), torch.randn(2, 100)
    loss = objective('center', s, None, t, None)
    assert torch.allclose(2 * loss, gap(s - t).square().mean())


def test_protected_ignores_teacher_reversal_of_positive():
    s = torch.zeros(1, 10)
    s[:, 0] = 1.
    y = s.bool()
    clean = objective('protected', s, s, s, y)
    assert torch.equal(clean, objective('protected', s, s, -s, y))
