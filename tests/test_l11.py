"""Deterministic, model-free regression checks for the L1.1 experiment."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l11_metrics import cut, interval, lexical, macro, metrics, top, work
from l11_panel import audit
from l11_parliament import pair


def test_ties_and_multilabel():
    scores = np.zeros((1, 120))
    gold = scores.astype(bool)
    gold[0, [0, 2, 119]] = True
    assert top(scores)[0].tolist() == list(range(100))
    result = metrics(scores, gold, top(scores, 10))
    assert result['ndcg'][0] == pytest.approx(1.5 / (1.5 + 1 / np.log2(3)))
    assert result['r10'][0] == pytest.approx(2 / 3)
    assert result['r100'][0] == pytest.approx(2 / 3)
    assert result['overlap'][0] == 1.


def test_paired_equal_domain_weight():
    labels = np.array(['a', 'a', 'b'])
    scores = np.array([.5, .5, -.5])
    assert macro(scores, labels) == 0.
    assert interval(scores, labels) == [0., 0.]


def test_postings():
    words = [{'text': t} for t in ('red red blue', 'blue', 'blue green')]
    q, d = lexical([{'text': 'red red blue'}, {'text': 'unseen'}], words)
    assert work(q, d).tolist() == [4, 0]
    assert (q @ d.T).toarray()[0].argmax() == 0
    x = sparse.csr_matrix([[1., 0., 1., 2.]])
    assert cut(x, 2).indices.tolist() == [0, 3]
    assert x.nnz == 3


def test_panel_cross_split():
    panel = dict(query=[dict(id=43, text='test', split='fit', pos=[0])],
                 document=[dict(id=1, text='a', split='tune')])
    with pytest.raises(ValueError, match='cross-split'):
        audit(panel)


def test_transfer_source():
    row = dict(questionText='What is the policy on the trade agreement with other countries today?',
               answerText='word ' * 40, dateTabled='2026-12-11', dateAnswered='2026-12-16', id=4)
    assert pair(row)['id'] == 4
    assert pair(dict(row, dateTabled='2026-12-08')) is None
    assert pair(dict(row, groupedQuestions=[42])) is None
    assert pair(dict(row, answerText='I refer the hon. Member ' + 'word ' * 40)) is None


def test_multipositive_negative_kl():
    torch = pytest.importorskip('torch')
    from l11_models import objective
    positive = torch.tensor([[True, True, False, False]])
    labels = torch.tensor([[1., 3., 2., 0.]], requires_grad=True)
    equal = objective(labels, labels.detach(), positive, 'separate')
    assert equal.item() == pytest.approx(objective(labels, None, positive, 'labels').item())
    # Swapping teacher-positive logits changes neither mass nor negative ordering.
    swapped = objective(labels, labels.detach()[:, [1, 0, 2, 3]], positive, 'separate')
    assert swapped.item() == pytest.approx(equal.item())
    reverse = objective(labels, labels.detach()[:, [0, 1, 3, 2]], positive, 'separate')
    assert reverse.item() > equal.item()
    reverse.backward()
    assert torch.isfinite(labels.grad).all()


def test_query_adapter_identity_and_budget():
    pytest.importorskip('torch')
    from l11_evaluate import budget, impact, select
    from l11_models import Impact
    q = sparse.csr_matrix([[5., 3., 2.], [0., 1., 0.]], dtype='f')
    d = sparse.csr_matrix([[1., 1., 0.], [1., 0., 1.]], dtype='f')
    assert (impact(Impact(), q, d) != q).nnz == 0
    pruned = budget(q, d)
    assert np.all(work(pruned, d) <= work(q, d))
    assert np.all(pruned.getnnz(axis=1) >= 1)
    stats = dict(slideon=dict(work=100, ndcg=.7, size=50, r100=.94))
    stats['impact-lossy'] = dict(work=40, ndcg=.8, size=50, r100=.9)
    stats['impact-cheap'] = dict(work=70, ndcg=.69, size=50, r100=.94)
    assert select(stats, 'impact-', 'slideon', False) == 'slideon'
    assert select(stats, 'impact-', 'slideon', True) == 'impact-cheap'


def test_sae_support():
    torch = pytest.importorskip('torch')
    from l11_models import TopK
    torch.manual_seed(3)
    model = TopK(torch.zeros(16))
    x = torch.randn(8, 16)
    code = model(x, 32)
    assert (code.count_nonzero(1) == 32).all()
    assert torch.allclose(code.norm(dim=1), torch.ones(8))
    model.reconstruction(x, 64).backward()
    assert torch.isfinite(model.atoms.grad).all()


def test_cascade_cannot_recover_outside_labels():
    pytest.importorskip('torch')
    from l11_cascade import cascade
    first = np.arange(120, dtype='f')[None, :]
    second = -first
    gold = np.zeros((1, 120), dtype=bool)
    gold[0, [0, 20]] = True
    result = cascade(first, second, gold, top(second, 10))
    assert result['r100'][0] == .5
    assert result['ndcg'][0] == result['ceiling'][0] < 1.


def test_recheck_matches_posting_dot_product():
    pytest.importorskip('torch')
    from l11_replay import recheck
    docs = sparse.csr_matrix([[1., 0.], [1., 2.], [2., 1.], [4., 4.]])
    q = sparse.csr_matrix([[1., 1.]])
    ids = np.array([2, 0, 1])
    ordered, scores, count = recheck(docs, q, ids)
    assert scores.tolist() == [3., 1., 3.]
    assert ordered.tolist() == [1, 2, 0]
    assert count == 5


def test_budget_discounts_common_constant_features():
    pytest.importorskip('torch')
    from l11_evaluate import budget
    d = sparse.csr_matrix([[8., 0.], [8., 1.], [8., 0.]])
    q = sparse.csr_matrix([[2., 1.]])
    assert budget(q, d, variance=True).indices.tolist() == [1]
