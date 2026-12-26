"""Human direction, finite gradients, independent serving and panel isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l110_balance import objective, part, project, view
from l110_eval import metrics
from l110_pairs import conflict, loss, priorities
from l110_train import score
from l19_head import network


def test_priority_only_on_human_pairs():
    rng = np.random.default_rng(4)
    base = rng.normal(size=(64, 20))
    y = rng.integers(0, 3, base.shape)
    mask = rng.random(base.shape) > .2
    mask[0] = False
    teacher = rng.normal(size=base.shape)
    allowed = (y[:, :, None] > y[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    leverage = np.ones_like(allowed, float)
    w, info = priorities(base, y, mask, teacher, leverage)
    changed, _ = priorities(base, y, mask, -teacher, leverage)
    for k, weight in w.items():
        np.testing.assert_array_equal(weight > 0., allowed)
        assert weight.sum() == pytest.approx(64.)
        if k not in ('S', 'G'):
            np.testing.assert_array_equal(weight, changed[k])
    assert info['shuffled'] > 0
    assert 0. < info['variation'] < 1.
    assert not np.allclose(w['G'], w['S'])
    np.testing.assert_allclose(w['B'], w['V'])


def test_hinge_stops_and_has_bounded_gradient():
    x = torch.tensor([[1., 0.], [-2., 0.], [.125, 0.]], requires_grad=True)
    w = torch.zeros((3, 2, 2))
    w[:, 0, 1] = 1.
    loss(x, w).backward()
    torch.testing.assert_close(x.grad[:, 0], torch.tensor([0., -1., -.5]) / 3.)
    torch.testing.assert_close(x.grad[:, 0], -x.grad[:, 1])
    torch.testing.assert_close(loss(x, w), loss(x + 9., w))


def test_doc_arm_is_query_invariant():
    m = network()
    with torch.no_grad():
        m[-1].weight.fill_(.5)
    q, d = torch.randn(2, 102), torch.randn(2, 102)
    args = (d, torch.ones(2), torch.tensor([0, 1]), torch.zeros((1, 2)), {})
    torch.testing.assert_close(score(m, 'D', (q, *args)), score(m, 'D', (-q, *args)))


def test_product_conflict():
    ids = np.array([[4, 9], [9, 4]])
    w = torch.zeros((2, 2, 2))
    w[:, 0, 1] = 1.
    b = torch.zeros((2, 2))
    report = conflict(torch.ones_like(b), b, ids, w)
    assert report['independent']['risk'] < 1.e-6
    assert report['shared']['risk'] > .1


def test_strict_metrics():
    rows = [{3: 1., 0: .1}, {1: .1}]
    ids = np.array([np.arange(100), np.arange(100)])
    scores, ideal, exact = metrics(rows, ids, 1.)
    assert (ideal > 0).all() and exact[1] == 0.
    assert scores[0, 4] == pytest.approx(1. / np.log2(5.))
    assert scores[1, 1] == 1.


def test_projection_conserves_individual_mass():
    x = torch.tensor([-15., 10., 4., -.1], requires_grad=True)
    weights = torch.tensor([.12, .003, .08, .11])
    owner = torch.tensor([0, 0, 0, 1])
    ratio = project(x, weights, owner, 2, True)
    assert ratio.min() >= .75 and ratio.max() <= 1.25
    assert ratio[-1].item() == pytest.approx(1.)
    torch.testing.assert_close((weights * ratio)[:3].sum(), weights[:3].sum())
    ratio[0].backward()
    assert x.grad[3] == 0.


def test_full_row_gather(monkeypatch):
    monkeypatch.setattr('l110_balance.tensor', lambda v: torch.as_tensor(v))
    x = sparse.csr_matrix([[1., 0., 2.], [3., 1., 2.], [0., 9., 0.]], dtype='f')
    store = x, np.arange(x.nnz), np.zeros((x.nnz, 4), 'f'), np.zeros((x.nnz, 96), 'f')
    subset = view(store, 'query', np.array([2, 0, 1]))
    feat, weight, owner, n, _ = part(subset, np.array([2, 0]), np.array([0]))
    np.testing.assert_array_equal(weight, [3., 1., 2., 9.])
    np.testing.assert_array_equal(owner, [0, 0, 0, 1])
    assert n == 2 and feat.shape == (4, 102)


def test_soft_inversions_put_most_gradient_near_zero():
    s = torch.tensor([[-10., 0.], [0., 0.], [10., 0.]], requires_grad=True)
    w = torch.zeros((3, 2, 2))
    w[:, 0, 1] = 1.
    objective(s, w, 'M').backward()
    assert s.grad[1, 0] < s.grad[0, 0] < 0.
    assert s.grad[1, 0] < s.grad[2, 0] < 0.
