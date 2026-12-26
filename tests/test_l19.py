"""L1.9: strictly independent encoding, FIT margins and catalog scoring."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l19_bounds import radii
from l19_budget import hybrid, transplant
from l19_context import WIDTH, group_features, neighborhood
from l19_eval import DISCOUNT, assess, rank, same, top
from l19_head import adjust, emit, network, supports, truncate
from l19_review import analyze
from l19_train import folds, objective, residual, risk


def test_origin_and_neighbors():
    x = sparse.csr_matrix(([.2, .2], ([0, 1], [8, 8])), shape=(2, WIDTH))
    owners = np.array([0, 0, 0, 1])
    values = np.array([[3.], [2.], [3.], [9.]])
    ids = np.full((4, 1), 8)
    pos, features = group_features(x, owners, values, ids)
    np.testing.assert_array_equal(pos, [0, 3])
    np.testing.assert_allclose(features[:, 0], [.375, 1.])
    z = neighborhood(np.array([[1.], [2.], [4.], [50.]]), owners)
    np.testing.assert_allclose(z[:, 1], [4., 3., -2.5, 0.])


def test_independent_support_and_rounding():
    base = sparse.csr_matrix([[.24, 0., 1.], [0., .7, .9]], dtype='f')
    store = base, np.arange(4), np.zeros((4, 4), 'f'), np.zeros((4, 96), 'f')
    model = network()
    native = emit(store, 'query', {'R-1': model}, 'cpu')['R-1']
    assert same(base, native)
    np.testing.assert_array_equal(native.data, base.data.astype('e'))
    with torch.no_grad():
        model[-1].weight.fill_(1.)
    v = torch.randn(12, 102)
    changed = v.clone()
    changed[0, :96] += 3.
    ratios = adjust(model, v, 'R')
    assert bool(((ratios >= .75) & (ratios <= 1.25)).all())
    torch.testing.assert_close(adjust(model, v, 'A'), adjust(model, changed, 'A'))
    torch.testing.assert_close(ratios[1:], adjust(model, changed, 'R')[1:])


def test_overlap_edges_and_empty_pair():
    q = sparse.csr_matrix([[.25, .33, 0], [0, 0, .25]], dtype='f')
    d = sparse.csr_matrix([[0, 0, .8], [.33, .8, .1]], dtype='f')
    left, right, ptr = supports(q, d, np.array([[0, 1], [0, 1]]))
    np.testing.assert_array_equal(ptr, [0, 0, 2, 3, 4])
    np.testing.assert_array_equal(left, [0, 1, 2, 2])
    np.testing.assert_array_equal(right, [1, 2, 0, 3])


def test_no_own_fold_teacher_in_prediction():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(20, 5, 4))
    y = rng.normal(size=(20, 5))
    held = folds(20)[0]
    moved = y.copy()
    moved[held] *= -1.
    before = residual(x, y)
    after = residual(x, moved)
    t = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)
    np.testing.assert_allclose((before - after)[held], 2. * t[held])


def test_mask_and_center():
    y = np.array([[1., 0., 999.], [3., -1., 0.]])
    mask = np.array([[1, 1, 0], [1, 0, 0]], bool)
    t = tuple(torch.tensor(v) for v in objective(y, mask))
    assert risk(torch.zeros_like(t[0]), t).item() == pytest.approx(1.)
    moved = torch.tensor([[5., 3., -71.], [3., 9., 9.]])
    assert risk(moved, t).item() == pytest.approx(0.)


def test_catalog_retrieval_without_shortlist():
    q = sparse.csr_matrix([[1.]])
    d = sparse.csr_matrix(np.ones((110, 1)))
    bm25 = np.zeros((1, 110))
    bm25[0, -1] = 5.
    raw, hybrid = rank(q, d, bm25)
    np.testing.assert_array_equal(raw[0], np.arange(100))
    assert hybrid[0, 0] == 109
    assert top(np.array([[.5, .7, .7]]), 1)[0, 0] == 1
    result = assess(hybrid, [{109: 1., 50: 1.}], np.array([DISCOUNT[:2].sum()]))
    np.testing.assert_allclose(result[0], [1. / DISCOUNT[:2].sum(), 1., .5, .1])
    cut = truncate(sparse.csr_matrix([np.arange(1., 60.)]))
    np.testing.assert_array_equal(cut.indices, np.arange(27, 59))


def test_teacher_is_observer_and_ties_ignored():
    b = np.array([[0., 1.], [1., 0.], [0., 0.], [1., 0.]])
    t = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    y = np.array([[1., 0.]] * 4)
    mask = np.ones_like(y, bool)
    mask[-1, 0] = False
    result = analyze(b, t, t, y, mask)
    assert result == dict(good_teacher=1, bad_teacher=1, fixed=1,
                          broken=1, net=1, correct=2, total=3)


def test_weights_and_selection_can_be_crossed():
    first = sparse.csr_matrix([[1., .2, 0., .3]])
    chosen = sparse.csr_matrix([[0., .8, 0., .7]])
    mixed = transplant(first, chosen)
    np.testing.assert_allclose(mixed.toarray(), [[0., .2, 0., .3]])
    d = sparse.csr_matrix(np.ones((110, 4)))
    lex = np.zeros((1, 110))
    lex[0, -1] = 1.
    np.testing.assert_array_equal(hybrid(mixed, d, lex), rank(mixed, d, lex)[1])


def test_individual_margin_bounds():
    q = sparse.csr_matrix([[1., 1.], [1., 1.]])
    pos = sparse.csr_matrix([[1., 1.], [2., 1.]])
    neg = sparse.csr_matrix([[1., 1.], [1., 3.]])
    doc, query = radii(q, pos, neg, np.array([1., 1.]))
    np.testing.assert_allclose(doc, [.25, 1. / 7.])
    assert np.isinf(query[0])
    assert query[1] == pytest.approx(1. / 3.)
