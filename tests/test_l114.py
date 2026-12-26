"""L1.14: leakage, mass conservation, null controls and stopping rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('safetensors')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l114_audit import factor
from l114_compare import by_strength
from l114_complete import exclude, folds_for
from l114_model import balance, corpus, groups, learn, relative
from l114_score import aggregate, allocate, by_source, decisions, js, normalize, top
from l114_stability import recurrence
from l114_train import atom_mean, split


def test_component_balance_and_folds():
    q = dict(ids=np.arange(6), g=np.array([1, 1, 4, 3]), row=np.array([0, 1, 1, 0, 2, 3, 4, 5]))
    group, fold = groups(q)
    assert len(np.unique(fold)) == 3
    assert np.all(fold[::2] == fold[1::2])
    w = balance(group, np.array([1, 1, 0, 1, 0, 0]))
    np.testing.assert_allclose(w, [.25, .25, 0, .5, 0, 0])
    q['row'][-1] = 0
    with pytest.raises(ValueError):
        groups(q)


def test_excluded_bucket():
    fit = dict(ids=np.arange(2), row=np.arange(2), e=np.array([[0, 1, 4, 5]]))
    pairs = np.array([[0, 0, 1], [1, 0, 1], [0, 2, 3], [1, 2, 3], [0, 4, 5], [1, 3, 5]])
    which, use, ok = split(fit, {'pairs': pairs}, np.repeat(np.arange(3), 2), 2)
    assert which.all() and ok.all()
    np.testing.assert_array_equal(use, [1, 1, 1, 1, 0, 0])


def test_corpus_and_prior_exclude_held_out():
    from scipy.sparse import csr_matrix

    ids = np.array([[0, 1], [0, 1]])
    f = dict(atoms=ids, strength=np.ones((2, 2)))
    d = csr_matrix([[0, 2], [0, 0], [500, 500]])
    _, sd = corpus(f, d, np.array([True, True, False]))
    np.testing.assert_allclose(sd, ids)
    p = atom_mean(ids, np.array([[0., 1.], [9., 0.]]), np.array([True, False]))
    np.testing.assert_allclose(p, [2.5 / 6, 3.5 / 6])


def test_no_labels_in_inference():
    torch.set_num_threads(1)
    x = torch.linspace(0., 1., 32).reshape(4, 4, 2)
    y = np.eye(4)
    group = np.arange(4)
    train = group < 2
    a = learn(x, y, group, train, ~train, True, 1, steps=3)[0]
    y[~train] *= -9.
    b = learn(x, y, group, train, ~train, True, 1, steps=3)[0]
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    group[-1] = 0
    with pytest.raises(ValueError):
        learn(x, y, group, train, ~train, False, 1, steps=1)


def test_tie_credit_and_js():
    target = np.eye(4)
    p = normalize(np.zeros_like(target))
    np.testing.assert_allclose(top(target, p, k=2), .5)
    np.testing.assert_allclose(top(target, target, k=1), 1.)
    np.testing.assert_allclose(js(target, target), 0.)
    np.testing.assert_allclose(js(target, p), js(p, target))


def test_allocation_and_saturation():
    sign = np.array([[1, -1, 0], [1, -1, 1], [0, 0, 0]])
    w = np.array([[.1, .9, 1.], [1., 10., 1.], [0., 1., 0.]])
    u = allocate(w, sign, np.array([.5, .5, 0.]))
    np.testing.assert_allclose(u, [[.25, -.25, 0.], [.125, -.25, .125], [0., 0., 0.]])
    with pytest.raises(ValueError):
        allocate(w, sign, np.array([.6, .3, 0.]))


def test_round_trip():
    u = np.random.default_rng(4).normal(size=(64, 64)).clip(-.25, .25)
    u[0] = 0.
    p = normalize(abs(u))
    rebuilt = allocate(p, np.sign(u), abs(u).sum(1))
    np.testing.assert_allclose(rebuilt, u)


def test_source_preservation():
    source = np.array([[1, 2, 1, 2], [1, 1, 1, 1]])
    w = np.array([[3., 5., 9., 1.], [2., 3., 4., 5.]])
    uniform, equal, shuffled = by_source(source, w, 2)
    np.testing.assert_allclose(equal[0], [6., 3., 6., 3.])
    np.testing.assert_allclose(uniform[1], .25)
    for s in (1, 2):
        np.testing.assert_array_equal(np.sort(shuffled[source == s]), np.sort(w[source == s]))
    x = relative(dict(origins=source, strength=w))
    np.testing.assert_allclose(np.exp(x[:, :, 2]), 1. / uniform)


def test_macro_not_observation_weighted():
    rows = dict(group=np.array([1, 1, 2]), q=np.arange(3), split=np.arange(3),
                a=np.array([.3, .3, .1]), b=np.array([.1, .1, .2]))
    out = aggregate(rows, [('a', 'b')], np.arange(3))
    assert out['comparisons']['a:b']['mean'] == pytest.approx(.05)


def test_no_promotion_from_share_only():
    good = dict(mean=.1, ci=[.05, .15])
    shares = {k: good for k in ('top_G:top_strength', 'top_G:top_prior',
                                'top_G:top_shuffle', 'js_strength:js_G')}
    rank = {k: dict(mean=0., ci=[-.01, .01]) for k in
            ('student_G:base', 'student_G:direct', 'student_G:student_strength')}
    checks = decisions(dict(shares=dict(comparisons=shares), rank=dict(comparisons=rank, repeats=[])))
    assert checks['top'] and not checks['gain'] and not checks['controls']


def test_direction_and_scale():
    q = np.array([[.1, .2, .3], [.1, .5, .9]])
    u = np.array([[.12, -.25, .01], [.1, .1, .1]])
    scale, direction = factor(q, u)
    np.testing.assert_allclose(scale * direction / q, q * (1. + u))
    np.testing.assert_allclose((q * direction).sum(1), (q * q).sum(1))
    np.testing.assert_allclose(direction[1], q[1])


def test_complete_excludes_held_queries_and_sibling_products():
    fit = dict(row=np.arange(4), ids=np.arange(4), e=np.array([[0, 1, 1, 2], [2, 3, 3, 4]]))
    db = dict(pairs=np.array([[0, 3, 4], [1, 3, 4], [2, 0, 4], [3, 3, 4]]),
              family=np.array([1, 1, 2, 3, 4]))
    use, train = exclude(fit, db, np.array([1, 1, 0, 0], bool))
    np.testing.assert_array_equal(use, [0, 0, 0, 1])
    np.testing.assert_array_equal(train, [0, 0, 0, 1])
    folds = folds_for(np.repeat(np.arange(10), 2), 11440)
    assert (folds[::2] == folds[1::2]).all() and len(np.unique(folds)) == 5


def test_histogram_control():
    q = np.array([[1., 2., 1.], [4., 5., 1.]])
    p = np.array([[.5, .3, .2], [.7, .1, .2]])
    out = by_strength(p, q)
    np.testing.assert_allclose(out, [[.25, .5, .25], [.2, .7, .1]])
    np.testing.assert_allclose(out.sum(1), 1.)


def test_recurrence_counts_items_not_observations():
    base = np.array([[True, False, False]] * 2)
    new = np.array([[False, True, False], [False, False, False]])
    assert recurrence(base, new) == dict(rescued=[1, 1, 0], damaged=[0, 0, 1])
    base[0, 0] = False
    with pytest.raises(ValueError):
        recurrence(base, new)
