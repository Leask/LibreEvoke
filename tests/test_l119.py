"""Group exclusion, relative-direction handling and paired comparisons."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l117_null import expected
from l119_audit import classify, pivot, signal, table
from l119_residual import fit, learn, view, witnesses
from l119_score import codes, decision, opportunities, policies, rates
from l119_support import count, support, targets


def sample():
    fam = [[1, 2], [1, 3], [4, 5], [6, 7], [6, 8], [9, 9]]
    row = np.array([0, 0, 0, 1, 1, 2])
    points = np.tile([0., 1.], (6, 1))
    return dict(families=np.array(fam), row=row, x=points, gap=np.full(6, .1),
                live=np.ones(6, bool), span=np.ones(6), cap=np.ones((3, 2)),
                grid=np.full(3, .125))


def test_repeated_opponent_is_not_independent_support():
    move = np.zeros(3, int), np.ones(3, int), np.ones(3)
    balance, support, two = witnesses(sample(), np.arange(6), move)
    assert np.allclose(balance, 1.)
    assert np.allclose(support, [2., 1., 1.])
    assert two.tolist() == [True, False, False]


def test_empty_and_uninformative_are_not_negative_labels():
    data = sample()
    i = np.arange(6)
    q = np.full((3, 2), 8.)
    none = view(data, q, (i, i[:0], i))
    assert not none['active'].any()
    data['gap'][:] = 10.
    quiet = view(data, q, (i, i, i))
    assert quiet['active'].all()
    assert not quiet['valid'].any()
    assert not quiet['challenge'].any()


def test_target_and_challenge_are_relative_to_proposal():
    data = sample()
    data['x'][0] = [1., 0.]
    q = np.full((3, 2), 8.)
    d = view(data, q, (np.array([0]), np.array([1]), np.array([2])))
    assert d['y'][0] == 1. and d['challenge'][0] and d['valid'][0]
    assert not d['local'][0]


def test_duplicating_a_training_view_preserves_fit():
    x = np.array([[0., 1.], [1., 3.], [2., 1.]])
    y = np.array([0., 1., -1.])
    original = fit(x, y, np.ones(3), x)
    ix = [0, 1, 1, 2]
    assert np.allclose(fit(x[ix], y[ix], np.array([1., .5, .5, 1.]), x), original)


def test_all_views_of_held_block_are_excluded():
    rng = np.random.default_rng(12)
    block = np.arange(100) % 5
    views = [dict(x=rng.normal(size=(100, 6)), y=rng.normal(size=100),
                  valid=rng.random(100) > .2, challenge=rng.random(100) > .4)
             for _ in range(6)]

    def apply():
        return learn(views, block, np.random.default_rng(500))[0]

    before = apply()
    for v in views:
        v['y'][block == 2] += 90.
    after = apply()
    assert np.array_equal(before[:, block == 2], after[:, block == 2])
    assert not np.any(before[:, ~views[0]['challenge']])
    assert np.any(before != after)


def test_insufficient_training_does_not_override():
    v = dict(x=np.ones((10, 3)), y=np.ones(10),
             valid=np.ones(10, bool), challenge=np.ones(10, bool))
    pred, sizes = learn([v] * 6, np.arange(10) % 5, np.random.default_rng(1))
    assert np.all(sizes == 8)
    assert not pred.any()


def test_null_preserves_budget_and_accounts_for_joint_assignments():
    d = dict(mass=np.full(4, .25), active=np.ones(4, bool),
             challenge=np.array([True, True, False, False]))
    code = codes(np.ones(4), d)
    reverse = np.array([True, False, False, False])
    assert np.allclose(rates(code['matched'], reverse), .25)
    assert np.allclose(rates(code['restricted'], reverse), [.5, .5, 0., 0.])
    hits = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0], [0, 1, 0]], bool)
    values, _ = expected(hits, np.arange(4), code['restricted'], 1 + reverse)
    assert np.allclose(values, [0., 1.])


def test_one_side_and_joint_rescues_with_ordinary_tradeoff():
    hits = np.array([[0, 0, 1], [1, 1, 0], [0, 0, 1], [0, 0, 1],
                     [0, 0, 1], [1, 1, 1]], bool)
    d = dict(active=np.ones(6, bool), challenge=np.array([1, 1, 1, 1, 0, 0], bool))
    result = opportunities(hits, np.arange(6), d, np.array([0, 0, 0, -1, 0, 0]))
    assert result == dict(any_sign=3, challenge_one=1, challenge_joint=1,
                          safe=1, adverse=1)


def test_default_action_retains_a1_instead_of_freezing():
    d = dict(active=np.array([0, 1, 1, 1], bool), challenge=np.array([0, 0, 1, 1], bool),
             observed=np.array([0, 0, 1, 1]), local=np.zeros(4, bool),
             pred=np.tile([0., 0., 0., .5], (4, 1)))
    assert policies(d)['residual'].tolist() == [0, 1, 1, 2]


def test_noninferiority_not_null_significance():
    stats = dict(component=dict(ci=[.01, .02], mean=.015), linked=dict(ci=[.01, .02]),
                 outside=.01, pooled=.01)
    keys = ['original', 'matched', 'restricted', 'challenge', 'shuffle']
    dual = dict(comparisons={'residual:' + k: stats for k in keys})
    gen = dict(comparisons={'residual:original': dict(stats, linked=dict(ci=[-.01, .01]))})
    assert not decision(gen, dual, 8)['retain']
    gen['comparisons']['residual:original']['linked']['ci'][0] = -.004
    assert decision(gen, dual, 6)['advance']
    assert not decision(gen, dual, 5)['advance']


def test_partner_is_measured_under_a1_not_the_frozen_action():
    hits = np.array([[0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 0, 1],
                     [0, 1, 0], [0, 1, 1]], bool)
    _, save, harm, joint = pivot(np.arange(6), hits, np.ones(6, bool))
    assert np.array_equal(save, [0, 1, 0, 0, 0, 0])
    assert np.array_equal(harm, [0, 0, 0, 0, 1, 0])
    assert joint == 1


def test_zero_opportunity_is_not_agreement():
    evidence = dict(n=np.array([0, 2, 1, 1, 1]), u=np.array([0, 0, 1, 0, 0]),
                    v=np.array([0, 0, 0, 1, 1]))
    assert np.array_equal(classify(evidence, np.arange(5) == 4), np.arange(5))
    data = sample()
    data['gap'][:] = 2.
    move = np.zeros(3, int), np.ones(3, int), np.ones(3)
    assert np.all(signal(data, np.arange(6), move) > 0.)


def test_ordinary_missing_and_harm_are_distinct():
    value = table(np.array([0, 1]), np.array([0, 1]), np.ones(2), np.zeros(2))
    assert np.array_equal(value[:, 5:7], [[1, 0], [0, 1]])
    assert np.array_equal(value[:, -1], [1, 0])


def test_direct_label_requires_correct_partner_and_sensitive_sign():
    f = dict(q=np.ones((2, 2)), row=np.arange(2), x=np.array([[0., .1], [.2, .1]]),
             alpha=1., lex=np.array([[-.1, 0.]]))
    move = np.zeros(2, int), np.ones(2, int), np.full(2, .25)
    y = support(f, np.array([0]), move, np.ones(2, bool))
    assert y.tolist() == [1, 0]
    f['lex'][0, 1] = -1.
    assert not support(f, np.array([0]), move, np.ones(2, bool)).any()


def test_duplicate_targets_and_linked_exclusion():
    labels = np.array([[1, -1, 1, 0]])
    linked = np.array([0, 0, 1, 2])
    counts = count([labels] * 6, linked, linked)
    assert counts[0, 0].tolist() == [1, 1, 1, 0]
    assert counts[1, 0].tolist() == [2, 1, 1, 1]


def test_only_both_endpoints_in_target_pool():
    db = dict(pairs=np.array([[5, 0, 1], [8, 0, 2]]), family=np.arange(3),
              edges=np.array([[5, 8, 0, 1], [5, 8, 0, 2]]))
    assert targets(db, np.array([0]), np.array([2])).tolist() == [0]
