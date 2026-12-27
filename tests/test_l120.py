"""Bounded supervision, query weights and held-product replay."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l120_acquire import fraction, reveal, screen, shortlist
from l120_margin import (NAMES, cdf, choose, dual_evidence, effective, flatten,
                         labels, learn, normalize)
from l120_score import CONTROL, decision, policies
from l120_transfer import contrast, subsets, unit
from l120_unique import canonical, stats


def test_cdf_matches_integrated_triangle_and_saturates():
    z = np.array([-3., -1., -.5, 0., .5, 1., 3.])
    assert np.allclose(cdf(z), [0., 0., .125, .5, .875, 1., 1.])
    assert np.allclose(cdf(z) + cdf(-z), 1.)


def test_silent_near_not_far_and_exact_tie():
    hard, soft, flat = labels(np.array([.4, 2., .1, .3, -.3]),
                              np.full(5, -.3), np.ones(5))
    assert hard.tolist() == [0., 0., 1., 1., 0.]
    assert soft[0] > 0. and soft[4] > 0.
    assert np.all(soft[1:4] == 0.)
    assert flat[1] > 0. and flat[2] == 0.


def test_swap_rescale_and_zero_response():
    g = np.linspace(-3., 3., 100)
    d = np.sin(g)
    h, c, _ = labels(g, d, np.ones(100))
    a, b, _ = labels(16. * g, -16. * d, np.full(100, 16.))
    assert (a == -h).all() and np.allclose(b, -c)
    assert not np.any(h * c)
    assert (c * d <= 0.).all()
    assert not np.any(labels(g, np.zeros(100), np.zeros(100)))


def test_no_artificial_upweighting_of_tiny_tails():
    y = np.array([[[.01, .02], [-1., 1.]], [[0., 0.], [1., 1.]]])
    z, w = normalize(y)
    assert np.allclose(w.sum(0), [.02, 1.])
    assert np.allclose(z, [[.5, -1.], [0., 1.]])
    assert np.allclose(flatten(y[0], np.array([[-1., 2.], [0., 3.]])),
                       [[-.01, .02], [0., 1.]])


def test_linked_cancellation_is_not_independent_support():
    result = effective(np.array([1., -1., .5]), np.ones(3), np.array([1, 1, 2]))
    assert np.allclose(result, [3, 3., .5, 1., 1. / 6.])


def test_dual_keeps_only_marginal_benefit_given_partner():
    f = dict(q=np.ones((2, 2)), row=np.arange(2), x=np.array([[0., 1.], [1., 0.]]),
             alpha=1., lex=np.array([[-.6, 0.]]))
    move = np.zeros(2, int), np.ones(2, int), np.full(2, .25)
    active = np.array([True, False])
    _, c = dual_evidence(f, np.array([0]), move, active)
    assert c[0, 0] > 0.
    f['lex'][0, 1] = -1.1
    assert not np.any(dual_evidence(f, np.array([0]), move, active))


def test_overrides_are_bounded_and_not_forced():
    block = np.arange(200) % 5
    score = np.linspace(-1., 1., 200)
    chosen = choose(score, np.ones(200, bool), block)
    assert np.flatnonzero(chosen).tolist() == list(range(190, 200))
    assert not choose(-abs(score), np.ones(200, bool), block).any()


def test_linked_queries_never_supply_their_own_target_in_any_view():
    rng = np.random.default_rng(1)
    block = np.arange(100) % 5
    linked = np.arange(100) % 25
    views = []
    for _ in range(6):
        x = rng.normal(size=(100, 10))
        base = dict(x=x[:, :4], active=np.ones(100, bool), observed=np.zeros(100))
        y = np.ones((5, 100, 2))
        y[:, :, 0] = rng.uniform(-1., 1., (5, 100))
        views.append((base, x, y, None))

    def run():
        return learn(views, block, linked, np.random.default_rng(5))[0]

    before = run()
    for v in views:
        v[2][:, block == 3, 0] *= -1.
    after = run()
    assert np.array_equal(before[:, block == 3], after[:, block == 3])
    assert np.any(before != after)


def test_default_retention_and_sealed_policies():
    active = np.ones(25, bool)
    active[2] = False
    seen = np.zeros(25)
    seen[0] = 1.
    quiet = active & (seen == 0.)
    data = dict(active=active, observed=seen, quiet=quiet,
                right=np.ones((25, 2)), scores=np.ones((len(NAMES), 25)),
                actions=np.tile(np.arange(25) == 1, (len(NAMES) + 1, 1)))
    acts = policies(data, np.zeros(25, int))
    assert acts['bridge'][:4].tolist() == [1, 2, 0, 1]
    assert acts['original'][:4].tolist() == [1, 1, 0, 1]


def test_matched_supervision_control_must_pass_too():
    item = dict(component=dict(ci=[.01, .02]), linked=dict(ci=[.01, .02]),
                pooled=.01, outside=.01)
    gen = dict(comparisons={'bridge:original': item})
    duals = dict(comparisons={'bridge:' + k: item for k in CONTROL})
    assert decision(gen, duals, 6)['advance']
    duals['comparisons']['bridge:slope'] = dict(item, outside=-.01)
    assert not decision(gen, duals, 8)['advance']


def test_diagnostic_splits_absence_cancellation_and_disagreement():
    d = dict(quiet=np.ones(4, bool), actions=np.zeros((len(NAMES), 4), bool),
             right=np.array([[0., 0.], [0., 1.], [1., 1.], [-1., 1.]]))
    masks = subsets(d, np.zeros((4, 2)), -d['right'])
    for j, k in enumerate(('absent', 'cancel', 'disagree', 'forward')):
        assert np.flatnonzero(masks[k]).tolist() == [j]
    assert not masks['agree_reverse'].any()


def test_grouped_diagnostic_not_weighted_by_comparison_count():
    obs = np.array([[0, 8, 0], [0, 0, 1]])
    value = contrast(obs, np.array([0, 1]), 1)
    assert value['mean']['mean'] == 0.
    assert value['pooled'] == 8 / 9


def test_joint_replay_keeps_one_action_per_query():
    hits = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], bool)
    row = np.array([0, 1, 0, 2])
    result = unit(row, hits, np.ones(3, bool), np.array([1, 0, 0], bool))
    assert result.tolist() == [0., 1.]


def test_screen_never_observes_preference_order():
    ids = np.array([[1, 2], [4, 3], [2, 6], [9, 8]])
    row = np.array([0, 0, 1, 1])
    gap = np.array([.04, .1, .3, .7])
    delta = np.array([.01, -.2, .3, .1])
    before = screen(3, row, ids, gap, delta)
    after = screen(3, row, ids[:, ::-1], -gap, -delta)
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    choice, _, avg, near, found = before
    assert avg.tolist() == [.5, 0., 0.]
    assert not near.any()
    assert found.tolist() == [True, False, False]
    assert reveal(choice, gap, delta, found).tolist() == [1, 0, 0]


def test_budget_respects_ties_and_availability():
    legal = np.arange(11) < 10
    score = np.array([4., 3., 3., 3., 2., 1., 1., 0., 0., 0., 9.])
    action = fraction(score, legal)
    assert np.allclose(action[:4], [1., 1/3, 1/3, 1/3])
    assert action[-1] == 0.
    one = np.ones(11)
    result = shortlist(legal, score, score[::-1], one, one, one)
    assert all(np.isclose(v.sum(), 2.) and not v[-1] for v in result.values())


def test_label_free_screen_maximizes_crossing_coverage():
    rng = np.random.default_rng(1001)
    row = np.repeat(np.arange(50), 9)
    ids = np.arange(2 * len(row)).reshape(-1, 2)
    gap, shift = rng.normal(size=(2, len(row)))
    _, _, _, near, found = screen(50, row, ids, gap, shift)
    assert (near <= found).all()
    crosses = (gap + shift > 0.) != (gap - shift > 0.)
    assert np.array_equal(found, crosses.reshape(50, 9).any(1))


def test_unique_judgments_collapse_order_and_rotation_not_query():
    f = dict(links=np.array([0, 1]), group=np.array([0, 1]))
    db = dict(family=np.array([0, 1, 1]))
    row = np.array([0, 0, 0, 1])
    endpoints = np.array([[0, 1], [1, 0], [2, 0], [0, 1]])
    counts = stats(f, db, canonical(row, endpoints))
    assert counts == dict(repeated=4, distinct=3, families=2, queries=2, linked=2, top=2)
