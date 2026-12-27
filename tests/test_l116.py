"""L1.16 invariants: candidate symmetry, exact transport, A-only gates."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l116_compare import replay
from l116_frontier import best_single
from l116_matched import check_moves, controls
from l116_moves import ARMS, cap_moves, choose, directions, geometry, verify
from l116_run import choose_fold, proposal_bank
from l116_shared import EPS, shared
from l116_score import decision, outcomes


def test_equal_search():
    for bank, perm in proposal_bank(11600, 6):
        assert np.all(perm != np.arange(8)) and len(np.unique(perm)) == 8
        for rows, k in zip(bank, [1, 2, 4]):
            assert rows.shape == (56, 8)
            assert (np.sum(rows != 0., axis=1) == 2 * k).all()
            assert (rows.sum(1) == 0.).all()
            assert (abs(rows).sum(1) == 2.).all()
            assert len(np.unique(rows, axis=0)) == 56
            assert len(np.unique(np.vstack([rows, -rows]), axis=0)) == 56


def test_mixed_bins():
    rng = np.random.default_rng(116)
    q = rng.uniform(.01, .31, (100, 64)).astype('f2').astype('d')
    cap, m, high, ids = geometry(q)
    assert (high >= m).all()
    for k, actions in zip([1, 2, 4], directions(rng)):
        w = np.take_along_axis(q, ids, axis=1)
        z = w[:, None, :] + actions * m[:, None, None]
        np.testing.assert_array_equal(z, z.astype('f2'))
        np.testing.assert_array_equal(z.sum(2), np.broadcast_to(w.sum(1)[:, None], z.shape[:2]))
        assert (np.max(abs(z - w[:, None, :]), axis=2) == m[:, None] / k).all()
    assert (cap <= .25 * q).all()


def test_prefix_and_no_reuse():
    value = np.arange(8.)
    moves = cap_moves(np.ones(8), 2.5, value)
    for k, amount in [(1, 1.), (2, 2.), (4, 2.5)]:
        delta = moves['cap' + str(k)]
        assert abs(delta).sum() == 2 * amount
        assert (moves['cap4'][delta != 0.] == delta[delta != 0.]).all()


def test_match_and_holdout_invariance():
    rng = np.random.default_rng(116)
    q = np.full((1, 64), .125)
    geom = geometry(q)
    x = rng.normal(size=(4, 64))
    lex = -(x @ q[0])
    bank = proposal_bank(11600, 1)
    mask = np.array([True, True, False, False])
    sample = [(slice(0, 4), x, lex, np.arange(8).reshape(-1, 2))]
    a = choose_fold(q, geom, sample, bank, mask)
    x[~mask] *= -50
    b = choose_fold(q, geom, sample, bank, mask)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    assert a['active'].all()
    delta = a['delta'].astype('d')
    delta[:, ARMS.index('four')] *= .5
    with pytest.raises(ValueError):
        verify(q, delta, geom[1], geom[2], a['active'])
    none = choose_fold(q, geom, sample, bank, ~np.ones_like(mask))
    assert not none['delta'].any()


def test_whole_move_not_sum_of_wins():
    # The two small displacements jointly cross zero, neither alone does.
    moves = np.array([[.5, .5, -.5, -.5], [.5, -.5, .5, -.5]])
    x = np.array([[1., 1., 0., 0.]])
    best, gain, harm, _ = choose(moves, x, np.array([-.75]), np.zeros(2))
    assert best == 0 and gain[0] == 1 and not harm.any()


def test_promotion_is_not_selected_after_scoring():
    stats = dict(comparisons={'four:' + k: dict(mean=.003, ci=[.001, .005])
                              for k in ('one', 'frozen', 'add', 'perm')},
                 pooled=dict(four=10, one=9, frozen=9),
                 repeats=[dict(four=.3, one=.2)] * 8)
    assert all(decision(stats).values())
    stats['comparisons']['four:add']['ci'][0] = 0.
    assert not decision(stats)['controls']


def test_score_all_abstentions():
    q = np.full((2, 64), .125)
    _, m, limit, _ = geometry(q)
    f = dict(q=q, m=m, limit=limit, g=np.array([35]), row=np.arange(2), x=np.zeros_like(q),
             lex=np.array([[1., 0.]]), alpha=1., sem=np.zeros((1, 2)))
    d = dict(ix=np.array([0]), delta=np.zeros((2, len(ARMS), 64)),
             active=np.zeros(2, bool), stats=np.zeros((2, len(ARMS), 2)))
    rows, side, totals = outcomes(f, d)
    assert not rows['one'][0] and side['four'][0].tolist() == [True, False]
    assert totals['count'][0] == 2 and not totals['mass'].any()


def test_both_amounts_and_reverse():
    rng = np.random.default_rng(116)
    first = np.array([.0625, 0., -.0625, 0., 0., 0.])
    both = first + np.array([0., .03125, 0., -.03125, 0., 0.])
    cap = np.array([.0625, .0625, .0625, .0625, .125, .125])
    d = controls(first, both, np.arange(6.), cap, 2. ** -10, rng)
    q = np.ones((1, 6))
    check_moves(q, cap[None], np.array([.125]), d[None])
    np.testing.assert_array_equal(d[3], [0., 0., 0., 0., -.09375, .09375])
    np.testing.assert_array_equal(d[5], 2. * first - both)
    assert np.count_nonzero(d[2]) == 4
    d[2] = both
    with pytest.raises(ValueError):
        check_moves(q, cap[None], np.array([.125]), d[None])


def test_infeasible_high_amount_keeps_every_query():
    rng = np.random.default_rng(116)
    first = np.array([.0625, -.0625, 0., 0.])
    both = first + np.array([0., 0., .03125, -.03125])
    for high in (.0625, .078125):
        cap = np.array([.125, high, .0625, .0625])
        d = controls(first, both, np.arange(4.), cap, 2. ** -10, rng)
        totals = check_moves(np.ones((1, 4)), cap[None], np.array([.125]), d[None])[0]
        assert totals[3] == totals[7] == high and totals[1] > high
        if high == .0625:
            np.testing.assert_array_equal(d[3], first)


def test_strict_interaction_and_no_action_denominator():
    q = np.ones((4, 6))
    cap = q * .125
    f = dict(q=q, limit=np.full(4, .125), row=np.arange(4),
             g=np.arange(2), alpha=1., lex=np.array([[-.08, .1], [.1, .1]]),
             x=np.zeros_like(q))
    f['x'][0] = [.5, -.5, .5, -.5, 0., 0.]
    a = np.array([.0625, -.0625, 0., 0., 0., 0.])
    b = np.roll(a, 2)
    d = controls(a, a + b, np.arange(6.), cap[0], 2. ** -10, np.random.default_rng(0))
    delta = np.zeros((4, *d.shape))
    delta[0] = d
    scores, use = replay(f, cap, dict(ix=np.arange(2), delta=delta))
    assert scores['interaction'].tolist() == [1, 0]
    assert scores['first'].tolist() == [False, True]
    assert scores['both'].all() and use['sides'] == 4 and use['added'] == 1


def test_best_single_matches_enumeration():
    rng = np.random.default_rng(116)
    x = rng.standard_normal((73, 9))
    cap = rng.integers(0, 9, x.shape) / 64.
    cap[:, :2] = .125
    amount = rng.integers(0, 9, len(x)) / 64.
    size = np.minimum(cap[:, :, None], cap[:, None, :])
    spread = x[:, :, None] - x[:, None, :]
    for exact in (True, False):
        t = amount[:, None, None]
        mass = np.where(size >= t, t, 0.) if exact else np.minimum(size, t)
        best = (mass * spread).max((1, 2))
        np.testing.assert_allclose(best_single(x, cap, amount, exact), best)


def test_shared_witness_matches_grid_enumeration():
    rng = np.random.default_rng(1169)
    grid = 1. / 64
    for _ in range(128):
        cap = rng.integers(0, 6, 7) * grid
        amount = rng.integers(1, 6) * grid
        x = rng.integers(-5, 6, (5, 7)) * .25
        gap = rng.integers(-4, 8, 5) * grid
        brute = (gap > EPS).all() or any(
            (gap + size * (x[:, i] - x[:, j]) > EPS).all()
            for i in range(7) for j in range(7)
            for size in np.arange(grid, min(cap[i], cap[j], amount) + grid, grid))
        assert shared(x, gap, cap, amount, grid) == brute
    cap = np.ones(4)
    x = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.]])
    gap = np.full(2, -.2)
    assert all(shared(a[None], b[None], cap, .5, grid) for a, b in zip(x, gap))
    assert not shared(x, gap, cap, .5, grid)
