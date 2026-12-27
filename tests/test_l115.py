"""Exchange invariants, disjoint evidence and source-preserving controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('safetensors')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l115_bounds import greedy, relax, veto_credit
from l115_ceiling import attribute, ceiling
from l115_moves import candidates, choose, gates, neighbors, separate, weights
from l115_score import classify, decide
from l115_transport import transport
from l115_run import BLOCKS, fold, null_map, partition


def test_same_bucket_and_same_family_are_not_dropped():
    db = dict(family=np.array([0, 1, 0, 2, 3, 4, 5, 6]),
              edges=np.array([[0, 1, 0, 2], [0, 1, 1, 4], [2, 3, 2, 5]]),
              pairs=np.array([[0, 0, 1], [0, 2, 3], [0, 3, 4], [0, 5, 6]]))
    for seed in range(10):
        bucket, owner = partition(db, seed)
        assert len(owner) == 3 and (owner >= 0).all()
        for k in range(len(BLOCKS)):
            use = fold(db, bucket, owner, k)
            train = db['family'][db['pairs'][use, 1:]]
            test = db['family'][db['edges'][owner == k, 2:]]
            assert not np.intersect1d(train, test).size


def test_independent_evidence():
    assert not separate(np.array([[1, 2], [1, 3], [1, 4]]))
    assert not separate(np.array([[1, 2], [2, 3], [1, 3]]))
    assert separate(np.array([[1, 2], [2, 3], [1, 4]]))
    assert separate(np.array([[1, 2], [3, 4]]))


def test_mass_and_identity():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.uniform(.003, .41, size=64).astype('f2').astype('d')
        ids = neighbors(q, np.arange(len(q)) // 4, rng)
        b, (i, j, di, dj) = candidates(q, np.zeros_like(q), *ids, True)
        np.testing.assert_array_equal(b, q)
        assert (i != j).all() and (q[i] <= 2. * q[j]).all()
        assert (di <= .25 * q[i]).all() and (-dj <= .25 * q[j]).all()
        np.testing.assert_array_equal(di, -dj)
        assert (q[i] + di == (q[i] + di).astype('f2')).all()


def test_mixed_fp16_bins():
    q = np.array([.061676025390625, .063232421875])
    _, (_, _, di, dj) = candidates(q, q * 0., np.array([0]), np.array([1]), True)
    assert 0. < di[0] <= .0625 - q[0]
    np.testing.assert_array_equal(di, -dj)


def test_signed_budget():
    q = np.array([.125, .25, .25])
    u = np.array([.125, -.25, .0])
    base, (i, j, di, dj) = candidates(q, u, np.array([0, 2]), np.array([1, 0]), False)
    assert len(i) == 1
    base[i] += di
    base[j] += dj
    np.testing.assert_allclose(base / q - 1., [.25, -.125, .0])


def test_ties_and_selection():
    gap = np.array([0., -.125, .125])
    x = np.array([[2., 0.], [2., 0.], [-1., 0.]])
    moves = np.array([0, 1]), np.array([1, 0]), np.array([.125, .125]), np.array([-.125, -.125])
    fam = np.arange(6).reshape(3, 2)
    assert choose(gap, x, fam, moves) == (0, 2, 1, False)
    assert choose(gap[:2], x[:2], fam[:2], moves) == (0, 2, 0, True)
    assert choose(gap, x, fam, moves, np.array([1, 0]))[0] == 1


def test_abstain_and_nesting():
    r = dict(valid=np.array([0, 1, 1, 1]), rescues=np.array([0, 1, 2, 2]),
             damage=np.array([0, 0, 1, 0]), backed=np.array([0, 0, 0, 1]))
    out = gates(r)
    assert [x.sum() for x in out.values()] == [3, 3, 2, 1]
    q = np.ones((4, 5))
    r.update({k: np.zeros(4) for k in ('i', 'j', 'di', 'dj')})
    np.testing.assert_array_equal(weights(q, r, np.zeros(4, bool)), q)


def test_response_permutation():
    t = np.array([0, 2, 0, 1, 2])
    perm = null_map(t, np.random.default_rng(115))
    np.testing.assert_array_equal(t[perm], t)
    assert (perm == np.arange(len(t))).sum() == 1


def test_abstention_strata_and_repeated_controls():
    r = dict(valid=np.array([0, 3, 3, 3, 3]), rescues=np.array([0, 0, 2, 1, 2]),
             damage=np.array([0, 0, 1, 0, 0]), backed=np.array([0, 0, 0, 0, 1]))
    np.testing.assert_array_equal(np.stack(list(classify(r).values())), np.eye(5))
    stats = dict(comparisons={'backed:' + name: dict(mean=.005, ci=[.001, .02])
                              for name in ('anchor', 'null', 'random')},
                 pooled=dict(backed=2, anchor=1), repeats=[dict(backed=1, anchor=0)] * 4)
    assert all(decide(stats).values())
    stats['comparisons']['backed:null']['ci'][0] = 0.
    assert not decide(stats)['robust']


def test_noop_separates_proposal_gate_and_veto():
    base = np.array([[0, 1]] * 5 + [[1, 1]], bool)
    offer = np.array([[0, 1], [0, 0], [1, 1], [1, 0], [1, 1], [1, 0]], bool)
    accept = offer.copy()
    accept[2] = base[2]
    parts = attribute(base, offer, accept, np.arange(6) > 0)
    np.testing.assert_array_equal(np.stack(list(parts.values())), np.eye(6))


def test_exact_pair_ceiling():
    f = dict(q=np.array([[.25, .25], [.25, .25]]), row=np.arange(2),
             x=np.array([[.25, -.25], [0., .25]]), alpha=1., lex=np.array([[-.1, 0.]]))
    assert ceiling(f, [(np.array([0]), np.array([1]))] * 2)[0]
    assert not ceiling(f, [(np.array([1]), np.array([0]))] * 2)[0]


def test_box_relaxations_against_brute_force():
    from scipy.optimize import linprog

    rng = np.random.default_rng(115)
    q, x = rng.uniform(.01, .3, size=(4, 7)), rng.normal(size=(4, 7))
    one, balanced, box = relax(q, x)
    for n, (caps, values) in enumerate(zip(.25 * q, x)):
        exact = max(min(a, b) * (values[i] - values[j])
                    for i, a in enumerate(caps) for j, b in enumerate(caps))
        np.testing.assert_allclose(one[n], exact)
        lp = linprog(-values, A_eq=np.ones((1, len(caps))), b_eq=[0.],
                     bounds=list(zip(-caps, caps)))
        assert lp.success
        np.testing.assert_allclose(balanced[n], -lp.fun)
        assert balanced[n] <= box[n] + 1.e-12


def test_disjoint_swaps_and_symmetric_credit():
    bank = np.array([0, 1, 0]), np.array([2, 3, 3])
    q = np.full(4, .25)
    x = np.array([3., 1., -3., -1.])
    scores = greedy(bank, q, x, -.4)
    np.testing.assert_allclose(scores[:2], [-.025, .1])
    before = np.array([[0, 0], [1, 0], [1, 1]], bool)
    credit = veto_credit(before, ~before)
    np.testing.assert_allclose(credit, [[.5, .5], [-.5, .5], [-.5, -.5]])


def test_fixed_transport_against_linear_program():
    from scipy.optimize import linprog

    rng = np.random.default_rng(1151)
    q, x = rng.uniform(.01, .3, size=(6, 8)), rng.normal(size=(6, 8))
    q[0, 0] = 5.
    x[1] = 0.
    result = transport(q, x)
    for n, (caps, values) in enumerate(zip(.25 * q, x)):
        cost = np.r_[-values, values]
        total = np.ones_like(cost)
        balance = np.r_[np.ones(len(caps)), -np.ones(len(caps))]
        lp = linprog(cost, A_ub=total[None], b_ub=[2 * sorted(caps)[-2]],
                     A_eq=balance[None], b_eq=[0.], bounds=[(0., c) for c in np.tile(caps, 2)])
        assert lp.success
        np.testing.assert_allclose(result[n], -lp.fun, atol=1.e-10)
