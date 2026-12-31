"""L4.20: unknown displacement is not positive supervision."""

import numpy as np

from l4_swap_attribution import by_prior, decompose
from l4_swap_audit import opportunities
from l4_swap_fit import FOLDS, reserve, supervision
from l4_swap_interference import batch
from l4_swap_lock import admissible, decisions
from l4_swap_price import bins
from l4_swap_verify import displacement, losses


def test_fit_calibration_and_readout_do_not_share_families():
    for held, (fit, cal) in FOLDS.items():
        assert sorted(held + fit + cal) == list('abcf')


def test_reward_requires_own_gain_and_full_safety():
    m = dict(own=np.array([0., 1., 1., .1, .1]),
             opposite=np.zeros(5), unknown=np.array([1., -.5, -2., .2, 0.]),
             loss=np.array([0, 0, 0, 0, 1]), exits=np.zeros(5),
             visits=np.array([-1, 0, 0, 1, 0]))
    w = supervision(m)
    assert w[:, 0].tolist() == [0., .5, 0., 0., 0.]
    assert w[:, 1].tolist() == [0., 0., 1., 0., .1]


def test_conflict_on_shared_key_or_shared_request():
    signed = np.array([[6, 7], [7, 8], [1, 2], [5, 9]])
    slots = np.zeros((4, 1), int)
    moves = np.arange(4), np.zeros(4, int), np.ones(4, int)
    hot = np.array([[1], [0], [1], [0]], bool)
    accepted = reserve(signed, slots, moves, hot, np.array([4., 3., 2., 1.]))
    assert accepted.tolist() == [True, False, False, True]


def test_strict_calibration_and_positive_control_have_matched_docs():
    r = dict(gain=.001, loss=0, exits=0, extra=0, work={'p95': 4},
             prior_work={'p95': 4})
    assert admissible(r)
    for key, value in [('gain', 0.), ('loss', 1), ('exits', 1),
                       ('extra', 1), ('work', {'p95': 5})]:
        assert not admissible({**r, key: value})
    mask = np.ones((3, 3, 5), bool)
    mask[:, :, :3] = False
    model = dict(score=np.array([0., 1., -1.]), drop=np.zeros(3, int),
                 add=np.full(3, 4), control=np.zeros(3, bool),
                 eligible=np.zeros(3, bool))
    result = decisions(model, mask, np.random.default_rng(0))
    for k in ('positive', 'random'):
        assert result[k][0].tolist() == [1] and mask[result[k]].all()


def test_hit_rates_use_per_document_legal_action_counts():
    mask = np.ones((2, 3, 2), bool)
    mask[0, :, 1] = False
    m = {k: np.zeros_like(mask, dtype=float)
         for k in ('own', 'opposite', 'unknown', 'visits', 'loss', 'exits')}
    m['own'][0, 1, 0] = 1.
    result = opportunities(m, mask, np.arange(mask.sum()))
    assert result['possible'] == 1 and result['1']['found'] == 0
    assert np.isclose(result['1']['expected'], 1./3)
    assert result['3'] == dict(found=1, expected=1., credit=1.)


def test_batch_reads_joint_ties_and_never_counts_draws_as_families():
    rows = [dict(positive=[1], negative=[0])] * 4
    x = np.tile([0., 2., -1.], (4, 1))
    y = np.tile([1., 1., -1.], (4, 1))
    keep = np.array([[1, 0], [0, 1], [1, 1], [1, 1]], bool)
    family, lost = batch(rows, x, y, np.arange(2), keep)
    assert family.shape == (4, 1)
    np.testing.assert_allclose(family[:, 0], [0., 0.] + [1/np.log2(3)-1]*2)
    assert lost.tolist() == [0, 0, 4, 4]


def test_joint_breaks_are_not_identified_by_subtracting_counts():
    rows = [dict(positive=[0], negative=[1])] * 3
    x = np.tile([2., 0.], (3, 1))
    y = np.array([[1., 1.], [0., -1.], [2., 2.]])
    result = losses(rows, x, y)
    assert result == dict(single=1, coupled=1, both=0, rescued=1,
                          demoted=0, elevated=1)


def test_static_exchange_order_accounts_for_both_changed_keys():
    table = dict(S1=np.array([[1, 2, 0]]), merit=np.array([[5., 10., 6., 4.]]))
    mask = np.zeros((1, 3, 4), bool)
    mask[:, :, 3] = True
    odds = displacement(table, 1, mask)
    np.testing.assert_allclose(np.exp(odds), [4./10., 4./6., 4./5.])


def test_matched_prior_does_not_change_selected_documents():
    table = dict(S1=np.tile([1, 2, 0], (2, 1)),
                 merit=np.tile([5., 10., 6., 4., 2.], (2, 1)),
                 **{'1': np.ones((2, 5), np.int8)})
    prior = by_prior(table, 1)
    assert list(zip(*prior)) == [(0, 2, 3), (1, 2, 3)]
    m = {k: np.zeros((2, 3, 5))
         for k in ('own', 'opposite', 'unknown', 'visits', 'loss', 'exits')}
    m['own'][0, 2, 3] = 1.
    result = decompose(m, tuple(v[1:] for v in prior), prior, prior)
    assert result['identical'] == 1 and result['prior_hit'] == 0
    assert result['null_hit'] == .5


def test_price_ledger_never_offsets_rank_harm_with_saved_work():
    own = np.array([.5, .25, -.5])
    m = dict(own=own, opposite=np.zeros(3), unknown=np.zeros(3),
             loss=np.zeros(3), exits=np.zeros(3), visits=np.array([0, 1, -3]))
    good, ledger = bins(m, np.arange(3))
    assert good.tolist() == [True, True, False]
    assert ledger['spend'] == dict(count=1, visits=1, gain=.25)
    assert ledger['rest'] == dict(count=1, visits=-3, gain=-.5)
