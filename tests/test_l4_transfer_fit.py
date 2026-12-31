"""No pooling of work into gain/risk and no padding in candidate unions."""

import numpy as np
import pytest

from l4_transfer_eval import decision, difference
from l4_transfer_fit import shortlist, targets
from l4_transfer_funnel import breakdown
from l4_transfer_lock import allocate, first
from l4_transfer_prices import alternatives


def test_spender_keeps_credit_and_other_view_harm_is_not_cancelled():
    z = np.zeros(3)
    a = dict(own=np.array([.2, .2, 0.]), opposite=z, unknown=z,
             loss=z, exits=z, visits=np.full(3, 99))
    b = dict(a, own=np.array([.2, -.05, .0]), loss=np.array([0, 1, 0]))
    credit, harm = targets([a, b])
    np.testing.assert_allclose(credit, [.2, .05, 0.])
    np.testing.assert_allclose(harm, [0., .1, 0.])
    swapped = targets([dict(b, visits=z), dict(a, visits=z)])
    np.testing.assert_allclose(swapped, [credit, harm])


def test_shortlist_respects_per_document_legal_slots_and_stable_ties():
    mask = np.array([[[0, 1, 0]], [[1, 1, 1]]], bool)
    picked = shortlist(mask, np.array([.1, 1., 2., 1.]), 2)
    assert picked.tolist() == [[[False, True, False]], [[True, True, False]]]


def test_prediction_cannot_escape_slate():
    mask = np.array([[[0, 1, 1, 1]]], bool)
    moves, u = first(mask, np.array([2., -1., 0.]), np.array([0, 1, 1], bool))
    assert moves[2].tolist() == [3] and u.tolist() == [0.]


def test_no_borrowing_and_no_tail_increase_even_with_total_credit():
    work = np.array([4, 3, 2])
    step = np.array([[0, -1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    utility = np.array([1., 4., 2., 3.])
    pool = np.ones(4, bool)
    rng = np.random.default_rng(1)
    local, full, rand, stats = allocate(work, step, utility, pool, rng)
    assert local.tolist() == [True, False, False, False]
    assert full.tolist() == [True, False, False, True]
    assert rand.sum() == full.sum() and not rand[1]
    assert stats['saved'] == stats['spent'] == 1
    pool[0] = False
    assert not allocate(work, step, utility, pool, rng)[1].any()


def test_local_comparator_requires_the_same_edits():
    all_moves = np.array([[0, 1, 2], [0, 1, 0], [6, 7, 8]])
    local = all_moves[:, [0, 2]]
    prices = np.array([-3, 2, 0])
    result = difference(tuple(local), tuple(all_moves), prices)
    assert np.stack(result).ravel().tolist() == [1, 1, 7]
    local[2, 0] = 9
    with pytest.raises(ValueError):
        difference(tuple(local), tuple(all_moves), prices)


def test_no_promotion_from_unchanged_panel_or_unproven_marginal_gain():
    r = dict(panels=[.01]*3, gain=[.01, .001], recall=[0, 0])
    diff = dict(policy_S=r, policy_R=r, policy_locked_local=r)
    record = dict(loss=0, exits=0, extra=0, work={'p95': 3}, prior_work={'p95': 3})
    stats = {'a': dict(policy=record)}
    assert decision(diff, stats)['passed']
    diff['policy_locked_local'] = dict(gain=[.01, -.01])
    assert not decision(diff, stats)['passed']
    r['panels'][0] = 0
    assert not decision(diff, stats)['improved']


def test_cost_overlap_counts_the_same_document_not_just_totals():
    z = np.zeros(3)
    m = dict(own=np.array([1., 0., 1.]), opposite=z, unknown=z,
             loss=z, exits=z, visits=np.array([1, 0, 1]))
    masks = np.array([[False, True, False], [True, False, True]])
    stats = breakdown(m, (np.arange(3),), np.array([0, 1, 1]), masks)
    assert stats['costly'] == stats['higher'] == 2
    assert stats['predicted'] == stats['overlap'] == 1


def test_source_witness_changes_the_purchase_not_the_funding():
    work = np.array([3, 1])
    step = np.array([[-1, 0], [0, 1], [1, 0]])
    selected = alternatives(work, step, np.array([1., 4., 2.]),
                            np.array([0., 0., 1.]))
    assert selected['local'].tolist() == [True, False, False]
    assert selected['traffic'].tolist() == [True, True, False]
    assert selected['observed'].tolist() == [True, False, True]
