"""No pooling of work into gain/risk and no padding in candidate unions."""

import numpy as np

from l4_transfer_fit import shortlist, targets
from l4_transfer_lock import allocate, first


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
