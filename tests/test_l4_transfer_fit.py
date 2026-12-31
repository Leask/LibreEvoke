"""No pooling of work into gain/risk and no padding in candidate unions."""

import numpy as np

from l4_transfer_fit import shortlist, targets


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
