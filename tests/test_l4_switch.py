"""File toggles must see real rivals, unknown displacement, and tail costs."""

from itertools import product

import numpy as np

from l4_switch import cost, optimum, row_effect, toggles


def test_tie_break_is_canonical_and_unknown_is_not_a_judged_rival():
    base = np.zeros(12)
    base[1:11] = 1.
    score = base.copy()
    score[0] = 1.
    _, loss, d10, _ = row_effect(np.array([base, score]), base, [10], [11], 1.)
    assert d10[0] > 0 and not d10[1] and not loss.any()
    bonus = np.zeros((2, 1, 12))
    bonus[:, 0, 0] = 1.
    result = toggles([dict(positive=[10], negative=[11])], np.tile(base, (2, 1, 1)),
                     bonus, np.zeros(12, bool), 1.)
    assert result[0, 7] == result[0, 4] > 0 and result[0, 2] == 0


def test_opponent_switch_can_erase_a_dual_repair():
    rows = [dict(positive=[0, 1], negative=[2])]
    base = np.array([[[0., 2., 1.]]] * 2)
    inc = np.array([[[2., 0., 1.]]] * 2)
    alone = toggles(rows, base, inc, np.zeros(3, bool), 1.)
    inside = toggles(rows, base, inc, np.array([True, False, False]), 1.)
    assert alone[0, 0] == 1 and alone[2, 1] == 0
    assert inside[2, 1] == 1 and inside[2, 2] == 2


def test_tail_and_total_bound_agree_with_exhaustive_search():
    visits = np.zeros((20, 4), int)
    visits[:2, 0] = 2
    visits[2:9, 1] = 1
    visits[9:16, 2] = 1
    ref = np.ones(20, int)
    valid = np.array([True, True, True, False])
    mask = optimum(visits, valid, 3, ref)
    options = []
    for choice in product([False, True], repeat=4):
        use = np.array(choice)
        work = cost(visits[:, use].sum(1))
        if (use <= valid).all() and work['p95'] <= 1 and work['total'] <= 20:
            options.append((int(use.sum()), -work['total']))
    assert (mask.sum(), -visits[:, mask].sum()) == max(options)
    assert mask.tolist() == [False, True, True, False]
