"""Privileged reach of signed permutations at exactly the same movement."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import transfer

SETS = ('sign', 'local', 'all', 'grid')


def assign(step, gap, cap):
    """Match step amounts to slots; the identity guarantees feasibility."""
    check(step.shape == gap.shape == cap.shape and (abs(step) <= cap).all(), 'Capacity')
    cost = np.where(abs(step)[None, :] <= cap[:, None], -np.outer(gap, step), np.inf)
    slots, index = linear_sum_assignment(cost)
    check(len(slots) == len(step) and np.array_equal(slots, np.arange(len(step))), 'Assignment')
    return step[index]


def best_permutations(step, gap, cap, local):
    slots = step != 0 if local else np.ones(len(step), dtype=bool)
    out = np.zeros((2, len(step)))
    for i, s in enumerate((1., -1.)):
        out[i, slots] = assign(s * step[slots], gap[slots], cap[slots])
    return out


def moves(w, ids, gap, step):
    quantum = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / quantum) * quantum
    local = best_permutations(step, gap, cap, True)
    free = best_permutations(step, gap, cap, False)
    grid = transfer(ids, w, gap)[0]
    actions = np.vstack([step, -step, local, free, grid])
    check((actions % quantum == 0.).all() and (abs(actions) <= cap).all(), 'Grid')
    check(not actions.sum(1).any() and np.ptp(abs(actions).sum(1)) == 0., 'Budget')
    after = w + actions
    check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Storage')
    scores = (after * gap).sum(1)
    margins = np.r_[scores[:6].reshape(3, 2).max(1), scores[6]]
    check((np.diff(margins) >= 0.).all(), 'Not nested')
    return actions[2:], margins


def reach(data, step, base):
    w, ids, _, h = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).ravel()
    gap = h * y[:, None]
    check(np.array_equal((w * gap).sum(1), base), 'Original margins')
    actions, margins = zip(*(moves(*r) for r in zip(w, ids, gap, step, strict=True)), strict=True)
    margins = np.stack(margins).reshape(-1, 2, len(SETS))
    rows = {}
    before = (base.reshape(-1, 2) > 0.).all(1)
    for i, key in enumerate(SETS):
        m = margins[:, :, i]
        win = (m > 0.).all(1)
        rows[key] = dict(side=int((m > 0.).sum()), wins=int(win.sum()),
                         net=int(win.sum() - (m < 0.).all(1).sum()),
                         repairs=int((win & ~before).sum()), loss=int((before & ~win).sum()))
    info = decision([rows[k]['wins'] for k in SETS])
    return dict(n=len(before), scores=rows, **info), dict(
        actions=np.stack(actions).reshape(-1, 2, 5, 64), margins=margins)


def decision(w):
    local, landing, size = (b - a for a, b in zip(w, w[1:]))
    check(min(local, landing, size) >= 0, 'Nested gains')
    enough = local + landing >= size and w[-1] > w[0]
    mode = 'mixed'
    if enough and landing != local:
        mode = 'landing' if landing > local else 'local'
    return dict(local=local, landing=landing, size=size, enough=enough, mode=mode)
