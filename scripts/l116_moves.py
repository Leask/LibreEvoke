"""A-only, query-level selection at exact FP16 transport budgets."""

from itertools import combinations

import numpy as np

from l1_encode import check
from l115_moves import separate

WIDTHS = (1, 2, 4)
FIXED = ('one', 'two', 'four', 'add', 'perm', 'random', 'wide1', 'wide2', 'wide4')
ARMS = (*FIXED, 'clean1', 'clean4', 'backed1', 'backed4', 'cap1', 'cap2', 'cap4')


def templates(k):
    rows = []
    for up in combinations(range(8), k):
        for down in combinations(sorted(set(range(8)) - set(up)), k):
            x = np.zeros(8, dtype='d')
            x[list(up)] = 1. / k
            x[list(down)] = -1. / k
            if up < down:
                rows.append(x)
    return np.stack(rows)


PAIRS = {k: templates(k) for k in WIDTHS}


def directions(rng):
    groups = []
    for k in WIDTHS:
        pool = PAIRS[k]
        keep = pool[rng.choice(len(pool), 28, replace=False)]
        groups.append(rng.permutation(np.vstack((keep, -keep))))
    return np.stack(groups)


def geometry(q):
    """Capacities are symmetric, even when adjacent FP16 bins differ."""
    check(q.ndim == 2 and q.shape[1] == 64 and np.array_equal(q, q.astype('f2')), 'Q64')
    check(q.min() >= 2. ** -14 and q.max() < 32768., 'Expected normal weights')
    grid = np.exp2(np.floor(np.log2(q.max(1) * 1.25)) - 10)
    upper = np.exp2(np.floor(np.log2(q)) + 1)
    raw = np.minimum(.25 * q, upper - q)
    cap = np.floor(raw / grid[:, None]) * grid[:, None]
    m = np.partition(cap, -8, axis=1)[:, -8]
    m = 4. * grid * np.floor(m / (4. * grid))
    limit = grid * np.floor(.25 * np.partition(q, -2, axis=1)[:, -2] / grid)
    check((m > 0.).all() and (limit >= m).all(), 'Infeasible amount')
    ids = np.argsort(-np.where(cap >= m[:, None], q, -1.), axis=1, kind='stable')[:, :8]
    check((np.take_along_axis(cap, ids, axis=1) >= m[:, None]).all(), 'Eligibility')
    return cap, m, limit, ids


def signal(diff, gap, amount):
    span = np.ptp(diff, axis=1)
    live = (span > 0.) & (abs(gap) <= amount * span + 1.e-12)
    linear = (diff[live] / span[live, None]).sum(0)
    return live, linear


def choose(directions, response, gap, value):
    """First two keys are actual net and damage, then the linear score."""
    margin = gap[:, None] + response @ directions.T
    hit = margin > 0.
    saved = hit & (gap[:, None] <= 0.)
    damage = (~hit & (gap[:, None] > 0.)).sum(0)
    gain = saved.sum(0) - damage
    order = np.lexsort((-value, damage, -gain))
    return order[0], gain, damage, saved


def linear_move(cap, amount, k, value):
    eligible = np.flatnonzero(cap >= amount / k)
    check(len(eligible) >= 2 * k, 'Too few slots')
    order = eligible[np.argsort(value[eligible], kind='stable')]
    delta = np.zeros_like(cap)
    delta[order[:k]] = -amount / k
    delta[order[-k:]] = amount / k
    return delta


def cap_moves(cap, limit, value):
    """Keep the exact prefix and spend only the remaining budget."""
    amount = np.minimum(cap[:, None], cap)
    spread = value[:, None] - value
    change = np.zeros_like(cap)
    out = {}
    for step in range(1, 5):
        np.minimum(amount, limit, out=amount)
        score = spread * amount
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] > 0.:
            size = amount[i, j]
            change[i], change[j] = size, -size
            limit -= size
            amount[[i, j], :] = 0.
            amount[:, [i, j]] = 0.
        if step in WIDTHS:
            out['cap' + str(step)] = change.copy()
    return out


def select(q, cap, m, limit, ids, diff, lex, families, bank, perm):
    gap = np.einsum('ij,j->i', diff, q) + lex
    live, linear = signal(diff, gap, m)
    _, large = signal(diff, gap, limit)
    moves = cap_moves(cap, limit, large)
    stats = np.zeros((len(ARMS), 2))
    if live.any():
        response = diff[live][:, ids] * m
        scores = bank @ linear[ids]
        for n, k in enumerate(WIDTHS):
            best, gain, harm, saved = choose(bank[n], response, gap[live], scores[n])
            action = bank[n, best]
            moves[FIXED[n]] = action
            moves['wide' + str(k)] = linear_move(cap, m, k, linear)
            if k != 2 and gain[best] > 0 and not harm[best]:
                moves['clean' + str(k)] = action
                if separate(families[live][saved[:, best]]):
                    moves['backed' + str(k)] = action
        null = choose(bank[2], response[:, perm], gap[live], bank[2] @ linear[ids[perm]])[0]
        moves.update(add=bank[2, scores[2].argmax()], perm=bank[2, null], random=bank[2, 0])
    result = np.zeros((len(ARMS), len(q)))
    for n, key in enumerate(ARMS):
        if key in moves:
            if len(moves[key]) == 8:
                result[n, ids] = moves[key] * m
            else:
                result[n] = moves[key]
    if len(gap):
        success = (gap[:, None] + diff @ result.T) > 0.
        stats[:, 0] = (success & (gap[:, None] <= 0.)).sum(0)
        stats[:, 1] = (~success & (gap[:, None] > 0.)).sum(0)
    return result, stats, live.any()


def verify(q, delta, m, limit, active):
    after = q[:, None, :] + delta
    check(np.array_equal(after, after.astype('f2')), 'FP16 drift')
    check((abs(delta) <= .25 * q[:, None, :]).all(), 'Coordinate cap')
    check((delta.sum(2) == 0.).all() and (after > 0.).all(), 'Support or mass drift')
    spent = abs(delta).sum(2) / 2.
    check((spent <= limit[:, None]).all(), 'Transport cap')
    check((spent[:, :len(FIXED)] == (m * active)[:, None]).all(), 'Unequal realized mass')
    sizes = (delta != 0.).sum(2)
    for i, k in enumerate((1, 2, 4, 4, 4, 4, 1, 2, 4)):
        check((sizes[:, i] == 2 * k * active).all(), 'Shared endpoint')
    return spent
