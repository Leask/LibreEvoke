"""Bounded FP16 counterfactuals. This module sees A comparisons only."""

import numpy as np

from l1_encode import check

GATES = ('forced', 'positive', 'clean', 'backed')
FIELDS = ('i', 'j', 'di', 'dj', 'rescues', 'damage', 'backed', 'valid',
          'pi', 'pj', 'pdi', 'pdj', 'pbacked', 'ri', 'rj', 'rdi', 'rdj', 'pairs')


def neighbors(q, origin, rng):
    ratio = np.abs(np.log(q[:, None] / q[None, :]))
    same = origin[:, None] == origin[None, :]
    np.fill_diagonal(ratio, np.inf)
    blocks = []
    for mask in (same, ~same):
        cost = np.where(mask, ratio, np.inf)
        ids = np.argsort(cost, axis=1, kind='stable')[:, :4]
        i, k = np.nonzero(np.take_along_axis(cost, ids, 1) <= np.log(2.))
        blocks.append(np.stack((i, ids[i, k]), axis=1))
    return rng.permutation(np.concatenate(blocks)).T


def candidates(q, u, i, j, direct):
    """Return anchor and two actual FP16 coordinate differences."""
    before = (q * (1. + u)).astype('f2').astype('d')
    if direct:
        check((u == 0.).all() and np.array_equal(before, q), 'Non-frozen direct path')
        # The donor can only move to a finer grid. Stop the receiver
        # at the next exponent boundary so neither endpoint rounds.
        grid = np.exp2(np.floor(np.log2(np.maximum(q[i], q[j]))) - 10)
        upper = np.exp2(np.floor(np.log2(q[i])) + 1)
        limit = np.minimum(.25 * np.minimum(q[i], q[j]), upper - q[i])
        step = np.floor(limit / grid) * grid
        left, right = q[i] + step, q[j] - step
    else:
        step = np.minimum(.125, np.minimum(.25 - abs(u[i]), abs(u[j])))
        step = np.where(u[i] != 0., step, 0.)
        left = q[i] * (1. + u[i] + np.sign(u[i]) * step)
        right = q[j] * (1. + u[j] - np.sign(u[j]) * step)
    di = left.astype('f2').astype('d') - before[i]
    dj = right.astype('f2').astype('d') - before[j]
    if direct:
        check(np.array_equal(di, -dj), 'Mass drift')
    keep = (step > 0.) & (di != 0.) & (dj != 0.)
    return before, (i[keep], j[keep], di[keep], dj[keep])


def separate(families):
    """Is there a pair of edges that share neither endpoint?"""
    if len(families) < 2:
        return False
    # A disjoint pair either includes the first edge, or one edge
    # touches only its left endpoint and the other only its right.
    a, b = families[0]
    left = (families == a).any(1)
    right = (families == b).any(1)
    if (~left & ~right).any():
        return True
    l = families[left & ~right]
    r = families[right & ~left]
    if not len(l) or not len(r):
        return False
    return np.unique(np.r_[l[l != a], r[r != b]]).size >= 2


def choose(gap, diff, family, moves, perm=None):
    """Return winner, rescues, damage and disjoint clean support."""
    i, j, di, dj = moves
    if perm is not None:
        i, j = perm[i], perm[j]
    # Even a response permutation cannot flip rows beyond this bound.
    bound = (abs(di).max() + abs(dj).max()) * abs(diff).max(1)
    live = abs(gap) <= bound + 1.e-12
    x = diff[live]
    old = gap[live, None]
    new = (old + x[:, i] * di + x[:, j] * dj) > 0.
    rescue = new & (old <= 0.)
    gains = rescue.sum(0)
    harm = (~new & (old > 0.)).sum(0)
    # Net improvement dominates every possible difference in damage.
    best = np.argmax((gains - harm) * (len(old) + 1) - harm)
    strong = not harm[best] and separate(family[live][rescue[:, best]])
    return best, gains[best], harm[best], strong


def gates(rows):
    valid, gain, loss = (rows[k] for k in ('valid', 'rescues', 'damage'))
    positive = (valid > 0) & (gain > loss)
    clean = positive & (loss == 0)
    return dict(forced=valid > 0, positive=positive, clean=clean,
                backed=clean & (rows['backed'] > 0))


def action(q, u, direct, bank, diff, lexical, families, perm, rng):
    before, moves = candidates(q, u, *bank, direct)
    if not len(lexical) or not len(moves[0]):
        return (*([0.] * (len(FIELDS) - 1)), len(lexical))
    gap = np.einsum('ij,j->i', diff, before) + lexical
    best, gain, harm, backed = choose(gap, diff, families, moves)
    sham, _, _, pbacked = choose(gap, diff, families, moves, perm)
    random = rng.integers(len(moves[0]))

    def entry(k):
        return tuple(x[k] for x in moves)

    return (*entry(best), gain, harm, backed, len(moves[0]),
            *entry(sham), pbacked, *entry(random), len(lexical))


def weights(before, rows, use, prefix=''):
    q = before.copy()
    for key in ('i', 'j'):
        col = rows[prefix + key][use].astype(int)
        q[use, col] += rows[prefix + 'd' + key][use]
    check((q > 0.).all() and np.array_equal(q, q.astype('f2')), 'Invalid weight')
    return q
