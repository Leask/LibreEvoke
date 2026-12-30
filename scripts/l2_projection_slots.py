"""Exact binary rank changes by opponent class on a fixed support."""

from math import comb

import numpy as np

from l1_encode import check
from l2_answer_metrics import CUM, WEIGHT

CLASSES = ('Judged', 'Bank', 'Outside')
HORIZON = 100


def occupancy(tied, position, others):
    """Count opponents before a given positive in a random tie order."""
    if not 0 <= position < tied or others < 0:
        raise ValueError('Bad tie block')
    if others == 0:
        return np.ones(1)
    total = comb(tied + others, tied)
    return np.array([comb(j + position, position) *
                     comb(others - j + tied - position - 1, tied - position - 1) / total
                     for j in range(min(others + 1, HORIZON))])


def slots(scores, ids, grades, bank):
    """Tabulate order statistics, not the identities of positive hits."""
    check(set(grades) <= {1, 3} and np.count_nonzero(grades == 3) > 0, 'Binary')
    check(bank[ids].all() and len(np.unique(ids)) == len(ids), 'Missing or duplicate judgment')
    kind = np.where(bank, 1, 2)
    kind[ids] = np.where(grades == 3, 3, 0)
    hits = np.sort(scores[ids[grades == 3]])[::-1]
    out = []
    for k, s in enumerate(hits):
        if s <= 0.:
            out.append(None)
            continue
        before = np.bincount(kind[scores > s], minlength=4)
        equal = np.bincount(kind[scores == s], minlength=4)
        out.append((before[:3], equal[:3], int(equal[3]), k - int(before[3])))
    return out


def distribution(slot, use):
    before, equal, n, j = slot
    return int(before[use].sum()), occupancy(n, j, int(equal[use].sum()))


def exchange(a, b):
    """A state's bits select which of the three counts come from b."""
    check(len(a) == len(b) and len(a), 'Positive count')
    states = np.zeros((8, 2))
    for k, (left, right) in enumerate(zip(a, b, strict=True)):
        if left is None or right is None:
            check(left is right, 'Support changed')
            continue
        for mask in range(8):
            use = (mask & np.array([1, 2, 4])) != 0
            n, p = distribution(left, ~use)
            m, q = distribution(right, use)
            rank = k + n + m
            if rank >= HORIZON:
                continue
            prob = np.convolve(p, q)[:HORIZON - rank]
            states[mask, 1] += prob.sum()
            if rank < 10:
                d = WEIGHT[rank:rank + len(prob)]
                states[mask, 0] += prob[:len(d)] @ d
    states /= [CUM[min(len(a), 10)], len(a)]
    values = np.zeros((3, 2))
    for i, bit in enumerate((1, 2, 4)):
        for mask in range(8):
            if not mask & bit:
                values[i] += (states[mask | bit] - states[mask]) / (3 * comb(2, mask.bit_count()))
    np.testing.assert_allclose(values.sum(0), states[-1] - states[0], rtol=0., atol=1.e-12)
    return states[[0, -1]], values


def attribute(changes, groups, draws):
    count = np.bincount(groups)[draws].sum(1)
    report = {}
    for j, field in enumerate(('ndcg', 'recall')):
        total = np.abs(changes[:, :, j]).sum()
        stats = {}
        for i, name in enumerate(CLASSES):
            y = changes[:, i, j]
            sampled = np.bincount(groups, weights=y)[draws].sum(1) / count
            stats[name] = dict(mean=float(y.mean()), ci=np.quantile(sampled, [.025, .975]).tolist(),
                               share=float(abs(y).sum() / total) if total else 0.,
                               up=int((y > 1.e-9).sum()), down=int((y < -1.e-9).sum()))
        report[field] = stats
    return report


def decision(report):
    def dominant(x):
        return x['share'] > .5 and x['ci'][0] > 0.

    for name in CLASSES:
        if all(dominant(report[k]['ndcg'][name]) for k in ('Amplitude', 'Direction')):
            return name
    return 'Mixed'
