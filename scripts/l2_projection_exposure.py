"""Exposure to actual positive crossings; not causal metric attribution."""

import numpy as np

from l1_encode import check
from l2_answer_metrics import CUM, WEIGHT
from l2_projection_mine import ARMS
from l2_projection_slots import occupancy

FIELDS = ('ndcg', 'recall')
METHODS = (*ARMS, 'Available', 'Outside')


def credits(scores, pos):
    """Expected discount and top-100 probability of each positive slot."""
    hits = np.sort(scores[pos])[::-1]
    credit = np.zeros((len(hits), 2))
    ties = []
    for k, value in enumerate(hits):
        p = int((hits == value).sum())
        j = k - int((hits > value).sum())
        ties.append((j + 1) / (p + 1))
        if value <= 0.:
            continue
        rank = int((scores > value).sum()) + j
        if rank < 100:
            prob = occupancy(p, j, int((scores == value).sum()) - p)[:100 - rank]
            credit[k, 1] = prob.sum()
            if rank < 10:
                d = WEIGHT[rank:rank + len(prob)]
                credit[k, 0] = prob[:len(d)] @ d
    return credit / [CUM[min(len(hits), 10)], len(hits)], hits, ties


def changes(before, after, known, pos):
    """Yield aligned, unjudged precedence shifts, conditional on a slot change."""
    (a, av, at), (b, bv, bt) = [credits(x, pos) for x in (before, after)]
    for j, diff in enumerate(b - a):
        if abs(diff).max() < 1.e-14:
            continue
        delta = np.where(before == av[j], at[j], before > av[j])
        delta -= np.where(after == bv[j], bt[j], after > bv[j])
        delta[known] = 0.
        for metric in np.flatnonzero(abs(diff) >= 1.e-14):
            x = np.maximum(delta * np.sign(diff[metric]), 0.)
            ids = np.flatnonzero(x)
            weight = x[ids] / x[ids].sum() if len(ids) else x[ids]
            yield metric, abs(diff[metric]), ids, weight


def exposure(events, slates, safe, bank):
    # Last two columns are reachable mass and unassignable mass respectively.
    total = np.zeros((2, len(METHODS) + 2))
    for metric, scale, ids, weight in events:
        if not len(ids):
            total[metric, -1] += scale
            continue
        masks = [np.stack([np.isin(ids, row) for row in slates[k]]) for k in ARMS]
        fractions = [float(mask.mean(0) @ weight) for mask in (*masks, safe[:, ids], ~bank[None, ids])]
        total[metric, :-1] += scale * np.array([*fractions, 1.])
    check((total[:, :3] <= total[:, 3:4] + 1.e-12).all(), 'Safety bound')
    return total


def ratios(table, groups, draws):
    out = {}
    for j, metric in enumerate(FIELDS):
        values = table[:, j]
        mass = values[:, -2]
        denom = np.bincount(groups, weights=mass)[draws].sum(1)
        valid = denom > 0.
        stats = dict(topics=int((mass > 0.).sum()), mass=float(mass.sum()),
                     unassigned=float(values[:, -1].sum()), empty=int((~valid).sum()))
        if valid.any():
            columns = dict(zip(METHODS, values.T[:-2], strict=True))
            for key in ('Head', 'Band'):
                columns[key + 'Bank'] = columns[key] - columns['Bank']
            columns['BandHead'] = columns['Band'] - columns['Head']
            for k, x in columns.items():
                sample = np.bincount(groups, weights=x)[draws].sum(1)[valid] / denom[valid]
                stats[k] = dict(ratio=float(x.sum() / mass.sum()), ci=np.quantile(sample, [.025, .975]).tolist())
        out[metric] = stats
    return out


def route(report):
    def passes(name, x):
        return (x['mass'] > 0. and x[name]['ratio'] >= .50 and x[name + 'Bank']['ratio'] >= .25
                and x[name + 'Bank']['ci'][0] > 0.)

    if not all(passes('Head', x['ndcg']) for x in report.values()):
        return 'Stop'
    if all(passes('Band', x['ndcg']) and x['ndcg']['BandHead']['ratio'] >= -.05
           and x['recall']['mass'] > 0. and x['recall']['BandHead']['ratio'] >= .10 for x in report.values()):
        return 'Band'
    return 'Head'
