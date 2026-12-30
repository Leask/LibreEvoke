"""Counterbalance two disjoint batches of human judgments at equal exposures."""

import numpy as np

from l2_metrics import delta

ARMS = ('AA', 'AB', 'BA', 'BB')
BROAD = ('AB', 'BA')


def cohorts(grade, sizes, original):
    if len(sizes) != 1536 or sizes.sum() != len(grade) or (sizes <= 0).any():
        raise ValueError('FIT bounds')
    rows, pairs = [], []
    for i, (n, b) in enumerate(zip(sizes, sizes.cumsum(), strict=True)):
        y = grade[b - n:b]
        if np.unique(y).size > 1:
            rows.append((i, int(b - n), int(b)))
            pairs.append(int((y[:, None] > y).sum()))
    if rows[:199] != list(map(tuple, original)) or len(rows) != 1181:
        raise ValueError('Different strict rows')
    data = {}
    for name, start, titles, comparisons in [('A', 0, 3665, 19861), ('B', 199, 3390, 14967)]:
        group = rows[start:start + 199]
        if (sum(b - a for _, a, b in group) != titles
                or sum(pairs[start:start + 199]) != comparisons):
            raise ValueError('Changed support')
        data[name] = group
    return data


def contrast(rows):
    if len({v.shape for v in rows}) != 1 or len(rows) != 4:
        raise ValueError('Mismatched endpoints')
    keep = np.isfinite(rows[0])
    if not keep.any() or any(not np.array_equal(keep, np.isfinite(v)) for v in rows):
        raise ValueError('Mismatched denominators')
    aa, ab, ba, bb = (v[keep] for v in rows)
    return dict(n=int(keep.sum()), overall=delta((ab + ba) / 2, (aa + bb) / 2),
                after_a=delta(ab, aa), after_b=delta(ba, bb))


def decide(stats, work, rows):
    effects = {k: contrast([rows[a][i] for a in ARMS])
               for i, k in enumerate(('coverage', 'ndcg', 'strict'))}
    n = effects['ndcg']
    refs = ('zero', 'C')
    checks = dict(
        primary=n['overall']['mean'] >= .001 and n['overall']['ci'][0] > .0,
        directions=min(n[k]['mean'] for k in ('after_a', 'after_b')) >= 0.,
        gain=sum(stats[a]['ndcg'] for a in BROAD) / 2 >= .001 + max(stats[k]['ndcg'] for k in refs),
        retention=min(stats[a][m] - stats[k][m] for a in BROAD for k in refs
                      for m in ('strict', 'known_e_100')) >= -.002,
        cost=max(work[a][m] / work['zero'][m] for a in BROAD for m in ('count', 'mean', 'p95')) <= 1.02)
    return dict(effects=effects, checks=checks, advance=all(checks.values()))
