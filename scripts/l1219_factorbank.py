"""Factorial sensitivity, not model selection."""

import numpy as np

from l1_encode import check
from l1216_companions import basis, companions, transfer

CELLS = ('ee', 'ej', 'je', 'jj')
EDGES = dict(bank=(('ee', 'ej'), ('je', 'jj')), weight=(('ee', 'je'), ('ej', 'jj')))


def cross(banks, params, ids, w):
    out = {}
    for name, bank in banks.items():
        f = basis(w, companions(ids, bank, False))['full']
        for source, beta in params.items():
            priority = f @ beta
            out[source + name] = np.stack([transfer(*r)[0] for r in zip(ids, w, priority, strict=True)])
    check(set(out) == set(CELLS), 'Missing conditions')
    for step in out.values():
        check(np.array_equal(abs(step).sum(1), abs(out['ee']).sum(1)), 'Budget')
        check(np.array_equal(w + step, (w + step).astype('e')), 'Stored')
    return out


def breakdown(values):
    a, b, c, d = (np.asarray(values[k], dtype=float) for k in CELLS)
    x = ((b - a) + (d - c)) / 2
    y = ((c - a) + (d - b)) / 2
    check(np.max(abs(x + y - (d - a))) < 1.e-10, 'Closure')
    return dict(bank=x.tolist(), weight=y.tolist(), interaction=(a - b - c + d).tolist())


def contrasts(rows, links, scores, steps):
    """A tie on one side is neither two wins nor two losses."""
    def verdict(s):
        diff = s[rows[:, ::2]] - s[rows[:, 1::2]]
        win = (diff > 0).all(1)
        return win, win.astype(int) - (diff < 0).all(1)

    states = {k: verdict(scores[k]) for k in CELLS}

    def edge(a, b):
        u, v = steps[a].astype(float), steps[b].astype(float)
        den = abs(u).sum(1) + abs(v).sum(1)
        dist = np.divide(abs(u - v).sum(1), den, where=den > 0, out=np.zeros_like(den))
        wa, pa = states[a]
        wb, pb = states[b]
        return dict(distance=float(dist.mean()), identical=int((dist == 0.).sum()),
                    changes=int((wa != wb).sum()), links=len(np.unique(links[wa != wb])),
                    net_changes=int((pa != pb).sum()), lost=int((wa & ~wb).sum()), fixed=int((wb & ~wa).sum()))

    return {key: [edge(*r) for r in pairs] for key, pairs in EDGES.items()}


def verdict(scopes):
    def sums(group, factor, field):
        return sum(r[field] for r in group[factor])

    for x, y in [('bank', 'weight'), ('weight', 'bank')]:
        if all(sums(g, x, k) > sums(g, y, k) for g in scopes.values() for k in ('distance', 'changes', 'links')):
            return x
    return 'mixed'
