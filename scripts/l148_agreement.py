"""Align identical winner comparisons on reciprocal human query dyads."""

import numpy as np

from l1_encode import check


def cases(peer, queries, docs, ordinary, dual):
    reciprocal = peer[peer] == np.arange(len(peer))
    q = queries[ordinary[:, 0]]
    check(np.array_equal(q, queries[ordinary[:, 1]]), 'Different queries')
    both = reciprocal[q]
    d = docs[ordinary]
    # Product order here is winner first. Fail if a reversal slipped through.
    index = {(q[r], min(d[r]), max(d[r])): r for r in np.flatnonzero(both)}
    check(len(index) == both.sum(), 'Repeated judgment')
    pairs = []
    for (i, a, b), r in index.items():
        t = index.get((peer[i], a, b))
        if t is not None and i < peer[i]:
            check((d[r] == d[t]).all(), 'Unexcluded reversal')
            pairs.append([r, t])
    rows = np.array(pairs, int).reshape(-1, 2)
    shared = np.zeros(len(q), bool)
    shared[rows] = True
    i, j = queries[dual[:, ::2]].T
    flip = (peer[i] == j) & (peer[j] == i)
    return dict(same=shared, other=both & ~shared, solo=~both), rows, flip


def summarize(m, labels, keep):
    win = (m > 0.).all(1)
    loss = (m < 0.).all(1)
    net = win.astype(int) - loss
    ids, inv = np.unique(labels, return_inverse=True)
    selected = np.isin(ids, keep)

    def macro(v):
        x = np.bincount(inv, v) / np.bincount(inv)
        return float(x[selected].mean()) if selected.any() else None

    return dict(n=len(win), total=int(win.sum()), net=int(net.sum()),
                dyads=len(ids), common=int(selected.sum()), joint=macro(win), signed=macro(net))


def partition(base, new, subsets):
    check((np.sum(list(subsets.values()), axis=0) == 1).all(), 'Not disjoint')
    return {k: [int(r.sum()), int((r & new & ~base).sum()), int((r & base & ~new).sum())]
            for k, r in subsets.items()}
