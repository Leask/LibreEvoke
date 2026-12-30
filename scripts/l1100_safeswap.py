"""Construct one privileged, preference-safe exchange action per query."""

import numpy as np
from scipy.sparse import csr_matrix

from l1_encode import check


def choose(margin, n, companion, outgoing, incoming, cost, mode):
    check(mode in ('swap', 'free', 'drop'), 'Mode')
    check(len(companion) == n and len(margin) == len(outgoing) == len(incoming), 'Shape')
    check(cost.shape == (outgoing.shape[1], incoming.shape[1]), 'DF')
    if mode == 'drop':
        incoming = np.zeros((len(margin), 1))
        cost = np.zeros((outgoing.shape[1], 1), dtype=int)
    legal = cost <= 0 if mode == 'swap' else np.ones_like(cost, dtype=bool)
    moves = []
    for _ in range(4):
        i, j = np.where(legal)
        bad = np.flatnonzero(margin[:n] <= 0.)
        if not len(bad) or not len(i):
            break
        lift = margin[bad, None] - outgoing[bad][:, i] + incoming[bad][:, j]
        helps = lift > 1.e-10
        total = helps.sum(0)
        both = helps[companion[bad]].sum(0)
        valid = np.flatnonzero(total > 0)
        if not len(valid):
            break
        keep = np.flatnonzero(margin > 0.)
        x, y = i[valid], j[valid]
        ok = margin[keep, None] - outgoing[keep][:, x] + incoming[keep][:, y]
        valid = valid[(ok > 1.e-10).all(0)]
        if not len(valid):
            break
        order = np.lexsort((valid, cost[i[valid], j[valid]], -total[valid], -both[valid]))
        k = valid[order[0]]
        a, b = int(i[k]), int(j[k])
        margin = margin - outgoing[:, a] + incoming[:, b]
        legal[a] = False
        if mode != 'drop':
            legal[:, b] = False
        moves.append((a, b))
    return moves


def rebuild(q, weak, col, val, picks, drop):
    before = np.diff(q.indptr)
    check(np.all(before == 64) and len(picks) == q.shape[0], 'Source')
    values = q.data.copy()
    rows, indices, added = [], [], []
    for i, moves in enumerate(picks):
        for a, b in moves:
            slot = q.indptr[i] + weak[i, a]
            check(values[slot] > 0., 'Reused removal')
            values[slot] = 0.
            if not drop:
                check(val[i, b] > 0., 'Invalid tail')
                rows.append(i)
                indices.append(col[i, b])
                added.append(val[i, b])
    out = q.copy()
    out.data = values
    out.eliminate_zeros()
    if added:
        out += csr_matrix((added, (rows, indices)), shape=q.shape, dtype=out.dtype)
    out.sort_indices()
    expected = before - (np.array(list(map(len, picks))) if drop else 0)
    check(np.array_equal(np.diff(out.indptr), expected), 'Duplicate or lost atom')
    check(np.array_equal(out.data, out.data.astype('e')), 'Precision')
    return out
