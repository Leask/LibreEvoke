"""Positive-edge difference constraints on historical document scores."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from l1_encode import check

EPS = 1.e-10
LEVELS = ('dual', 'agree', 'ordinary')
FIELDS = ('feasible', 'direct', 'path', 'border')


def protected(keys, values, rows):
    a, b = rows[:, ::2].ravel(), rows[:, 1::2].ravel()
    margin = values[a] - values[b]
    keep = margin > 0.
    check(np.array_equal(keys[a, 0], keys[b, 0]), 'Query mismatch')
    return np.column_stack([keys[a[keep], 1], keys[b[keep], 1]]), margin[keep]


def graph(edges, lengths, n):
    check((lengths > 0.).all(), 'Nonpositive edge')
    unique, inv = np.unique(edges, axis=0, return_inverse=True)
    bound = np.full(len(unique), np.inf)
    np.minimum.at(bound, inv.ravel(), lengths)
    return csr_matrix((bound, tuple(unique.T)), shape=(n, n))


def candidates(keys, scores, rows):
    check(np.array_equal(keys[rows, 1], keys[rows[:, ::-1], 1]), 'Not opposing')
    gaps = scores[rows[:, ::2]] - scores[rows[:, 1::2]]
    live = (gaps > 0.).all(1)
    total = gaps.sum(1)
    keep = (~live) & (total > EPS)
    ids = np.flatnonzero(keep)
    side = np.argmin(gaps[ids], axis=1)
    ix = rows[ids, 2 * side]
    jx = rows[ids, 2 * side + 1]
    need = scores[jx] - scores[ix]
    check((need >= 0.).all(), 'Already won')
    stats = dict(n=len(rows), live=int(live.sum()), isolated=len(ids),
                 borderline=int(((~live) & (np.abs(total) <= EPS)).sum()))
    return ids, keys[jx, 1], keys[ix, 1], need, stats


def bounds(g, src, dst, need):
    if not len(src):
        return np.zeros(0, dtype=bool), np.zeros(0), dict.fromkeys(FIELDS, 0)
    direct = np.asarray(g[src, dst]).ravel()
    check((direct > 0.).all(), 'No opposite side')
    dist = np.zeros(len(src))
    nodes = np.unique(src)
    for start in range(0, len(nodes), 32):
        batch = nodes[start:start + 32]
        values = dijkstra(g, indices=batch, directed=True)
        active = np.isin(src, batch)
        dist[active] = values[np.searchsorted(batch, src[active]), dst[active]]
    check((dist <= direct + EPS).all() and (dist > 0.).all(), 'Distance')
    ok = dist > need + EPS
    block = (dist < need - EPS) & (abs(direct - need) > EPS)
    border = ~(ok | block)
    single = block & (direct < need - EPS)
    path = block & ~single
    counts = dict(feasible=int(ok.sum()), border=int(border.sum()),
                  direct=int(single.sum()), path=int(path.sum()))
    check(sum(counts.values()) == len(src), 'Partition')
    return ok, dist, counts


def witness(g, src, dst, need, dist, ok):
    n, group = connected_components(g, directed=False)
    check(np.array_equal(group[src], group[dst]), 'Disconnected target')
    active = np.flatnonzero(ok)
    if not len(active):
        return np.zeros(g.shape[0]), active
    pair = np.c_[src[active], dst[active]]
    _, inv, counts = np.unique(pair, axis=0, return_inverse=True, return_counts=True)
    order = np.lexsort((dst[active], src[active], need[active], -counts[inv.ravel()]))
    ranked = active[order]
    blocks, first = np.unique(group[src[ranked]], return_index=True)
    chosen = ranked[first]
    distance = dijkstra(g, indices=src[chosen], min_only=True, directed=True)
    cap = np.zeros(n)
    cap[blocks] = dist[chosen]
    scale = np.zeros(n)
    scale[blocks] = .5 * (1. + need[chosen] / dist[chosen])
    offset = scale[group] * np.minimum(distance, cap[group])
    a, b = g.nonzero()
    check(np.all(offset[b] - offset[a] < g.data), 'Protection failed')
    check(np.all(offset[dst[chosen]] - offset[src[chosen]] > need[chosen]), 'Target missed')
    return offset, chosen


def analyze(keys, scores, tasks, n):
    ids, src, dst, need, stats = candidates(keys, scores, tasks['dual'])
    edges, lengths = [], []
    history = {}
    prior = np.ones(len(ids), dtype=bool)
    for level in LEVELS:
        pair, margin = protected(keys, scores, tasks[level])
        edges.append(pair)
        lengths.append(margin)
        g = graph(np.vstack(edges), np.concatenate(lengths), n)
        ok, dist, counts = bounds(g, src, dst, need)
        check(not (ok & ~prior).any(), 'Relaxation')
        prior = ok
        history[level] = dict(**counts, edges=int(g.nnz))
    offset, chosen = witness(g, src, dst, need, dist, ok)
    shifted = scores + offset[keys[:, 1]]
    gain = {}
    for task, rows in tasks.items():
        i, j = rows[:, ::2], rows[:, 1::2]
        before = scores[i] > scores[j]
        after = shifted[i] > shifted[j]
        check(not (before & ~after).any(), 'Lost a correct side')
        gain[task] = int(after.all(1).sum() - before.all(1).sum())
        if task == 'dual':
            check(after[ids[chosen]].all(), 'Target replay')
    check(len(chosen) <= gain['dual'] <= counts['feasible'] + counts['border'] + stats['borderline'],
          'Witness bounds')
    return dict(**stats, protection=history, targeted=len(chosen), gain=gain)
