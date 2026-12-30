"""In-pool negative control for learned document support (offline only)."""

from collections import Counter

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import connected_components

from l3_posting_work import support
from l3_supply import require


def cycles(graph, seed):
    """Greedy edge-disjoint cycles, not a uniform sample or a maximum."""
    order = np.random.default_rng(seed)
    n = graph.shape[0]
    neighbors = graph.indices.copy()
    cursor = graph.indptr[:-1].copy()
    end = graph.indptr[1:]
    position = np.full(n, -1, np.int64)
    for lo, hi in zip(cursor, end, strict=True):
        if hi - lo > 1:
            order.shuffle(neighbors[lo:hi])
    path = []
    for root in order.permutation(n):
        if cursor[root] == end[root]:
            continue
        path.append(root)
        position[root] = 0
        while path:
            i = path[-1]
            if cursor[i] == end[i]:
                position[path.pop()] = -1
                continue
            j = neighbors[cursor[i]]
            cursor[i] += 1
            if position[j] < 0:
                position[j] = len(path)
                path.append(j)
                continue
            # Only consume this cycle. Popped vertices may still have
            # unused outgoing edges and can return on a different path.
            first = position[j]
            yield path[first:]
            while len(path) > first + 1:
                position[path.pop()] = -1


def mask(x):
    return csr_matrix((np.ones(x.nnz, dtype=np.int8), x.indices.copy(),
                       x.indptr.copy()), shape=x.shape)


def residual(old, picked, pool):
    """Rows to unused allowed keys; added keys to rows. Old keys excluded."""
    base, chosen, possible = map(mask, (old, picked, pool))
    both = base.maximum(chosen)
    require(both.multiply(possible).nnz == both.nnz, 'Outside candidate pool')
    added = chosen - chosen.multiply(base)
    spare = possible - both
    # An inactive key has no outgoing edge; an unchanged row has no
    # incoming edge. Neither can be part of any circulation.
    spare.data *= np.bincount(added.indices, minlength=old.shape[1])[spare.indices] > 0
    spare.data *= np.repeat(np.diff(added.indptr) > 0, np.diff(spare.indptr))
    spare.eliminate_zeros()
    graph = bmat([[None, spare], [added.T, None]], format='csr')
    graph.sort_indices()
    return graph, added


def control(old, picked, pool, queries, seed):
    """Only changed document rows are needed, but all their keys are required.

    Inputs are canonical positive CSR matrices over the same vocabulary.
    Pool is the preselection support including the old keys. Keep all original
    deletions, retained entries and their selected weights. Incoming keys
    inherit the displaced slot's amplitude, not the candidate's amplitude.
    """
    require(old.shape == picked.shape == pool.shape and queries.shape[1] == old.shape[1], 'Shape')
    for x in (old, pool):
        support(x)
    df, qf = support(picked), support(queries)
    for x in (old, picked, pool, queries):
        require(np.all(x.data > 0), 'Positive entries')
    require(np.array_equal(old.indptr, picked.indptr), 'Row budget')
    graph, added = residual(old, picked, pool)
    _, labels = connected_components(graph, directed=True, connection='strong')
    rows = old.shape[0]
    keys = added.indices
    row_labels = np.repeat(labels[:rows], np.diff(added.indptr))
    movable = row_labels == labels[rows + keys]
    out = picked.copy()
    counts = Counter()
    moved = np.zeros(old.shape[1], dtype=np.int64)
    for loop in cycles(graph, seed):
        require(len(loop) % 2 == 0 and len(loop) >= 4, 'Invalid cycle')
        counts[len(loop) // 2] += 1
        for i, r in enumerate(loop):
            if r >= rows:
                continue
            source = loop[i - 1] - rows
            dest = loop[(i + 1) % len(loop)] - rows
            lo, hi = picked.indptr[r:r + 2]
            p = lo + np.searchsorted(picked.indices[lo:hi], source)
            require(p < hi and out.indices[p] == source, 'Repeated move')
            out.indices[p] = dest
            moved[source] += 1
    out.has_sorted_indices = False
    out.sort_indices()
    require(np.array_equal(support(out), df), 'DF drift')
    require(np.array_equal(out.indptr, picked.indptr), 'Row drift')
    now, before, base = mask(out), mask(picked), mask(old)
    require(now.multiply(mask(pool)).nnz == out.nnz, 'Illegal move')
    changed = before - before.multiply(now)
    require(changed.nnz == moved.sum() and changed.multiply(base).nnz == 0, 'Retention')
    require((now - now.multiply(before)).multiply(base).nnz == 0, 'Resurrected key')
    potential = np.bincount(keys[movable], minlength=len(df))
    require(np.all(moved <= potential), 'Infeasible move')
    return out, dict(added=int(added.nnz), movable=int(movable.sum()), moved=int(moved.sum()),
                     visits=int(qf[keys].sum()), movable_visits=int(qf @ potential),
                     moved_visits=int(qf @ moved), cycles={int(k): v for k, v in sorted(counts.items())})
