"""Contraction of protected margins by shared document signatures."""

import numpy as np
from scipy.sparse.csgraph import dijkstra

from l1_encode import check
from l1167_offsetgraph import EPS, LEVELS, bounds, candidates, graph, protected

SEED = 116801
DRAWS = 7
ARMS = ('top', 'pair')
FIELDS = ('nodes', 'singletons', 'eligible', 'feasible', 'shared')


def signatures(doc, ids):
    codes = np.empty((len(ids), 2), dtype=int)
    for i, row in enumerate(ids):
        sl = slice(doc.indptr[row], doc.indptr[row + 1])
        terms, weights = doc.indices[sl], doc.data[sl]
        check(len(terms) >= 2 and (weights > 0.).sum() >= 2, 'Short document')
        codes[i] = terms[np.lexsort((terms, -weights))[:2]]
    return codes


def assign(codes):
    _, index, count = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
    return index.ravel(), count


def shuffle(index, count, rng):
    out = index.copy()
    ix = np.flatnonzero(count[index] > 1)
    out[ix] = rng.permutation(index[ix])
    check(np.array_equal(np.bincount(out), count), 'Bucket size')
    return out


def can_fix(g, src, dst, need):
    answer = np.zeros(len(src), dtype=bool)
    nodes = np.unique(src[src != dst])
    for start in range(0, len(nodes), 32):
        batch = nodes[start:start + 32]
        ix = np.flatnonzero(np.isin(src, batch) & (src != dst))
        limit = float(need[ix].max() + 2. * EPS)
        dist = dijkstra(g, directed=True, indices=batch, limit=limit)
        answer[ix] = dist[np.searchsorted(batch, src[ix]), dst[ix]] > need[ix] + EPS
    return answer


def study(doc, keys, scores, tasks, fold, expected):
    refs = np.unique(np.concatenate([rows.ravel() for rows in tasks.values()]))
    ids = np.unique(keys[refs, 1])
    local = keys.copy()
    local[refs, 1] = np.searchsorted(ids, keys[refs, 1])
    codes = signatures(doc, ids)
    _, src, dst, need, stats = candidates(local, scores, tasks['dual'])
    data = [protected(local, scores, tasks[k]) for k in LEVELS]
    edges = np.vstack([pair for pair, _ in data])
    lengths = np.concatenate([value for _, value in data])
    g = graph(edges, lengths, len(ids))
    ok, _, counts = bounds(g, src, dst, need)
    check(dict(**counts, edges=g.nnz) == expected['protection']['ordinary'], 'Graph replay')
    check(stats['isolated'] == expected['isolated'], 'Targets')
    check(np.array_equal(ok, can_fix(g, src, dst, need)), 'Bounded replay')
    result = {}
    for j, name in enumerate(ARMS):
        rng = np.random.default_rng(SEED + fold * 10 + j)
        index, count = assign(codes[:, :j + 1])
        shared = (count[index[src]] > 1) & (count[index[dst]] > 1)
        values = []
        for rep in range(DRAWS + 1):
            tie = shuffle(index, count, rng) if rep else index
            pairs = tie[edges]
            keep = pairs[:, 0] != pairs[:, 1]
            compressed = graph(pairs[keep], lengths[keep], len(count))
            feasible = can_fix(compressed, tie[src], tie[dst], need)
            check(not (feasible & ~ok).any(), 'Unexpected new rescue')
            values.append([int(feasible.sum()), int((feasible & shared).sum())])
        result[name] = dict(nodes=len(count), singletons=int((count == 1).sum()), eligible=int((ok & shared).sum()),
                            feasible=values[0][0], shared=values[0][1], draws=values[1:])
    return dict(n=len(ids), possible=int(ok.sum()), results=result)


def pool(history, outside):
    rows = [r for k, r in history.items() if not outside or k != '0']
    n = sum(r['possible'] for r in rows)
    out = {}
    for key in ARMS:
        values = [r['results'][key] for r in rows]
        obs = {k: sum(v[k] for v in values) for k in FIELDS}
        draws = np.sum([v['draws'] for v in values], axis=0)
        passed = 2 * obs['shared'] >= n and obs['shared'] > draws[:, 1].max()
        out[key] = dict(**obs, possible=n, null=draws.tolist(), passed=bool(passed))
    return out
