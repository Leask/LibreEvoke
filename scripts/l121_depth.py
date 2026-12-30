"""Family-disjoint active supervision with a fixed query action."""

import numpy as np

from l1_encode import check
from l117_steps import proposal, validate
from l118_sign import observe

DEPTHS = (1, 2, 4)


def matching(edges, limit=4):
    """Return indices of the lexicographically earliest maximum prefix.

    Edges are already sorted. A maximal matching's endpoints cover all
    edges and provide a cheap upper bound for stars and other sparse pools.
    """
    def search(start, used, need):
        if not need:
            return ()
        cover = set()
        candidates = []
        for i in range(start, len(edges)):
            a, b = edges[i]
            if a == b or a in used or b in used:
                continue
            candidates.append(i)
            if a not in cover and b not in cover:
                cover.update((a, b))
        if min(len(cover), len(candidates)) < need:
            return None
        for i in candidates:
            rest = search(i + 1, used.union(edges[i]), need - 1)
            if rest is not None:
                return (i, *rest)
        return None

    for size in range(min(limit, len(edges)), 0, -1):
        found = search(0, set(), size)
        if found is not None:
            return found
    return ()


def pick(allowed, row, products, family, slack):
    """Only magnitudes, unordered IDs and eligibility enter the selector."""
    a, b = np.sort(products, axis=1).T
    fa, fb = family[a], family[b]
    valid = np.flatnonzero(allowed[row] & (slack > 0.) & (fa != fb))
    order = valid[np.lexsort((b[valid], a[valid], -slack[valid], row[valid]))]
    out = np.full((len(allowed), 4), -1, int)
    displaced = np.zeros(len(allowed), bool)
    groups, starts, counts = np.unique(row[order], return_index=True, return_counts=True)
    for j, start, count in zip(groups, starts, counts):
        ids = order[start:start + count]
        edges = list(zip(fa[ids].tolist(), fb[ids].tolist()))
        idx = matching(edges)
        out[j, :len(idx)] = ids[list(idx)]
        displaced[j] = idx[0] != 0
        check(len({u for i in idx for u in edges[i]}) == 2 * len(idx), 'Family reuse')
    return out, displaced


def reveal(chosen, gap, shift):
    y = np.zeros_like(chosen, dtype=np.int8)
    take = chosen >= 0
    idx = chosen[take]
    reverse = gap[idx] - shift[idx] > 0.
    original = gap[idx] + shift[idx] > 0.
    check((original != reverse).all(), 'No strict crossing')
    y[take] = reverse.astype(int) - original
    return y


def budget(depth, linked, seed):
    rng = np.random.default_rng(seed)
    price = 4 * min(int((depth >= k).sum()) // (4 // k) for k in DEPTHS)
    priority = rng.random(len(depth))
    group_key = rng.random(int(linked.max()) + 1)
    picks = np.zeros((2, len(DEPTHS), len(depth)), bool)
    for i, k in enumerate(DEPTHS):
        idx = np.flatnonzero(depth >= k)
        order = idx[np.argsort(priority[idx])]
        count = np.zeros(len(group_key), int)
        rounds = []
        for q in order:
            rounds.append(count[linked[q]])
            count[linked[q]] += 1
        balanced = order[np.lexsort((group_key[linked[order]], rounds))]
        for j, sequence in enumerate((balanced, order)):
            picks[j, i, sequence[:price // k]] = True
            check(picks[j, i].sum() * k == price, 'Cost mismatch')
    return picks, price


def acquire(f, db, data, split, seed):
    first, second, third = split
    move = proposal(data, first)
    up, down, m = move
    for a, b in ((up, down), (down, up)):
        validate(f['q'], data['cap'], data['grid'], (a, b, m))
    obs = observe(data, second, move)
    active = (m > 0.) & (obs['count'] > 0)
    quiet = active & (obs['n'] == 0.)
    row = data['row'][third]
    ids = db['pairs'][third, 1:]
    gap = data['gap'][third]
    shift = m[row] * (data['x'][third, up[row]] - data['x'][third, down[row]])
    slack = np.abs(shift) - np.abs(gap)
    chosen, displaced = pick(quiet, row, ids, db['family'], slack)
    depth = (chosen >= 0).sum(1)
    picks, price = budget(depth, f['links'][f['group']], seed)
    y = reveal(chosen, gap, shift)
    rows = np.full_like(chosen, -1)
    valid = chosen >= 0
    rows[valid] = third[chosen[valid]]
    return dict(up=up, down=down, mass=m, active=active, quiet=quiet, rows=rows,
                depth=depth, displaced=displaced, picks=picks, price=price, y=y)


def policy(d):
    """Per-query reversal probabilities, including exact subset controls."""
    y, depth = d['y'], d['depth']
    first = y[:, 0] > 0
    check(np.array_equal(np.abs(y), np.arange(4) < depth[:, None]), 'Broken prefix')
    out = {'original': np.zeros(len(depth))}
    for k in DEPTHS:
        reverse = y[:, :k].sum(1) > 0
        out[f'all{k}'] = (depth >= k) & reverse
        for j, name in enumerate(('budget', 'flat')):
            take = d['picks'][j, DEPTHS.index(k)]
            check((depth[take] >= k).all() and k * take.sum() == d['price'], 'Allocation')
            out[f'{name}{k}'] = take & reverse
    for k in (2, 4):
        eligible = depth >= k
        out[f'first{k}'] = eligible & first
        # Strict majority with a known first sign and k-1 fair draws.
        p = .5 * first if k == 2 else np.where(first, .5, .125)
        out[f'fair{k}'] = eligible * p
    n = (y > 0).sum(1)
    four = depth == 4
    out['second4'] = four & (y[:, :2].sum(1) > 0)
    out['random1'] = four * n / 4.
    out['random2'] = four * n * (n - 1) / 12.
    return {k: v.astype(float) for k, v in out.items()}
