"""Project global family exclusions back to two fixed reference banks."""

from collections import Counter

import numpy as np

from l1_encode import check
from l122_catalog import clusters

PILOT = 32
FLOOR = 4096
REASONS = ('other_locale', 'graph', 'small', 'nontrain', 'mixed_id', 'repeated')


def quarantine(banks, family, excluded):
    """Do not leave either representative of a repeated component."""
    check(len(banks) == 2 and len(banks[0]) == len(banks[1]), 'Shape')
    ids = np.array([[family[p] for p in row] for row in banks], dtype='i')
    freq = Counter(ids.ravel().tolist())
    bits = np.zeros_like(ids)
    for i, rows in enumerate(banks):
        for j, p in enumerate(rows):
            k = family[p]
            bits[i, j] = excluded.get(k, 0) | (32 if freq[k] > 1 else 0)
    m = int((bits == 0).sum(1).min())
    keep = np.stack([np.flatnonzero(row == 0)[:m] for row in bits]).astype('i')
    check(np.unique(np.take_along_axis(ids, keep, axis=1)).size == 2 * m, 'Shared family')
    return dict(family=ids, flags=bits, keep=keep)


def closure(records, banks, forbidden, wanted, inventory):
    rows, titles, colors = [], [], []
    foreign = set()
    for loc, p, title, color in records:
        rows.append((loc, p))
        titles.append((title or '')[:500])
        colors.append(color)
        if loc != 'us':
            foreign.add(p)
    check(len(rows) == inventory['records'] == len(set(rows)), 'Catalog')
    groups = clusters(titles, colors)
    check(len(set(groups)) == inventory['components'], 'Closure')
    selected = set(banks[0] + banks[1])
    family, blocked, seen = {}, {}, set()
    for (loc, p), g in zip(rows, groups, strict=True):
        if loc == 'us':
            if p in selected:
                family[p] = g
            bits = forbidden.get(p, 0) | (16 if p in foreign else 0)
        else:
            bits = 1
            if (loc, p) in wanted:
                check(g == wanted[loc, p], 'Family changed')
                seen.add(g)
        if bits:
            blocked[g] = blocked.get(g, 0) | bits
    check(set(family) == selected and len(seen) == len(wanted), 'Missing identity')
    us = {g for (loc, _), g in zip(rows, groups, strict=True) if loc == 'us'}
    check(us.isdisjoint(seen), 'US family in destination')
    return quarantine(banks, family, blocked)


def summary(saved):
    flags = saved['flags']
    reasons = {k: ((flags & (1 << j)) != 0).sum(1).tolist() for j, k in enumerate(REASONS)}
    n = saved['keep'].shape[1]
    return dict(kept=n, available=(flags == 0).sum(1).tolist(), reasons=reasons,
                passed=n >= FLOOR)
