"""Count reversal witnesses, not repeated appearances of a product pair."""

import numpy as np

from l1_encode import check

NAMES = ('safe', 'rescue', 'both', 'entry', 'repeat', 'necessary',
         'one', 'pairs', 'shared')


def disjoint(edges):
    """Whether two two-family edges with four distinct endpoints exist."""
    pairs = edges[edges[:, 0] != edges[:, 1]]
    if len(pairs) < 2:
        return False
    a, b = pairs[0]
    has_a = (pairs == a).any(1)
    has_b = (pairs == b).any(1)
    if (~(has_a | has_b)).any():
        return True
    # All edges touch a or b. The only possible matching now uses
    # a-X and b-Y for distinct external X and Y.
    left, right = pairs[~has_b], pairs[~has_a]
    if not len(left) or not len(right):
        return False
    return len(np.unique(np.r_[left[left != a], right[right != b]])) >= 2


def margins(rows, base, old, inc):
    l, r = rows.T
    return base[l] - base[r], old[l] - old[r], inc[l] - inc[r]


def safe(rows, base, old, inc, u, v):
    gain = np.zeros(len(u), dtype=bool)
    harm = np.zeros_like(gain)
    for start in range(0, len(rows), 256):
        prior, out, added = margins(rows[start:start + 256], base, old, inc)
        after = prior[:, None] + (added[:, v] - out[:, u])
        correct = prior[:, None] > 0.
        gain |= (~correct & (after > 0.)).any(0)
        harm |= (correct & (after <= 0.)).any(0)
    return gain & ~harm


def inventory(valid, prior, out, added, u, v, half, families):
    """Only baseline misses with an already correct opposite side."""
    check((prior <= 0.).all() and len(valid) == len(u), 'Invalid witness')
    drop = prior[:, None] - out
    won = prior[:, None] + (added[:, v] - out[:, u]) > 0.
    via = won & (drop[:, u] <= 0.)
    needed = via & ~(drop > 0.).any(1, keepdims=True)

    def count(mask):
        a, b = [mask[half == j].any(0) for j in range(2)]
        return (valid & (a | b)).any(), (valid & a & b).any()

    distinct = families[:, 0] != families[:, 1]
    via &= distinct[:, None]
    pool = via.any(1)
    pairs = disjoint(families[pool])
    shared = pairs and any(disjoint(families[via[:, j]]) for j in np.flatnonzero(via.sum(0) >= 2))
    any_win, both = count(won)
    # Half panel counts also include within-family comparisons.
    entry, repeat = count(won & (drop[:, u] <= 0.))
    return np.array([valid.any(), any_win, both, entry, repeat, count(needed)[1],
                     pool.any(), pairs, shared], dtype=bool)


def summary(records, links):
    groups = np.array([k for k, _ in records])
    flags = np.stack([v for _, v in records])
    result = {}
    for name, use in zip(NAMES, flags.T, strict=True):
        g = np.unique(groups[use])
        result[name] = [int(use.sum()), len(g), len(np.unique(links[g]))]
    return result


def ready(x):
    return x[0] >= 25 and x[2] >= 10
