"""Exact choice sets and removal-conditional controls, not a learned policy."""

import numpy as np

from l1_encode import check

RULES = ('first', 'ties', 'positive', 'null', 'same')


def effects(base, delta, sign):
    """Columns are net, changed margin, changed order, strict wins lost."""
    old = sign[:, None] * base[:, None]
    new = sign[:, None] * (base[:, None] + delta)
    return np.column_stack(((new > 0.).sum(0) - (old > 0.).sum(),
                            (new != old).sum(0),
                            (np.sign(new) != np.sign(old)).sum(0),
                            ((new <= 0.) & (old > 0.)).sum(0)))


def ledger(rows, strict, base, teacher, old, inc, u, v, seed):
    check(np.isin(strict, rows).all(), 'Mixed pools')
    labels = teacher[rows]
    check(np.isfinite(labels).all(), 'Teacher')
    perm = np.random.default_rng(seed).permutation(labels)
    i, j = np.triu_indices(len(rows), 1)
    a, b = rows[i], rows[j]
    l, r = strict.T

    def count(left, right, signs):
        acc = np.zeros((len(u), 4), dtype=np.int64)
        for start in range(0, len(left), 256):
            s = slice(start, start + 256)
            x, y = left[s], right[s]
            delta = (inc[x] - inc[y])[:, v] - (old[x] - old[y])[:, u]
            acc += effects(base[x] - base[y], delta, signs[s])
        return acc

    return dict(teacher=count(a, b, np.sign(labels[i] - labels[j])),
                shuffle=count(a, b, np.sign(perm[i] - perm[j])),
                matched=count(l, r, np.sign(teacher[l] - teacher[r])),
                human=count(l, r, np.ones(len(l))))


def overlap(left, right):
    l, r = left[:, 0], right[:, 0]
    both = (l > 0) & (r > 0)
    safe = (left[:, 3] == 0) & (right[:, 3] == 0)
    top = (l == l.max(initial=0)) & (r == r.max(initial=0))
    n = int((l > 0).any()) + int((r > 0).any())
    return np.array([n == 0, n == 1, n == 2, both.any(), (both & top).any(),
                     (both & safe).any()], dtype=int)


def direction(source, target, u):
    cost, value = source[:, 0], target[:, 0]
    check(len(cost) == len(value) == len(u), 'Candidate drift')
    if not (cost > 0).any():
        return None
    top = cost == cost.max()
    hits = np.column_stack((value > 0, value < 0, value))
    # Match the whole distribution of removals, not just the first one.
    denom = np.bincount(u)[u]
    prob = np.bincount(u, weights=top)[u] / denom / top.sum()
    check(np.isclose(prob.sum(), 1.), 'Conditional null')
    table = np.array([hits[cost.argmax()], hits[top].mean(0), hits[cost > 0].mean(0),
                      hits.mean(0), prob @ hits])
    return (int(top.sum()), int((value[top] > 0).any()), table)


def report(rows):
    active = [(g, x) for g, x in rows if x is not None]
    if not active:
        return dict(n=0)
    groups, obs = zip(*active, strict=True)
    _, index, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    table = np.stack([x[2] for x in obs])
    mass = 1. / sizes[index]
    return dict(n=len(obs), groups=len(sizes), ties=sum(x[0] > 1 for x in obs),
                available=sum(x[1] for x in obs), width=sum(x[0] for x in obs),
                mean=table.mean(0).tolist(),
                component=np.average(table, axis=0, weights=mass).tolist())


def passed(full, outside):
    for x in (full.get('mean'), full.get('component'), outside.get('mean')):
        if x is None:
            return False
        _, top, _, null, match = x
        if top[2] <= max(0., null[2], match[2]) or top[0] <= match[0]:
            return False
    return True
