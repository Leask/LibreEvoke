"""Query-side evidence for a legal one-atom support change."""

import numpy as np

from l1_encode import check

HEADS = ('learned', 'misplaced', 'static')
ARMS = (*HEADS, 'baseline', 'permuted', 'neighbor', 'remove')
SEED = 110104


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.e-12)


def anchors(mass, weak):
    keep = np.ones(64, dtype=bool)
    keep[weak] = False
    check(keep.sum() == 48, 'Anchor inventory')
    w = mass[:64][keep].astype(float)
    return np.flatnonzero(keep), w / w.sum()


def pack(x, vectors, keys, order):
    a, b = order[:16], order[16:]
    return x[a], x[b], vectors[a] @ vectors[b].T, keys[a, None] == keys[b]


def evidence(i, weak, slots, mass, origin, stats, hidden, basis):
    top, share = anchors(mass, weak)
    live = np.flatnonzero(mass[64:] > 0.)
    check(np.array_equal(live, np.arange(len(live))), 'Non-contiguous reserve')
    both = np.r_[weak, 64 + live]
    loc = origin[both]
    check(np.all(loc >= 0) and np.all(origin[top] >= 0), 'Missing peak')
    overlap = (loc[:, None] == origin[top]) @ share
    attr = np.column_stack((stats[both], overlap))
    vectors = unit(hidden[loc].astype(float))
    rng = np.random.default_rng(SEED + int(i))
    order = np.arange(len(both))
    wrong = np.r_[rng.permutation(order[:16]), rng.permutation(order[16:])]

    profile = basis[slots[both]] @ basis[slots[top]].T
    near = np.argmax(profile, axis=1)
    cols = np.column_stack((profile.mean(1), profile.std(1), profile.min(1),
                            profile.max(1), np.partition(profile, -2, axis=1)[:, -2],
                            share[near]))
    return dict(learned=pack(attr, vectors, loc, order),
                misplaced=pack(attr, vectors, loc, wrong),
                static=pack(cols, unit(profile), near, order))


def augment(a, data):
    u, v, base = a
    left, right, cosine, same = data
    x = np.column_stack((base, left[u], right[v], cosine[u, v], same[u, v]))
    check(x.shape[1] == 91 and np.isfinite(x).all(), 'Augmented design')
    return u, v, x
