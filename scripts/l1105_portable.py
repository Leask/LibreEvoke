"""Choose from a single family panel; measure the same move on the other."""

import numpy as np

from l1_encode import check

SEED = 110105
HEADS = ('teacher', 'shuffle', 'matched', 'human')
ARMS = (*HEADS, 'remove')


def partition(family):
    ids, back = np.unique(family, return_inverse=True)
    side = np.random.default_rng(SEED).permutation(len(ids)) % 2
    return side[back]


def canonical(rows):
    """Input orientation is strict preference, not product order."""
    clean = np.unique(rows, axis=0)
    check(len(np.unique(np.sort(clean, axis=1), axis=0)) == len(clean), 'Conflicting order')
    check((clean[:, 0] != clean[:, 1]).all(), 'Self comparison')
    return clean


def partition_pairs(ix, side):
    split = side[ix]
    return ix[(split == split[:, :1]).all(axis=1)]


def votes(gap, diff, signs):
    """Strict correctness under several label sources with the same pairs."""
    n = diff.shape[1]
    out = np.zeros((len(signs), n, 3), dtype=np.int64)
    for j, val in enumerate(signs):
        old = val[:, None] * gap[:, None]
        new = val[:, None] * (gap[:, None] + diff)
        out[j, :, 0] = (new > 0.).sum(0) - (old > 0.).sum()
        out[j, :, 1] = (new != old).sum(0)
        out[j, :, 2] = (np.sign(new) != np.sign(old)).sum(0)
    return out


def evaluate_panel(rows, strict, base, teacher, old, inc, u, v, seed):
    """No data outside the supplied query and half enters the vote."""
    check(np.isin(strict, rows).all(), 'Mixed pools')
    labels = teacher[rows]
    check(np.isfinite(labels).all(), 'Missing teacher')
    rng = np.random.default_rng(seed)
    null = rng.permutation(labels)
    i, j = np.triu_indices(len(rows), 1)
    a, b = rows[i], rows[j]
    l, r = strict.T

    # Bound memory even on queries with unusually many products.
    def score(left, right, signs):
        ans = np.zeros((2, len(u), 3), dtype=np.int64)
        for start in range(0, len(left), 256):
            sl = slice(start, start + 256)
            x, y = left[sl], right[sl]
            delta = (inc[x] - inc[y])[:, v] - (old[x] - old[y])[:, u]
            ans += votes(base[x] - base[y], delta, [s[sl] for s in signs])
        return ans

    raw = score(a, b, [np.sign(labels[i] - labels[j]), np.sign(null[i] - null[j])])
    known = score(l, r, [np.sign(teacher[l] - teacher[r]), np.ones(len(l))])
    return dict(zip(HEADS, [*raw, *known], strict=True))


def choose(panel):
    return {arm: int(np.argmax(arr[:, 0])) if np.any(arr[:, 0] > 0) else None
            for arm, arr in panel.items()}


def outcomes(idx, own, other):
    if idx is None:
        return np.zeros(8, dtype=int)
    gain, live, changed = other[idx]
    return np.asarray([1, own[idx, 0], live > 0, changed > 0, gain > 0,
                       gain < 0, gain, (other[:, 0] > 0).any()], dtype=int)
