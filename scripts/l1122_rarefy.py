"""Separate document volume from composition on frozen products."""

import numpy as np

from l1_encode import check
from l156_response import bucket, stats

SEED = 112201
REPS = 16


def codes(doc, train, target):
    df, mean = stats(doc, train)
    freq = np.searchsorted([.02, .20], df, side='right')
    return 3 * freq[target.indices] + bucket(target.data, mean[target.indices])


def diff(a, b, weight):
    """Cell, DF, strength mismatch, each with flat and hit measures."""
    out = []
    for mask in (a != b, a // 3 != b // 3, a % 3 != b % 3):
        out.extend([float(mask.mean()), float(weight[mask].sum())])
    return np.array(out)


def excess(left, right, weight):
    cross = sum(diff(a, b, weight) for a in left for b in right) / 4.
    aa = diff(*left, weight)
    bb = diff(*right, weight)
    return np.stack([cross, aa, bb, cross - .5 * (aa + bb)])


def sample(doc, target, small, big, weight, seed):
    check(len(small) >= 2 and len(big) >= len(small), 'Sample sizes')
    check(not np.intersect1d(small, big).size, 'Source overlap')
    check(np.isclose(weight.sum(), 1.) and (weight >= 0.).all(), 'Mass')
    rng = np.random.default_rng(seed)
    full = np.union1d(small, big)
    reference = codes(doc, full, target)
    actual = diff(reference, codes(doc, small, target), weight)
    n = len(small)

    def draw(ids, size):
        return codes(doc, rng.choice(ids, size, replace=False), target)

    mixed, large, stats_list = [], [], []
    for _ in range(REPS):
        mixed.append(diff(reference, draw(full, n), weight))
        large.append(diff(reference, draw(big, n), weight))
        left = [draw(small, n // 2) for _ in range(2)]
        right = [draw(big, n // 2) for _ in range(2)]
        stats_list.append(excess(left, right, weight))
    return dict(small=n, big=len(big), half=n // 2, actual=actual.tolist(),
                mixed=np.array(mixed).tolist(), large=np.array(large).tolist(),
                paired=np.array(stats_list).tolist())


def combine(history):
    rows = list(history.values())
    mass = np.array([[r['slots'], r['mass']] * 3 for r in rows], dtype=float)
    mass /= mass.sum(0)

    def summarize(key):
        out = np.stack([np.asarray(r[key]).mean(0) for r in rows])
        w = mass[:, None, :] if out.ndim == 3 else mass
        return (w * out).sum(0).tolist()

    actual = (mass * np.stack([r['actual'] for r in rows])).sum(0)
    advance = all((np.array(r['actual'])[:2] > np.max(r['mixed'], axis=0)[:2]).all()
                  and (np.mean(r['paired'], axis=0)[3, :2] > 0.).all() for r in rows)
    return dict(actual=actual.tolist(), mixed=summarize('mixed'), large=summarize('large'),
                paired=summarize('paired'), advance=bool(advance))
