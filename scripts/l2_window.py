"""Exact log-ratio utilities for an offline first-stage encoder."""

import numpy as np

from l1_encode import check

SEED = 27201
CENTERS = np.arange(-3, 4)
RATIOS = np.exp2(CENTERS)
EDGES = np.arange(-3.5, 4.)
ORDER = np.array([3, 2, 4, 1, 5, 0, 6])
NAMES = ('Window', 'Point', 'Static', 'StaticPoint', 'Shuffle', 'Cut')
DISCOUNT = 1. / np.log2(2. + np.arange(10))
PREFIX = np.r_[0., DISCOUNT.cumsum()]


def utility(scores, ix, gain, relevant, depth=100):
    """Expected positive-score retrieval with ties, including boundary ties."""
    n = min(depth, len(scores))
    floor = np.partition(scores, -n)[-n]
    top = np.sort(scores[(scores >= floor) & (scores > 0.)])
    y = scores[ix]
    left = len(top) - np.searchsorted(top, y, side='right')
    stop = len(top) - np.searchsorted(top, y, side='left')
    width = np.maximum(1, stop - left)
    disc = (PREFIX[stop.clip(max=10)] - PREFIX[left.clip(max=10)]) / width
    hits = (stop.clip(max=100) - left.clip(max=100)) / width
    return np.array([disc @ gain, hits @ relevant])


def target(grade, binary):
    """Columns already include their separate ideal denominators."""
    gain = np.asarray(grade, dtype=float) - (0 if binary else 1)
    check(np.all(gain >= 0.), 'Negative gain')
    hit = gain >= (1 if binary else 2)
    best = -np.sort(-gain)[:10]
    return gain / max(1., best @ DISCOUNT[:len(best)]), hit / max(1, hit.sum())


def envelope(s, b):
    """Exclude only lines that cannot touch rank ten anywhere in the range."""
    k = min(len(s), 10)
    low = s + np.exp2(EDGES[0]) * b
    high = s + np.exp2(EDGES[-1]) * b
    threshold = np.partition(low, -k)[-k]
    return (high >= np.nextafter(threshold, 0.)) & (high > 0.)


def discount_cells(s, b, intercept, slope):
    a = s - intercept
    v = b - slope
    fixed = v == 0.
    ties = ((a == 0.) & fixed).sum()
    check(ties > 0, 'Missing line')
    moving = ~fixed
    roots = -a[moving] / v[moving]
    enters = v[moving] > 0.
    lo, hi = np.exp2([EDGES[0], EDGES[-1]])
    above = ((a > 0.) & fixed).sum() + np.count_nonzero(enters == (roots <= lo))
    internal = (roots > lo) & (roots < hi)
    points, inverse = np.unique(roots[internal], return_inverse=True)
    jumps = np.bincount(inverse.ravel(), weights=np.where(enters[internal], 1., -1.)).astype('i8')
    start = np.r_[above, above + jumps.cumsum()]
    check(start.min() >= 0 and start.max() + ties <= len(s), 'Line ordering')
    value = (PREFIX[np.minimum(start + ties, 10)] - PREFIX[np.minimum(start, 10)]) / ties
    return np.r_[EDGES[0], np.log2(points), EDGES[-1]], value


def integrated(s, b, idx, gain, audit=False):
    """Each graded row contributes its tie-discount, not a winner-take-all label."""
    keep = envelope(s, b)
    x, y = s[keep], b[keep]
    value = np.zeros(len(CENTERS))
    variation = 0.
    for doc, g in zip(idx, gain, strict=True):
        if not keep[doc] or g == 0.:
            continue
        bounds, discounts = discount_cells(x, y, s[doc], b[doc])
        accumulated = np.r_[0., (np.diff(bounds) * discounts).cumsum()]
        value += g * np.diff(np.interp(EDGES, bounds, accumulated))
        variation += g * np.abs(np.diff(discounts)).sum()
    if audit:
        # Midpoint errors are bounded by mesh width times total variation.
        lookup = np.flatnonzero(keep)
        slots = np.searchsorted(lookup, idx[keep[idx]])
        credits = gain[keep[idx]]
        for j, center in enumerate(CENTERS):
            samples = []
            for ratio in np.exp2(center - .5 + (np.arange(32) + .5) / 32):
                vals = x + ratio * y
                dcg = 0.
                for loc, w in zip(slots, credits):
                    above = (vals > vals[loc]).sum()
                    tied = (vals == vals[loc]).sum()
                    dcg += w * DISCOUNT[above:above+tied].sum() / tied
                samples.append(dcg)
            check(abs(value[j] - np.mean(samples)) <= variation / 32 + 1.e-10, 'Integral audit')
    check(np.all((value >= -1.e-12) & (value <= 1. + 1.e-12)), 'Integral bounds')
    return value


def profile(weight, df, count):
    if not len(weight):
        return np.zeros(6)
    x = weight.astype(float)
    p = x / x.sum()
    freq = np.log((df.astype(float) + 1.) / (count + 1.))
    mu = p @ freq
    return np.array([np.log1p(len(x)), np.log1p(x.sum()), p.max(), p @ p,
                     mu, np.sqrt(p @ np.square(freq - mu))])


def features(queries, index):
    df = np.diff(index.indptr)
    rows = []
    for a, b in zip(queries.indptr[:-1], queries.indptr[1:]):
        ids, v = queries.indices[a:b], queries.data[a:b]
        rows.append(np.concatenate([profile(v[m], df[ids[m]], index.shape[0])
                                    for m in (ids < 32768, ids >= 32768)]))
    x = np.stack(rows)
    check(np.isfinite(x).all(), 'Feature scale')
    return x


def learn(x, window, point):
    n, p = x.shape
    check(window.shape == point.shape == (n, 7) and p == 12, 'Training layout')
    mean = x.mean(axis=0)
    sd = np.where(np.ptp(x, axis=0) > 0., x.std(axis=0), 1.)
    clipped = np.clip((x - mean) / sd, -5., 5.)
    center = clipped.mean(axis=0)
    z = clipped - center
    solve = np.linalg.solve(z.T @ z / n + .1 * np.eye(p), z.T / n)
    order = np.random.default_rng(SEED).permutation(n)
    model = dict(mean=mean, sd=sd, center=center)
    for name, y in [('Window', window), ('Point', point), ('Shuffle', window[order])]:
        response = y - y.mean(axis=1, keepdims=True)
        offset = response.mean(axis=0)
        model[name] = np.vstack([offset, solve @ (response - offset)])
    return model


def choose(values):
    return CENTERS[ORDER[np.argmax(values[:, ORDER], axis=1)]]


def predict(x, model):
    z = np.clip((x - model['mean']) / model['sd'], -5., 5.) - model['center']
    out = {}
    for name in ('Window', 'Point', 'Shuffle'):
        coef = model[name]
        out[name] = choose(coef[0] + z @ coef[1:])
    for name, ref in (('Static', 'Window'), ('StaticPoint', 'Point')):
        out[name] = np.full(len(z), choose(model[ref][:1])[0], dtype=int)
    out['Cut'] = np.zeros(len(z), dtype=int)
    return out
