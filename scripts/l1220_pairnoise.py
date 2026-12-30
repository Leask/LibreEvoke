"""Condition on the source design; resample independent episode units."""

import numpy as np

from l1_encode import check
from l1205_pairedcurve import train

PILOT = 8
DRAWS = 256
SEED = 122001


def resample(matrix, draw):
    n = len(draw)
    check(matrix.shape == (2 * n, 2, 4), 'Episode count')
    check(((0 <= draw) & (draw < n)).all(), 'Invalid source index')
    return train(matrix[np.r_[draw, draw + n]], np.ones(2 * n))[0]


def grid(ids, w, f):
    """Precompute invariant caps, not the ordering of a learned model."""
    unit = np.exp2(np.maximum(-24, np.frexp(w.max(1))[1] - 11).astype(float))[:, None]
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1].astype(float)) - w) / unit).astype(int)
    limit = np.minimum(np.floor(.025 * w.sum(1) / unit[:, 0]).astype(int),
                       (cap.sum(1) - cap.max(1)) // 2)[:, None]
    rows = np.arange(len(w))[:, None]

    def take(c):
        return np.minimum(c, np.maximum(0, limit - np.cumsum(c, axis=1) + c))

    def move(beta):
        order = np.lexsort((ids, f @ beta), axis=1)
        c = cap[rows, order]
        out = np.empty_like(w)
        out[rows, order] = unit * (take(c[:, ::-1])[:, ::-1] - take(c))
        check(not out.sum(1).any(), 'Mass')
        check(np.array_equal(abs(out).sum(1), (2 * limit * unit).ravel()), 'Transfer')
        return out

    return move


def distance(a, b):
    den = abs(a).sum(1) + abs(b).sum(1)
    return float(np.divide(abs(a - b).sum(1), den, out=np.zeros_like(den), where=den > 0.).mean())


def angle(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    check(den > 0, 'Degenerate fit')
    return float(np.degrees(np.arccos(np.clip(a @ b / den, -1., 1.))))


def decision(summary):
    values = list(summary.values())
    check(len(values) == 2, 'Markets')
    if all(r['median'] >= r['switch'] for r in values):
        return 'variance'
    if all(r['p95'] < r['switch'] for r in values):
        return 'market'
    return 'unresolved'


def estimate(matrix, original, switched, move, seed, draws):
    first, second = move(original), move(switched)
    n = len(matrix) // 2
    check(np.array_equal(matrix[n:, :, 1:], matrix[:n, :, 1:]), 'Sensitivities')
    check(np.array_equal(matrix[n:, :, 0], -matrix[:n, :, 0]), 'Intercept')
    same = resample(matrix, np.arange(n))
    check(np.allclose(same, original, atol=1.e-12, rtol=0.), 'Source fit')
    index = np.random.default_rng(seed).integers(n, size=(draws, n), dtype=np.int32)
    beta = np.stack([resample(matrix, r) for r in index])
    drift = np.array([distance(first, move(b)) for b in beta])
    degrees = np.array([angle(original, b) for b in beta])
    limit = distance(first, second)
    result = dict(n=n, switch=limit, median=float(np.median(drift)), p95=float(np.quantile(drift, .95)),
                  exceed=int((drift >= limit).sum()), angle=angle(original, switched),
                  degrees=float(np.median(degrees)), angle95=float(np.quantile(degrees, .95)),
                  signs=(np.sign(beta) == np.sign(original)).sum(0).tolist(),
                  intervals=np.quantile(beta, [.025, .975], axis=0).tolist())
    return result, dict(index=index, beta=beta, drift=drift, degrees=degrees)
