"""Independent paired readout and exact query-scale decomposition."""

import numpy as np

from l1_encode import check
from l1139_reciprocal import ARMS, GAINS8

CELLS = ('neither', 'rescued', 'broken', 'both')


def split(scores):
    check(np.isfinite(scores).all(), 'Score drift')
    block = scores.reshape(len(scores), -1, 8)
    centered = block - block.mean(axis=2, keepdims=True)
    rms = np.sqrt(np.mean(centered ** 2, axis=2))
    check((rms > 0.).all(), 'Zero-scale question')
    return centered / rms[:, :, None], rms


def verify(y, pairs, matrix, original):
    """Recompute the published metrics with per-edge weights and item ranks."""
    i, j = pairs.T
    q, index, count = np.unique(i // 8, return_inverse=True, return_counts=True)
    w = 1. / (len(q) * count[index])
    base = None
    for k, name in enumerate(ARMS):
        raw = matrix[:, k]
        recorded = original['arms'][name]
        d = raw[:, i] - raw[:, j]
        win = d > 0
        check(abs((win.mean(0) @ w) - recorded['accuracy']) < 1.e-12, 'Wins')
        check(abs((d.mean(0) @ w) - recorded['margin']) < 1.e-12, 'Margin')
        sums = np.zeros(len(q), dtype=int)
        np.add.at(sums, index, win.sum(0))
        if base is None:
            base = sums
        cell = np.bincount(1 + np.sign(sums - base), minlength=3)
        check(cell.tolist() == recorded['change'], 'Question count')
        if 'ndcg' in recorded:
            gains = GAINS8[y[q]]
            discounts = 1. / np.log2(np.arange(2, 5))
            ideal = np.sort(gains, axis=1)[:, ::-1][:, :3] @ discounts
            v = raw.reshape(len(raw), -1, 8)[:, q]
            order = np.lexsort((np.broadcast_to(np.arange(8), v.shape), -v), axis=-1)
            ranked = gains[np.arange(len(q))[None, :, None], order[:, :, :3]]
            value = (ranked @ discounts / ideal).mean()
            check(abs(value - recorded['ndcg']) < 1.e-12, 'DCG')


def parts(raw, edges):
    i, j = edges.T
    u, r = split(raw)
    gaps = u.reshape(raw.shape)[:, i] - u.reshape(raw.shape)[:, j]
    m = raw[:, i] - raw[:, j]
    scales = r[:, i // 8]
    check(np.allclose(gaps * scales, m, atol=1.e-13, rtol=1.e-12), 'Gap')
    check(np.array_equal(gaps > 0., m > 0.), 'Changed a decision')
    return m, gaps, scales


def attribute(base, candidate, edges):
    check(base.shape == candidate.shape and base.ndim == 2, 'Fit alignment')
    i, j = edges.T
    check(np.all(i // 8 == j // 8), 'Cross query')
    ids, index, count = np.unique(i // 8, return_inverse=True, return_counts=True)
    wt = 1. / (count[index] * len(ids) * len(base))
    before, z0, r0 = parts(base, edges)
    after, z1, r1 = parts(candidate, edges)
    raw = after - before
    scale = .5 * (r1 - r0) * (z1 + z0)
    residual = .5 * (r1 + r0) * (z1 - z0)
    check(np.max(np.abs(raw - scale - residual)) < 1.e-12, 'Scale split')
    state = 2 * (before > 0).astype(int) + (after > 0)
    pieces = {}
    for k, key in enumerate(CELLS):
        mask = state == k
        pieces[key] = dict(weight=float(mask.sum(0) @ wt),
                           raw=float((raw * mask).sum(0) @ wt),
                           unit=float(((z1 - z0) * mask).sum(0) @ wt))
    check(abs(sum(v['weight'] for v in pieces.values()) - 1.) < 1.e-12, 'Accounting')
    return dict(raw=float(raw.sum(0) @ wt), scale=float(scale.sum(0) @ wt),
                residual=float(residual.sum(0) @ wt), unit=float((z1 - z0).sum(0) @ wt),
                cells=pieces)


def assess(scores, grades, panels, original, pilot):
    by = {}
    for key, pairs in panels.items():
        old = original['panels'][key]
        if not pilot:
            verify(grades, pairs, scores, old)
        by[key] = {}
        for j, name in enumerate(ARMS[1:], 1):
            v = attribute(scores[:, 0], scores[:, j], pairs)
            if not pilot:
                prev = old['arms']['soft']
                cur = old['arms'][name]
                change = v['cells']['rescued']['weight'] - v['cells']['broken']['weight']
                check(abs(change - cur['accuracy'] + prev['accuracy']) < 1.e-12, 'Rate')
                check(abs(v['raw'] - cur['margin'] + prev['margin']) < 1.e-12, 'Raw')
            by[key][name] = v
    return by
