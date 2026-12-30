"""Test repeatability of projected signed directions and teacher ranks."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1250_influence import choose
from l1307_neighborvote import PILOT, features

ARMS = ('graph', 'old', 'sham', 'minus', 'full', 'base')
FIELDS = ('accuracy', 'ndcg')
SEED = 130801


def projections(feat, axes):
    """Full rank is required for the isotropic reference dimension."""
    parts = []
    for z in feat:
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        check((s[:, -1] > s[:, 0] * 1.e-10).all(), 'Rank seven')
        parts.append((axes @ u) @ u.transpose(0, 2, 1))
    x, t, f = parts
    length = np.linalg.norm(axes, axis=2)
    active = (length > 0.).all(1)
    space = np.stack([x, t, f, axes, axes - x - t], axis=1)
    product = (space[:, :, 0] * space[:, :, 1]).sum(2)
    product /= np.where(active, length.prod(1), 1.)[:, None]
    product[~active] = 0.
    check(np.allclose(product[:, [0, 1, 4]].sum(1), product[:, 3], atol=1.e-10, rtol=0.), 'Split')
    return active, product, np.stack([x + t, x, x + f, x - t, axes], axis=2)


def replay(rows, offsets, bank, axes, original):
    active, product, rays = projections(features(rows, bank), axes)
    values = np.zeros((len(axes), 2, 4, len(ARMS), 2))
    moves = np.zeros((len(axes), 2, len(ARMS), 64))
    start = 0
    for q, (docs, grade) in enumerate(lists(rows)):
        block = offsets[start:start + len(docs)]
        start += len(docs)
        if not active[q]:
            continue
        ids, w = rows['qi'][q], rows['qw'][q].astype(float)
        for src in (0, 1):
            dst = slice(1 - src, None, 2)
            step = moves[q, src]
            for arm, ray in enumerate(rays[q, src]):
                step[arm] = choose(ids, w, rows['step'][q], ray)
            check((abs(step[:-1]).sum(1) == abs(step[0]).sum()).all(), 'Motion')
            mixed = (docs[dst] @ (w + step).T)[:, None, :] + block[dst, :, None]
            result = metrics(mixed.reshape(len(mixed), -1), grade[dst]).reshape(4, len(ARMS), 2)
            check(np.allclose(result[:, -2], original[q, src, :, 0], atol=1.e-12, rtol=0.), 'R')
            values[q, src] = result - result[:, -1:]
    check(start == len(offsets), 'List alignment')
    return dict(active=active, product=product, values=values, moves=moves)


def contrasts(s, v):
    x, t, sham, full, _ = s.T
    gain = v[:, :1] - v[:, 1:3]
    return np.column_stack([t, t - sham, t - (full - x) / 8., gain.reshape(len(s), 4)])


def evaluate(saved):
    ok = saved['active']
    p = saved['product'][ok]
    v = saved['values'][ok].mean((1, 2))
    check(len(p) > 0, 'No paired queries')
    tests = contrasts(p, v)
    trials = np.column_stack([tests, p[:, 4]])
    rng = np.random.default_rng(SEED)
    means = [trials[rng.integers(len(p), size=(64, len(p)))].mean(1) for _ in range(64)]
    bounds = np.quantile(np.vstack(means), [.025, .975], axis=0).T
    scores = v.mean(0)
    learned = {k: dict(zip(FIELDS, row.tolist(), strict=True)) for k, row in zip(ARMS, scores, strict=True)}
    passed = (bounds[:-1, 0] > 0.).all() and (scores[0] > scores[3]).all()
    return dict(learned=learned, active=len(p), agreement=p.mean(0).tolist(),
                bounds=bounds.tolist(), passed=bool(passed))
