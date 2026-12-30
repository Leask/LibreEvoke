"""Separate per-query representability from shared fitting."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1248_halfcross import FIELDS, PILOT
from l1250_influence import choose
from l1251_farvote import screen

SEED = 125301
ARMS = ('human', 'native_far', 'inside', 'outside', 'permuted_in',
        'permuted_out', 'raw', 'base')


def split(x, b, c, r):
    check(x.shape == (64, 12) and c.shape == b.shape == (2, 64), 'Projection dimensions')
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    q = u[:, s > s[0] * 1.e-10]
    check(np.max(abs(x.mean(0))) < 1.e-12, 'Feature centering')
    z = q[np.random.default_rng([SEED, r]).permutation(64)]
    p, shuffle = [(c @ a) @ a.T for a in (q, z)]
    for part in (p, shuffle):
        check(abs((part * (c - part)).sum(1)).max() < 1.e-10, 'Orthogonal split')
    fields = np.stack([b + c, b, b + p, b + (c - p), b + shuffle, b + (c - shuffle)], axis=1)
    energy = np.stack([(a * a).sum(1) for a in (c, p, shuffle)], axis=1)
    return fields, energy, q.shape[1]


def row(ids, w, raw, docs, grade, x, teacher, r):
    h, b = teacher[:, 0], teacher[:, 2]
    fields, energy, rank = split(x, b, h - b, r)
    fields[:, 0] = h
    steps, values = [], []
    for side, axes in enumerate(fields):
        moves = [choose(ids, w, raw, g) for g in axes]
        step = np.stack([*moves, raw, np.zeros_like(w)])
        check((abs(step[:-1]).sum(1) == abs(raw).sum()).all(), 'Mass')
        check(not step.sum(1).any() and (abs(step) <= .25 * w).all(), 'Budget')
        after = w + step
        check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
        scores = docs @ after.T
        steps.append(step)
        values.append(np.column_stack([metrics(scores[i::2], grade[i::2]) for i in (side, 1 - side)]))
    return dict(steps=steps, values=values, axes=fields, energy=energy, rank=rank)


def evaluate(data, x, axes, prior):
    rows = [row(data['qi'][r], data['qw'][r].astype(float), data['step'][r], d, g, x[r], axes[r], r)
            for r, (d, g) in enumerate(lists(data))]
    saved = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    check(np.array_equal(saved['steps'][:, :, :2], prior), 'Anchor replay')
    v = saved['values']
    means = (v - v[:, :, -1:]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, means.mean(0), strict=True)}
    held = means[:, :, 2:]
    tests = {
        'inside': screen(held[:, 2:3] - held[:, [1, 4]]),
        'outside': screen(held[:, 3:4] - held[:, [1, 5]]),
        'compare': screen(held[:, 3:4] - held[:, 2:3]),
    }
    total, part, random = saved['energy'].sum((0, 1))
    check(total > 0., 'No corrections')
    ranks = np.bincount(saved['rank'], minlength=13)
    return dict(learned=learned, tests=tests, ranks=ranks.tolist(),
                energy=[float(part / total), float(random / total)]), saved
