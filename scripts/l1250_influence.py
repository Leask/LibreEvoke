"""Compute human ranking influence at a realizable pair scale."""

import numpy as np

from l1_encode import check
from l1216_companions import transfer
from l1246_intervene import lists, metrics
from l1248_halfcross import EPS, FIELDS, PILOT, SEED as BOOT_SEED

SEED = 125001
ARMS = ('analytic', 'native', 'all', 'shuffle', 'sampled',
        'reverse', 'raw', 'reflect', 'base')


def kernel(margin, radius):
    check((radius >= 0.).all(), 'Negative support')
    scale = np.where(radius > 0., radius, 1.)
    return np.where(abs(margin) < radius, (1. - abs(margin) / scale) / scale, 0.)


def direction(ids, w, docs, grade):
    i, j = np.where(grade[:, None] > grade[None, :])
    z = docs[i].astype(float) - docs[j]
    if not len(z):
        return np.zeros((3, len(w))), np.zeros(4, dtype=int)
    margin = z @ w
    radius = np.array([d @ transfer(ids, w, d)[0] for d in z])
    weight = kernel(margin, radius)
    z -= z.mean(1, keepdims=True)
    norm = np.linalg.norm(z, axis=1)
    scale = 1. / np.where(norm > 0., norm, 1.)
    gradients = np.stack([weight, weight * np.sign(margin), scale]) @ z / len(z)
    counts = np.array([len(z), (weight > 0.).sum(), (abs(margin) == radius).sum(),
                       (radius == 0.).sum()])
    return gradients, counts


def choose(ids, w, raw, g):
    scale = np.max(abs(g))
    if not scale:
        return raw
    return transfer(ids, w, np.rint((g / scale) * 2 ** 32))[0]


def half(ids, w, raw, docs, grade, sample, index, side):
    d, g = docs[side::2], grade[side::2]
    fake = np.random.default_rng([SEED, index, side]).permutation(g)
    gradients, counts = direction(ids, w, d, g)
    placebo = direction(ids, w, d, fake)[0][0]
    axes = np.vstack([gradients, placebo])
    moves = [choose(ids, w, raw, b) for b in axes]
    steps = np.stack([*moves, sample, -moves[0], raw, -raw, np.zeros_like(w)])
    check((abs(steps[:-1]).sum(1) == abs(raw).sum()).all(), 'Equal movement')
    check((abs(steps) <= .25 * w).all() and not steps.sum(1).any(), 'Capacity')
    after = w + steps
    check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
    scores = docs @ after.T
    values = np.column_stack([metrics(scores[i::2], grade[i::2]) for i in (side, 1 - side)])
    return dict(steps=steps, axes=axes, counts=counts, values=values)


def contrast(values):
    means = (values - values[:, :, -1:]).mean(1)
    learned = {k: dict(zip(FIELDS, v.tolist(), strict=True))
               for k, v in zip(ARMS, means.mean(0), strict=True)}
    diff = means[:, :1, 2:] - means[:, 1:, 2:]
    rng = np.random.default_rng(BOOT_SEED + 1)
    weights = rng.multinomial(len(diff), np.full(len(diff), 1. / len(diff)), size=2000)
    dist = (weights @ diff.mean(2)) / len(diff)
    lower = dict(zip(ARMS[1:], np.quantile(dist, .05, axis=0).tolist(), strict=True))
    return learned, lower, bool((diff.mean(0) > EPS).all() and min(lower.values()) > EPS)


def evaluate(data, sample, active, old):
    rows = []
    for r, (docs, grade) in enumerate(lists(data)):
        w = data['qw'][r].astype(float)
        for side in (0, 1):
            rows.append(half(data['qi'][r], w, data['step'][r], docs, grade,
                             sample[r, side], r, side))
    saved = {k: np.stack([r[k] for r in rows]).reshape(-1, 2, *rows[0][k].shape) for k in rows[0]}
    v = saved['values']
    check(np.allclose(v[:, :, 4], old, rtol=0., atol=1.e-12), 'Teacher replay')
    learned, lower, wins = contrast(v)
    current = saved['axes'][:, :, 0].any(2)
    silent = ~active
    diff = (v[:, :, 0, 2:] - v[:, :, 6, 2:]).mean(2)
    gain = float(diff[silent].mean()) if silent.any() else 0.
    counts = saved['counts'].sum((0, 1)).tolist()
    joint = np.bincount((active * 2 + current).ravel(), minlength=4).tolist()
    good = bool(current.sum() > active.sum() and gain > EPS and wins)
    return dict(learned=learned, lower=lower, counts=counts, joint=joint, silent=gain, gate=good), saved
