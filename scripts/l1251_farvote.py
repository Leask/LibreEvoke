"""Isolate the sign of human supervision outside the flip budget."""

import numpy as np

from l1_encode import check
from l1216_companions import transfer
from l1246_intervene import lists, metrics
from l1248_halfcross import EPS, FIELDS, PILOT, SEED as BOOT_SEED
from l1250_influence import choose

SEED = 125101
ARMS = ('human', 'near', 'native_far', 'reversed_far', 'random_far',
        'far', 'native_near', 'native', 'reverse', 'raw', 'reflect', 'base')
CONTROLS = ('near', 'native_far', 'reversed_far', 'random_far',
            'reverse', 'raw', 'reflect', 'base')


def partition(ids, w, docs, grade, index, side):
    i, j = np.where(grade[:, None] > grade[None, :])
    z = docs[i].astype(float) - docs[j]
    margin = z @ w
    radius = np.array([d @ transfer(ids, w, d)[0] for d in z])
    near = abs(margin) < radius
    far = ~near
    sign = np.sign(margin)
    rng = np.random.default_rng([SEED, index, side])
    random = rng.choice([-1., 1.], len(i))
    weights = np.stack([np.ones(len(i)), near, near + far * sign, near * 1. - far,
                        near + far * random, far, far + near * sign, sign])
    z -= z.mean(1, keepdims=True)
    norm = np.linalg.norm(z, axis=1)
    scale = 1. / np.where(norm > 0., norm, 1.)
    axes = (weights * scale) @ z / max(len(z), 1)
    counts = np.array([[mask.sum(), (mask & (margin < 0)).sum(), (mask & (margin == 0)).sum()]
                       for mask in (near, far)])
    return axes, counts


def half(ids, w, raw, docs, grade, index, side):
    d, g = docs[side::2], grade[side::2]
    axes, counts = partition(ids, w, d, g, index, side)
    moves = [choose(ids, w, raw, b) for b in axes]
    steps = np.stack([*moves, -moves[0], raw, -raw, np.zeros_like(w)])
    check((abs(steps[:-1]).sum(1) == abs(raw).sum()).all(), 'Equal movement')
    check((abs(steps) <= .25 * w).all() and not steps.sum(1).any(), 'Capacity')
    after = w + steps
    check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
    scores = docs @ after.T
    values = np.column_stack([metrics(scores[i::2], grade[i::2]) for i in (side, 1 - side)])
    return dict(steps=steps, axes=axes, counts=counts, values=values)


def screen(diff):
    rng = np.random.default_rng(BOOT_SEED + 1)
    n = len(diff)
    if n == 0:
        return dict(n=0, lower=[], passed=False)
    weights = rng.multinomial(n, np.full(n, 1. / n), size=2000)
    lower = np.quantile(weights @ diff.mean(2) / n, .05, axis=0)
    ok = bool((diff.mean(0) > EPS).all() and lower.min() > EPS)
    return dict(n=n, lower=lower.tolist(), passed=ok)


def evaluate(data, reference, old, previous):
    rows = []
    for r, (docs, grade) in enumerate(lists(data)):
        w = data['qw'][r].astype(float)
        for side in (0, 1):
            rows.append(half(data['qi'][r], w, data['step'][r], docs, grade, r, side))
    saved = {k: np.stack([r[k] for r in rows]).reshape(-1, 2, *rows[0][k].shape) for k in rows[0]}
    v = saved['values']
    counts = saved['counts']
    check(np.array_equal(counts[:, :, 0, 0], previous[:, :, 1]), 'Near coverage')
    check(np.array_equal(counts[:, :, :, 0].sum(2), previous[:, :, 0]), 'All pairs')
    check(np.array_equal(saved['steps'][:, :, 0], reference), 'Equal votes')
    check(np.allclose(v[:, :, 0], old, rtol=0., atol=1.e-12), 'Rankings')
    means = (v - v[:, :, -1:]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, means.mean(0), strict=True)}
    diff = means[:, :1, 2:] - means[:, [ARMS.index(k) for k in CONTROLS], 2:]
    changed = counts[:, :, 1, 1].sum(1) > 0
    t = CONTROLS.index('native_far')
    full, wrong = screen(diff), screen(diff[changed, t:t + 1])
    coverage = (counts[:, :, :, 0] > 0).sum((0, 1)).tolist()
    good = full['passed'] and wrong['passed']
    return dict(learned=learned, counts=counts.sum((0, 1)).tolist(), coverage=coverage,
                full=full, wrong=wrong, gate=good), saved
