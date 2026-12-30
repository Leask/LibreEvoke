"""Measure what coordinated token sensitivity adds across product families."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1248_halfcross import FIELDS, PILOT
from l1250_influence import choose
from l1251_farvote import screen

SEED = 126301
ARMS = ('coherent', 'rotate', 'diagonal', 'off', 'rotate_off', 'native_far', 'human', 'raw', 'base')
CONTROLS = ('rotate', 'diagonal', 'native_far', 'raw', 'base')


def responses(original, value, shift):
    n = len(value)
    check(original.shape == shift.shape == (64,) and value.shape == (n, 64), 'Shape')
    check((original > 0.).all() and (value >= 0.).all(), 'Sign')
    check(((0 <= shift) & (shift < max(1, n))).all(), 'Shift')
    if not n:
        return np.zeros((2, 64, 64))
    delta = (original - value) / np.maximum(original, value)
    a = delta - delta.mean(0)
    a[:, np.ptp(delta, axis=0) == 0.] = 0.
    shuffled = a[(np.arange(n)[:, None] + shift) % n, np.arange(64)]
    full, null = [v.T @ v / n for v in (a, shuffled)]
    check(np.allclose(full.diagonal(), null.diagonal(), rtol=0., atol=1.e-12), 'Marginals')
    return np.stack([full, null])


def field(kernel, h, b):
    full, null = kernel
    primary = h @ full
    rotated = h @ null
    diag = h * full.diagonal()
    return np.stack([primary, rotated, diag, primary - diag, rotated - diag, b @ full, h], axis=1)


def row(ids, w, raw, docs, grade, teacher, original, value, r):
    shift = np.random.default_rng([SEED, r]).integers(max(1, len(value)), size=64, dtype='i4')
    kernel = responses(original, value, shift)
    axes = field(kernel, teacher[:, 0], teacher[:, 2])
    steps, values = [], []
    for side, vectors in enumerate(axes):
        moves = [choose(ids, w, raw, v) for v in vectors]
        step = np.stack([*moves, raw, np.zeros_like(w)])
        check((abs(step[:-1]).sum(1) == abs(raw).sum()).all(), 'Mass')
        check(not step.sum(1).any() and (abs(step) <= .25 * w).all(), 'Budget')
        after = w + step
        check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
        scores = docs @ after.T
        steps.append(step)
        values.append(np.column_stack([metrics(scores[i::2], grade[i::2]) for i in (side, 1 - side)]))
    return dict(steps=steps, values=values, axes=axes, shift=shift)


def evaluate(data, original, count, value, teacher, prior):
    check(len(count) == len(data['length']) and sum(count) == len(value), 'Coverage')
    check(np.array_equal(original.astype('e'), data['qw']), 'Original')
    rows = []
    offset = 0
    for r, (docs, grade) in enumerate(lists(data)):
        n = count[r]
        rows.append(row(data['qi'][r], data['qw'][r].astype(float), data['step'][r], docs, grade,
                        teacher[r], original[r].astype(float), value[offset:offset + n].astype(float), r))
        offset += n
    saved = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    check(np.array_equal(saved['steps'][:, :, ARMS.index('human')], prior), 'Teacher replay')
    v = saved['values']
    means = (v - v[:, :, -1:]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, means.mean(0), strict=True)}
    held = means[:, :, 2:]
    primary = screen(held[:, :1] - held[:, [ARMS.index(k) for k in CONTROLS]])
    off = screen(held[:, 3:4] - held[:, 4:5])
    changed = (saved['steps'][:, :, :1] != saved['steps']).any(-1).sum((0, 1))
    fallback = (~saved['axes'][:, :, 0].any(-1)).sum()
    return dict(learned=learned, primary=primary, off=off, changed=changed.tolist(),
                fallback=int(fallback)), saved
