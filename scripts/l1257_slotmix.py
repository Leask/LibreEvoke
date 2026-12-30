"""Factor the contribution of slot weights and interaction signs."""

import numpy as np
from scipy.linalg import hadamard

from l1_encode import check
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1248_halfcross import FIELDS, PILOT
from l1251_farvote import screen

SEED = 125701
MASKS = hadamard(64).astype(float)
TESTS = ('orientation', 'location')
ARMS = ('native_far', 'uniform', 'a_full', 'a_signed', 'a_leverage',
        'b_full', 'b_signed', 'b_leverage', 'raw', 'base')


def priorities(teacher, bases, order):
    check(bases.shape == (2, 64, 10), 'Shape')
    check(np.array_equal(np.sort(order), np.arange(64)), 'Permutation')
    b = teacher[2]
    c = teacher[0] - b
    signs = MASKS[:, order]
    out = [b[None], (b + (10. / 64.) * c)[None]]
    for u in bases:
        mixed = (((signs * c) @ u) @ u.T) * signs
        leverage = (u * u).sum(1) * c
        check(abs(mixed.mean(0) - leverage).max() < 1.e-12, 'Cancellation')
        out.extend([b + mixed, (b + leverage)[None]])
    return np.concatenate(out)


def moves(ids, w, raw, axes):
    scale = abs(axes).max(1, keepdims=True)
    g = np.rint((axes / np.where(scale > 0., scale, 1.)) * 2 ** 32)
    g[scale[:, 0] == 0.] = w
    repeat = (len(g), 1)
    step = grid(np.tile(ids, repeat), np.tile(w, repeat), g[:, :, None])(np.ones(1))
    check((abs(step).sum(1) == abs(raw).sum()).all(), 'Budget')
    check((abs(step) <= .25 * w).all(), 'Cap')
    after = w + step
    check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
    return np.vstack([step, raw, np.zeros_like(w)])


def row(ids, w, raw, docs, grade, spaces, teacher, order):
    values, anchors = [], []
    for side in range(2):
        axes = priorities(teacher[side], spaces, order)
        steps = moves(ids, w, raw, axes)
        anchors.append(steps[[0, 2, 67]])
        scores = docs @ (w + steps).T
        values.append(np.column_stack([metrics(scores[i::2], grade[i::2]) for i in (side, 1 - side)]))
    return np.stack(values), np.stack(anchors)


def summarize(v):
    return np.stack([v[:, i] if isinstance(i, int) else v[:, i].mean(1)
                     for i in (0, 1, 2, slice(3, 66), 66, 67, slice(68, 131), 131, 132, 133)], axis=1)


def evaluate(data, u, axes, prior, site):
    values, orders = [], []
    for r, (d, grade) in enumerate(lists(data)):
        order = np.random.default_rng([SEED, site, r]).permutation(64).astype('i4')
        v, replay = row(data['qi'][r], data['qw'][r].astype(float), data['step'][r],
                        d, grade, u[r], axes[r], order)
        check(np.array_equal(replay, prior[r]), 'Anchor replay')
        orders.append(order)
        values.append(v)
    saved = dict(values=np.stack(values), order=np.stack(orders))
    v = saved['values']
    means = summarize((v - v[:, :, -1:]).mean(1))
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, means.mean(0), strict=True)}
    held = means[:, :, 2:]
    tests = {}
    for name, t in [('orientation', 0), ('location', 2)]:
        diffs = []
        for start in (2, 5):
            controls = [1, 0] if t else [start + 1, start + 2, 1, 0]
            diffs.append(held[:, [start + t]] - held[:, controls])
        tests[name] = screen(np.concatenate(diffs, axis=1))
    return dict(learned=learned, tests=tests), saved
