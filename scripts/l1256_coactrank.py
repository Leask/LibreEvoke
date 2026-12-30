"""Replay matched-rank correction subspaces on the other families."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1248_halfcross import FIELDS, PILOT
from l1250_influence import choose
from l1251_farvote import screen
from l1255_coact import ARMS as METHODS

SEED = 124802
BANKS = ('a', 'b')
ARMS = ('human', 'native_far', *(k + '_' + t for k in BANKS for t in METHODS),
        'a_complement', 'b_complement', 'raw', 'base')


def fields(teacher, bases):
    check(bases.shape == (2, 4, 64, 10), 'Subspaces')
    h, b = teacher[:, 0], teacher[:, 2]
    c = h - b
    u = bases.reshape(8, 64, 10)
    p = ((c @ u) @ u.transpose(0, 2, 1)).transpose(1, 0, 2)
    rest = c[:, None] - p[:, ::4]
    check(abs((rest * p[:, ::4]).sum(2)).max() < 1.e-10, 'Inexact projection')
    changes = np.concatenate([c[:, None], p, rest], axis=1)
    axes = np.concatenate([h[:, None], b[:, None], b[:, None] + p, h[:, None] - p[:, ::4]], axis=1)
    return axes, (changes ** 2).sum(2)


def row(ids, w, raw, docs, grade, subspaces, teacher):
    actions, energy = fields(teacher, subspaces)
    steps, values = [], []
    for side, axes in enumerate(actions):
        moves = [choose(ids, w, raw, g) for g in axes]
        step = np.stack([*moves, raw, np.zeros_like(w)])
        check((abs(step[:-1]).sum(1) == abs(raw).sum()).all(), 'Mass')
        check(not step.sum(1).any() and (abs(step) <= .25 * w).all(), 'Budget')
        after = w + step
        check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
        scores = docs @ after.T
        steps.append(step)
        values.append(np.column_stack([metrics(scores[i::2], grade[i::2]) for i in (side, 1 - side)]))
    return dict(steps=steps, values=values, energy=energy)


def evaluate(data, u, axes, prior):
    rows = [row(data['qi'][r], data['qw'][r].astype(float), data['step'][r], d, g, u[r], axes[r])
            for r, (d, g) in enumerate(lists(data))]
    saved = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    check(np.array_equal(saved['steps'][:, :, :2], prior), 'Anchor replay')
    v = saved['values']
    means = (v - v[:, :, -1:]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, means.mean(0), strict=True)}
    held = means[:, :, 2:]
    tests = {}
    for bank, t in zip(BANKS, (2, 6), strict=True):
        controls = [1, t + 1, t + 2, t + 3, -2, -1]
        tests[bank] = screen(held[:, t:t + 1] - held[:, controls])
    total = saved['energy'].sum((0, 1))
    check(total[0] > 0., 'No corrections')
    shares = dict(zip(ARMS[2:-2], (total[1:] / total[0]).tolist(), strict=True))
    delta = (held[:, [2, 6]] - held[:, 1:2]).mean(2)
    signs = np.where(abs(delta) > 1.e-12, np.sign(delta), 0).astype(int)
    table = np.bincount((1 + signs[:, 0]) * 3 + 1 + signs[:, 1], minlength=9)
    return dict(learned=learned, tests=tests, energy=shares, signs=table.reshape(3, 3).tolist()), saved
