"""Fit a signed, finite policy on full source-list ranking changes."""

from itertools import product

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score, transfer
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1249_credit import FIELDS, MID, PILOT
from l1251_farvote import screen
from l1258_atomridge import ARMS as SLOTS, rank

AXES = np.array([v for v in product((-1, 0, 1), repeat=3)
                 if next((t for t in v if t), 0) == 1])
FITS = ('full', 'truncated', 'membership', 'roll')
ARMS = (*FITS, 'misplaced', 'raw', 'reflect', 'base', 'reverse')


def summarize(z):
    if not len(z):
        return np.zeros((64, 3))
    avg = z.mean(0)
    return np.stack([avg, z.max(0) - avg, avg - z.min(0)], axis=1)


def extract(ids, w, raw, count, value, kept):
    check(len(w) == len(count) and sum(count) == len(value), 'Coverage')
    check(np.array_equal(raw.astype('e'), w), 'Original weights')
    check((raw > 0.).all() and (value >= 0.).all(), 'Signs')
    order = np.lexsort((ids, w), axis=1)
    inputs = []
    j = 0
    for i, n in enumerate(count):
        a = raw[i].astype(float)
        b = value[j:j + n].astype(float)
        alive = kept[j:j + n]
        d = (a - b) / np.maximum(a, b)
        full = summarize(d)
        trunc = summarize(np.where(alive, d, 1.))
        member = summarize((~alive).astype(float))
        roll = np.empty_like(full)
        roll[order[i]] = full[np.roll(order[i].reshape(8, 8), 4, axis=1).ravel()]
        inputs.append(np.stack([full, trunc, member, roll]))
        j += n
    return np.stack(inputs)


def preference(ids, w, features, beta):
    level = np.rint((features @ beta) * 2 ** 20)
    if beta.ndim == 2:
        level = level.swapaxes(-2, -1)
    rank = np.argsort(np.lexsort((ids, w), axis=-1), axis=-1)
    return level * 128. + rank


def fit(rows, x):
    """All axes see exactly the same lists and physical budgets."""
    objective = []
    f = len(AXES) * len(FITS)
    for r, (d, g) in enumerate(lists(rows)):
        w = rows['qw'][r].astype(float)
        ids = rows['qi'][r]
        priority = preference(ids, w, x[r], AXES.T).reshape(f, 64)
        move = grid(np.tile(ids, (f, 1)), np.tile(w, (f, 1)), priority[:, :, None])
        delta = move(np.ones(1))
        after = w + np.vstack([delta, -delta])
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        rates = metrics(d @ after.T, g)
        plus, minus = np.split(rates, 2)
        objective.append((plus - minus).reshape(len(FITS), len(AXES), 2))
    effects = np.stack(objective)
    mean = effects.mean((0, 3))
    best = np.concatenate([mean, -mean], axis=1).argmax(1)
    return best, effects


def encode(ids, weights, x, best):
    w = weights.astype(float)
    steps = {}
    for j, k in enumerate((*FITS, 'misplaced')):
        idx = best[j if j < 4 else 0]
        g = preference(ids, w, x[:, min(j, 3)], AXES[idx % len(AXES)])
        act = grid(ids, w, g[:, :, None])(np.ones(1))
        check(np.array_equal(act[0], transfer(ids[0], w[0], g[0])[0]), 'Independent action')
        steps[k] = act if idx < len(AXES) else -act
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    steps.update(raw=raw, reflect=-raw, base=np.zeros_like(w), reverse=-steps['full'])
    for k, delta in steps.items():
        if k != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(raw).sum(1)), 'Budget')
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
    return steps


def assess(rows, probes, x, xp, best):
    actions = encode(rows['qi'], rows['qw'], x, best)
    control = encode(probes['qi'], probes['qw'], xp, best)
    # The frozen scorer names the first five slots after its own students.
    layout = dict(zip(SLOTS, ARMS, strict=True))
    old, values, steps = rank(rows, {k: actions[v] for k, v in layout.items()})
    learned = {v: old[k] for k, v in layout.items()}
    stats, saved = score(probes, control)
    for k in ARMS:
        learned[k].update({key: stats[k][key] for key in FIELDS[2:]})
    margins = np.stack([saved['margin_' + k] for k in ('full', 'reverse')], axis=1)
    w, p = expected(margins).sum(0)[:2]
    fair = {k: (learned['full'][k] + learned['reverse'][k]) / 2 for k in FIELDS}
    fair.update(wins=float(w), net=float(p))
    learned['fair'] = fair
    gate = {f: all(learned['full'][f] > learned[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in FIELDS[:4]}
    gate['private'] = learned['full']['private'] >= max(learned[k]['private'] for k in ('base', 'raw'))
    tail = screen(values[:, :1] - values[:, 1:])
    changed = {k: int((actions['full'] != v).any(1).sum()) for k, v in actions.items()}
    info = dict(changed=changed, lower=tail['lower'])
    return learned, gate, info, dict(steps=steps, values=values, **saved)
