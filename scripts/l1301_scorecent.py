"""Calibrate preference signs out of fold and train query-only maps."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1250_influence import choose
from l1289_slotmoment import RIDGE, design
from l1294_mixreach import margins, outcomes
from l1296_atomscale import FIELDS, PILOT

ARMS = ('residual', 'human', 'calibrated', 'shuffled', 'raw', 'reverse', 'base')
SEED = 130101
BINS = 36


def observations(doc, grade, w, offsets):
    i, j = np.where(grade[:, None] > grade[None, :])
    score = doc @ w
    m = score[i] - score[j]
    y = np.sign(m)
    check((y != 0.).all(), 'Undefined semantic order')
    width = np.ptp(score) if len(i) else 1.
    bucket = np.minimum(3, (4. * abs(m) / width).astype(int))
    for k in (0, 2):
        orientation = np.sign((offsets[i, k] - offsets[j, k]) * y)
        bucket = bucket * 3 + orientation.astype(int) + 1
    z = doc[i].astype(float) - doc[j]
    z -= z.mean(1, keepdims=True)
    length = np.linalg.norm(z, axis=1)
    return bucket, y, z * (y / np.where(length > 0., length, 1.))[:, None]


def calibrate(q, cell, y, n):
    key = BINS * q + cell

    def outside(values):
        by_query = np.bincount(key, weights=values, minlength=BINS * n).reshape(n, BINS)
        return (by_query.sum(0) - by_query)[q, cell]

    return outside(y) / (outside(np.ones_like(y)) + 2.)


def split_side(batch, side):
    n = len(batch)
    cell, y, z = (np.concatenate(part) for part in zip(*batch, strict=True))
    counts = np.array([len(r[0]) for r in batch])
    q = np.repeat(np.arange(n), counts)
    mean = calibrate(q, cell, y, n)
    rng = np.random.default_rng([SEED, side])
    fake = y.copy()
    for k in np.unique(cell):
        fake[cell == k] = rng.permutation(y[cell == k])
    placebo = fake - calibrate(q, cell, fake, n)
    values = np.stack([y - mean, y, mean, placebo])
    axes = np.empty((n, 4, 64))
    start = 0
    for h, size in enumerate(counts):
        sl = slice(start, start + size)
        axes[h] = values[:, sl] @ z[sl] / max(size, 1)
        start += size
    check(np.allclose(axes[:, 1], axes[:, 0] + axes[:, 2], atol=1.e-12, rtol=0.), 'Split')
    return axes, counts, np.column_stack([q, cell, y, mean, fake, placebo])


def teachers(rows, offsets, reference):
    batches = [[], []]
    start = 0
    for h, (doc, grade) in enumerate(lists(rows)):
        segment = offsets[start:start + len(grade)]
        start += len(grade)
        for side in (0, 1):
            s = slice(side, None, 2)
            batches[side].append(observations(doc[s], grade[s], rows['qw'][h].astype(float), segment[s]))
    parts = [split_side(batches[k], k) for k in range(2)]
    axes = np.stack([r[0] for r in parts], axis=1)
    counts = np.stack([r[1] for r in parts], axis=1)
    v = np.empty((len(counts), 2, 4, len(ARMS), 2))
    start = 0
    for h, (doc, grade) in enumerate(lists(rows)):
        w, raw = rows['qw'][h].astype(float), rows['step'][h]
        segment = offsets[start:start + len(grade)]
        start += len(grade)
        for side in (0, 1):
            dst = slice(1 - side, None, 2)
            delta = [choose(rows['qi'][h], w, raw, g) for g in axes[h, side]]
            check(np.array_equal(delta[1], reference[h, side]), 'Human replay')
            step = np.stack([*delta, raw, -delta[0], np.zeros_like(w)])
            check((abs(step[:-1]).sum(1) == abs(raw).sum()).all(), 'Teacher cost')
            s = doc[dst] @ (w + step).T
            for c in range(4):
                v[h, side, c] = metrics(s + segment[dst, c, None], grade[dst])
    return dict(axes=axes, counts=counts, side0=parts[0][2], side1=parts[1][2], teacher=v)


def fit(x, axes, counts):
    ok = counts > 0
    check(ok.any(), 'No observations')
    design_h = x[np.where(ok)[0]]
    a = design_h.reshape(-1, x.shape[-1])
    b = axes[ok].transpose(0, 2, 1).reshape(-1, 4)
    lhs = (a.T @ a) / len(a) + RIDGE * np.eye(a.shape[1])
    rhs = (a.T @ b) / len(a)
    coef = np.linalg.solve(lhs, rhs)
    check(np.max(abs(lhs @ coef - rhs)) < 1.e-10, 'Normal equations')
    check(np.allclose(coef[:, 1], coef[:, 0] + coef[:, 2], atol=1.e-10, rtol=0.), 'Additivity')
    return coef


def policy(ids, w, x, coef):
    pred = np.einsum('qij,jk->qik', x, coef)
    steps = [grid(ids, w, v[:, :, None])(np.ones(1)) for v in (*pred.transpose(2, 0, 1), w)]
    moves = np.stack([*steps, -steps[0], np.zeros_like(w)], axis=1)
    check((abs(moves[:, :-1]).sum(2) == abs(steps[4]).sum(1)[:, None]).all(), 'Equal movement')
    check(not moves.sum(2).any() and (abs(moves) <= .25 * w[:, None]).all(), 'Limits')
    after = w[:, None] + moves
    check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
    return moves


def predict(rows, bank, coef):
    q = {k: rows[k] for k in ('qi', 'qw')}
    x = design(q, bank)
    w = q['qw'].astype(float)
    moves = policy(q['qi'], w, x, coef)
    single = {k: v[:1] for k, v in q.items()}
    solo = policy(single['qi'], w[:1], design(single, bank), coef)
    check(np.array_equal(solo, moves[:1]), 'Singleton')
    return x, moves


def probe(rows, frozen, step):
    w, _, private, target = evidence(rows)
    n = len(w)
    y = np.column_stack([rows['target'], -rows['target']]).ravel()
    labels = np.column_stack([y, rows['labels']])
    check(np.array_equal(frozen['signs'][:n], labels), 'Probe labels')
    z = np.concatenate([target[:, None], private], axis=1) * labels[:, :, None]
    old = frozen['semantic'][:n, :, 7]
    check(np.array_equal((z * w[:, None]).sum(-1), old), 'Probe baseline')
    _, offsets = margins(old, labels, frozen['lexical'][:, :n], frozen['scale'])
    raw = z @ (w[:, None] + step).transpose(0, 2, 1)
    return raw.reshape(-1, 1, 2, 3, len(ARMS)) + offsets[..., None]


def evaluate(rows, offsets, step, paired):
    start, scores = 0, []
    for h, (doc, grade) in enumerate(lists(rows)):
        block = offsets[start:start + len(grade)]
        start += len(grade)
        s = doc @ (rows['qw'][h].astype(float) + step[h]).T
        scores.append(np.stack([metrics(s + block[:, c, None], grade) for c in range(4)]))
    v = np.stack(scores)
    diff = (v - v[..., -1:, :]).mean(1)
    win, net = outcomes(paired[:, :, :, 0, :].transpose(0, 1, 3, 2))
    extra = (paired[..., 1:, :] > 0.).sum((0, 2, 3)).mean(0)
    table = np.column_stack([diff.mean(0), win.sum(0).mean(0), net.sum(0).mean(0), extra])
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True)) for k, a in zip(ARMS, table, strict=True)}
    contrast = diff[:, :1, 1] - diff[:, [1, 2, 3, 6], 1]
    rng = np.random.default_rng(SEED)
    draws = [contrast[rng.integers(len(v), size=(128, len(v)))].mean(1) for _ in range(32)]
    bounds = np.quantile(np.concatenate(draws), [.025, .975], axis=0).T
    return learned, bounds.tolist(), v


def promote(learned, bounds):
    r = learned['residual']
    return (all(b[0] > 0 for b in bounds)
            and all(r['accuracy'] >= learned[k]['accuracy'] for k in ('human', 'calibrated', 'shuffled', 'base'))
            and all(r['ndcg'] > learned[k]['ndcg'] for k in ('raw', 'reverse'))
            and all(r['wins'] > learned[k]['wins'] for k in ('base', 'human', 'shuffled'))
            and r['net'] > learned['base']['net'] and r['private'] >= learned['base']['private'])
