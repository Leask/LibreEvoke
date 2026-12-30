"""Estimate a local ranking direction and test it on unseen products."""

import numpy as np

from l1_encode import check
from l1216_companions import transfer
from l1246_intervene import lists, metrics, perturb

SEED = 124801
PILOT = 32
ARMS = ('learn', 'shuffle', 'reverse', 'raw', 'reflect', 'base')
FIELDS = ('same_pair', 'same_head', 'other_pair', 'other_head')
EPS = 1.e-12


def response(docs, grade, w, delta):
    scores = docs @ np.vstack([w + delta, w - delta]).T
    plus, minus = np.split(metrics(scores, grade), 2)
    y = (plus - minus).mean(1)
    return np.where(abs(y) > EPS, y, 0.)


def estimate(x, y):
    return np.linalg.solve(np.eye(x.shape[1]) + x.T @ x, x.T @ y)


def basis(delta):
    return delta / (.5 * abs(delta).sum(1, keepdims=True))


def choices(ids, w, raw, beta):
    def move(b):
        return transfer(ids, w, b)[0] if b.any() else raw

    learn, shuffle = map(move, beta.T)
    step = np.stack([learn, shuffle, -learn, raw, -raw, np.zeros_like(w)])
    check((abs(step[:-1]).sum(1) == abs(raw).sum()).all(), 'Matched effort')
    check(not step.sum(1).any() and (abs(step) <= .25 * w).all(), 'Feasible')
    q = w + step
    check(np.array_equal(q, q.astype('e')) and (q > 0.).all(), 'FP16')
    return step


def row(ids, w, raw, docs, grade, r):
    check(np.array_equal(transfer(ids, w, w)[0], raw), 'Strength')
    train, test = (perturb(ids, w, j) for j in (r, r + 1000000))
    x, z = basis(train), basis(test)
    predicted, observed, actions, active, params = [], [], [], [], []
    for i in (0, 1):
        d, g = docs[i::2], grade[i::2]
        fake = np.random.default_rng([SEED, r, i]).permutation(g)
        y = np.column_stack([response(d, label, w, train) for label in (g, fake)])
        b = estimate(x, y)
        params.append(b)
        predicted.append(z @ b[:, 0])
        observed.append(response(d, g, w, test))
        active.append((y != 0).sum(0))
        actions.append(choices(ids, w, raw, b))
    values = []
    for i, step in enumerate(actions):
        scores = docs @ (w + step).T
        values.append(np.column_stack([metrics(scores[j::2], grade[j::2]) for j in (i, 1 - i)]))
    return dict(values=values, steps=actions, active=active, beta=params,
                predicted=predicted, observed=observed)


def cosine(p, y):
    v = np.linalg.norm(p) * np.linalg.norm(y)
    return float((p * y).sum() / v) if v else 0.


def contrast(values):
    means = (values - values[:, :, -1:]).mean(1)
    learned = {k: dict(zip(FIELDS, v.tolist(), strict=True))
               for k, v in zip(ARMS, means.mean(0), strict=True)}
    diff = means[:, :1, 2:] - means[:, 1:, 2:]
    rng = np.random.default_rng(SEED + 1)
    weights = rng.multinomial(len(diff), np.full(len(diff), 1. / len(diff)), size=2000)
    dist = (weights @ diff.mean(2)) / len(diff)
    lower = dict(zip(ARMS[1:], np.quantile(dist, .05, axis=0).tolist(), strict=True))
    return learned, lower, bool((diff.mean(0) > EPS).all() and min(lower.values()) > EPS)


def evaluate(data):
    rows = [row(data['qi'][r], data['qw'][r].astype(float), data['step'][r], docs, grade, r)
            for r, (docs, grade) in enumerate(lists(data))]
    saved = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    learned, lower, wins = contrast(saved['values'])
    p, y = saved['predicted'], saved['observed']
    same, other = cosine(p, y), cosine(p, y[:, ::-1])
    counts = np.bincount((saved['active'][:, :, 0] > 0).sum(1), minlength=3)
    record = dict(learned=learned, lower=lower, same=same, other=other,
                  coverage=counts.tolist(), gate=other > EPS and wins)
    return record, saved
