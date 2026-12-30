"""Cross-fitted soft gain/loss targets for an optional lexical posting."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from l1_encode import check
from l2_addition import EPS

HEADS = ('Token', 'Permuted', 'Attributes')
BASES = ('None', 'IDF', 'Complete')
PENALTY = 1.e-4


def target(g):
    check(np.isfinite(g).all() and np.max(np.abs(g)) <= 1. + 1.e-12, 'Utility range')
    return np.column_stack([g.clip(0., 1.), (-g).clip(0., 1.)])


def loss(params, x, y, weight):
    coef = params.reshape(x.shape[1], 2)
    logits = x @ coef
    logz = logsumexp(np.column_stack((logits, np.zeros(len(y)))), axis=1)
    value = weight @ (logz - (y * logits).sum(1)) + .5 * PENALTY * np.square(coef[1:]).sum()
    p = np.exp(logits - logz[:, None])
    grad = x.T @ ((p - y) * weight[:, None])
    grad[1:] += PENALTY * coef[1:]
    return float(value), grad.ravel()


def fit(x, g, owner):
    y = target(g)
    _, group, count = np.unique(owner, return_inverse=True, return_counts=True)
    w = 1. / (len(count) * count[group])
    init = np.zeros((x.shape[1], 2))
    prior = w @ y
    check(prior.min() > 0. and prior.sum() < 1., 'Degenerate prior')
    init[0] = np.log(prior / (1. - prior.sum()))
    result = minimize(loss, init.ravel(), args=(x, y, w), method='L-BFGS-B', jac=True,
                      options={'maxiter': 250, 'gtol': 1.e-7, 'ftol': 1.e-12})
    check(result.success and np.isfinite(result.fun), str(result.message))
    meta = dict(steps=int(result.nit), loss=float(result.fun), gradient=float(abs(result.jac).max()),
                questions=len(count), keys=len(y))
    return result.x.reshape(init.shape), meta


def transform(blocks, train):
    xs, centers, scales = [np.ones((len(train), 1))], [], []
    for raw in blocks:
        a = raw[train].astype(float)
        mean = a.mean(0)
        std = np.maximum(a.std(0), 1.e-5)
        centers.append(mean)
        scales.append(std)
        xs.append(np.clip((raw - mean) / std, -5., 5.) / np.sqrt(a.shape[1]))
    return np.hstack(xs), np.concatenate(centers), np.concatenate(scales)


def permutation(owner):
    check((np.diff(owner) >= 0).all(), 'Action order')
    rng = np.random.default_rng(24002)
    order = np.arange(len(owner))
    _, start, counts = np.unique(owner, return_index=True, return_counts=True)
    for lo, count in zip(start, counts, strict=True):
        rng.shuffle(order[lo:lo + count])
    check(np.array_equal(owner[order], owner), 'Query mix')
    return order


def crossfit(blocks, gain, owners, folds):
    pred = np.full(len(gain), np.nan)
    traces, weights, centers, scales = [], [], [], []
    for k in range(5):
        test = folds[owners] == k
        train = ~test
        check(test.any() and train.any(), 'Fold is empty')
        x, center, scale = transform(blocks, train)
        model, trace = fit(x[train], gain[train], owners[train])
        logits = x[test] @ model
        probs = softmax(np.column_stack((logits, np.zeros(len(logits)))), axis=1)
        pred[test] = probs[:, 0] - probs[:, 1]
        weights.append(model)
        centers.append(center)
        scales.append(scale)
        traces.append(trace)
    check(np.isfinite(pred).all(), 'Prediction')
    return pred, traces, dict(weights=weights, centers=centers, scales=scales)


def pick(estimate, owners, original, n):
    chosen = np.full(n, -1, dtype=int)
    values = np.full(n, EPS)
    for value, i, j in zip(estimate, owners, original, strict=True):
        if value > values[i]:
            values[i], chosen[i] = value, j
    return chosen


def decision(delta, work):
    contrasts = [k for k in HEADS + BASES if k != 'Token']
    quality = all(delta[k]['ndcg']['mean'] >= .002 and delta[k]['ndcg']['ci'][0] > 0.
                  for k in contrasts)
    recall = all(delta[k]['recall']['ci'][0] >= -.002 for k in ('None', 'Complete'))
    visits = all(work['Token'][k] <= work['Complete'][k] for k in ('mean', 'p95'))
    return dict(quality=quality, recall=recall, visits=visits, passed=quality and recall and visits)
