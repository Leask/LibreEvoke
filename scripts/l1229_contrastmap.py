"""Learn a linear map from query contrasts to signed document gaps."""

import numpy as np
from scipy.linalg import solve

from l1_encode import check
from l1202_crosscodes import unpack
from l1216_companions import score
from l1217_oddpair import gate
from l1226_queryfield import representation
from l1228_slotreach import best_permutations

SEED = 122901
ARMS = ('full', 'local', 'diagonal', 'uncentered', 'flipped', 'shuffled', 'strength')
FIELDS = ('replaced', 'wins', 'net', 'private', 'repairs', 'loss')
GRID = 2 ** 32


def normalize(x):
    length = np.sqrt(x.multiply(x).sum(1).A1)
    return x.multiply((1. / np.where(length > 0., length, 1.))[:, None]).tocsr()


def ridge(x, y):
    gram = (x @ x.T).toarray()
    lhs = gram + np.eye(len(gram))
    inv = solve(lhs, np.eye(len(gram)), assume_a='pos')
    check(np.allclose(lhs @ inv, np.eye(len(inv)), atol=1.e-11), 'Solve')
    diag = x.multiply(y).sum(0).A1 / (1. + x.multiply(x).sum(0).A1)
    yy = (y @ y.T).toarray()
    # At the optimum, residual = -inv @ Y and total loss = tr(inv @ Y @ Y.T).
    start = float(np.trace(yy))
    end = float((inv * yy).sum())
    return inv, diag, start, end


def train(source):
    q = representation(source['qi'], source['qw'].astype(float), 'full')
    x = normalize(q[::2] - q[1::2])
    doc = unpack(source['di'], source['dw'])
    y = normalize((doc[::10] - doc[1::10]).multiply(source['target'][:, None]).tocsr())
    inv, diag, start, end = ridge(x, y)
    n = x.shape[0]
    check(n % 2 == 0 and end < start, 'No decrease')
    flip = np.random.default_rng(SEED).permutation(np.arange(n) % 2 * 2 - 1)
    order = np.random.default_rng(SEED + 1).permutation(n)
    params = dict(inv=inv, diag=diag, shift=q.mean(0).A1, flip=flip, order=order)
    return (x, y, params), dict(start=start, end=end)


def priorities(model, ids, w):
    x, y, p = model
    q = representation(ids, w, 'full')
    kernel = (q @ x.T).toarray()
    center = x @ p['shift']
    centered = kernel - center
    coeff = np.einsum('ij,jk->ik', centered, p['inv'])
    raw = np.einsum('ij,jk->ik', kernel, p['inv'])

    def project(c, dst):
        out = dst.T @ c.T
        return np.take_along_axis(out.T, ids, axis=1)

    v = w / np.linalg.norm(w, axis=1, keepdims=True)
    scores = dict(full=project(coeff, y), uncentered=project(raw, y),
                  flipped=project(coeff * p['flip'], y),
                  shuffled=project(coeff, y[p['order']]), strength=w,
                  diagonal=(v - p['shift'][ids]) * p['diag'][ids])
    return {k: np.rint(val * GRID) / GRID for k, val in scores.items()}


def assign_one(step, priority, w, local):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit) * unit
    candidates = best_permutations(step, priority, cap, local)
    return candidates[int(np.argmax(candidates @ priority))]


def encode(model, ids, w, prior):
    outputs = {k: [] for k in ARMS}
    saved = {}
    for lo in range(0, len(ids), 32):
        rows = slice(lo, lo + 32)
        values = priorities(model, ids[rows], w[rows])
        for k, val in values.items():
            saved.setdefault('priority_' + k, []).append(val)
        for k in ARMS:
            priority = values['full' if k == 'local' else k]
            for args in zip(prior[rows], priority, w[rows], strict=True):
                outputs[k].append(assign_one(*args, k == 'local'))
    steps = {k: np.stack(v) for k, v in outputs.items()}
    steps.update(reverse=-steps['full'], base=np.zeros_like(w))
    for k, delta in steps.items():
        check(np.array_equal(w + delta, (w + delta).astype('e')) and (w + delta > 0.).all(), 'FP16')
        if k == 'base':
            continue
        same = (np.sort(delta) == np.sort(prior)).all(1)
        inverted = (np.sort(delta) == np.sort(-prior)).all(1)
        check((same | inverted).all(), 'Signed multiset')
    return steps, {k: np.vstack(v) for k, v in saved.items()}


def evaluate(source, target, prior, earlier):
    model, info = train(source)
    ids, w = target['qi'], target['qw'].astype(float)
    steps, extra = encode(model, ids, w, prior)
    for i in (0, len(ids) - 1):
        one = encode(model, ids[i:i + 1], w[i:i + 1], prior[i:i + 1])[0]
        for k in steps:
            check(np.array_equal(one[k][0], steps[k][i]), 'Single-query replay')
    scores, saved = score(target, steps)
    learned = {}
    for k in ARMS:
        changed = (prior == 0.) & (steps[k] != 0.)
        learned[k] = dict(replaced=int(changed.sum()), **scores[k])
    if earlier is not None:
        check(scores['base'] == earlier['base'], 'Baseline drift')
        scores.update({'old_' + k: v for k, v in earlier.items() if k != 'base'})
    tests = gate(scores)
    results = dict(learned=learned, scores=scores, gate=tests, passed=all(tests.values()),
                   touched=int(np.count_nonzero(prior)), **info)
    return results, dict(**model[2], **extra, **saved)
