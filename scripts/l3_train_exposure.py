"""TRAIN-only query map and a decision penalty on a fixed document bank.

A row contains the five disclosed documents first, then unlabelled context.
No retrieval, split selection, teacher call or filesystem access here.
"""

from hashlib import sha256
from typing import NamedTuple

import numpy as np


DISCOUNT = 1. / np.log2(np.arange(2., 12.))
FLAT = np.full(10, DISCOUNT.mean())
FLOOR = 1.e-4


class Bank(NamedTuple):
    weights: np.ndarray
    states: np.ndarray
    basis: np.ndarray
    hits: np.ndarray
    lexical: np.ndarray
    signs: np.ndarray


def exposure(scores, discount=DISCOUNT):
    """Tie-average any exact tie block, including across the cutoff."""
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Expected finite decision scores')
    size = len(scores)
    if not size:
        return np.zeros(0)
    order = np.argsort(-scores, kind='stable')
    ranked = scores[order]
    starts = np.r_[0, 1 + np.flatnonzero(ranked[1:] != ranked[:-1])]
    lengths = np.diff(np.r_[starts, size])
    paid = np.zeros(size)
    paid[:len(discount)] = discount[:size]
    means = np.add.reduceat(paid, starts) / lengths
    result = np.empty(size)
    result[order] = np.repeat(means, lengths)
    return result


def support(old, new):
    if (old.ndim != 1 or new.shape != old.shape or not len(old)
            or not np.isfinite(old).all() or not np.isfinite(new).all()
            or (old < 0).any() or (new < 0).any()
            or not np.array_equal(old > 0, new > 0)):
        raise ValueError('Expected fixed, nonnegative hybrid support')
    return old > 0


def guard(old, new, *, flat=False):
    """SPO+ on rank discounts. Never truncate the auxiliary scores at zero."""
    live = support(old, new)
    base = old[live]
    look = 2. * new[live] - base
    discount = FLAT if flat else DISCOUNT
    delta = exposure(look, discount) - exposure(base, discount)
    grad = np.zeros(len(old))
    grad[live] = 2. * delta
    return float(delta @ look), grad


def anchored_guard(old, new):
    """Only the penalty sees the five displayed logits as fixed landmarks."""
    if len(old) < 5:
        raise ValueError('Missing disclosed documents')
    support(old, new)
    fixed = new.copy()
    fixed[:5] = old[:5]
    cost, grad = guard(old, fixed)
    grad[:5] = 0.
    return cost, grad


def worst_loss(old, new):
    """Maximum tie-averaged nDCG@10 loss over possible relevance assignments."""
    live = support(old, new)
    if not live.any():
        return 0.
    loss = exposure(old[live]) - exposure(new[live])
    prefix = np.cumsum(np.sort(loss)[::-1])
    ideal = np.cumsum(DISCOUNT)[np.minimum(np.arange(len(loss)), 9)]
    return float((prefix / ideal).max(initial=0.))


def move(w, logits):
    """Reserve the floor on every active key; no new keys or mass."""
    relative = np.exp(logits - logits.max())
    scale = (w * relative).sum()
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('Unusable log mass')
    prob = w * relative / scale
    # Ratio form makes the zero map exactly idle.
    new = w * (FLOOR + (1. - FLOOR) * (relative * (w.sum() / scale)))
    if (not np.isfinite(new).all() or (new <= 0).any()
            or not np.isclose(w.sum(), new.sum(), rtol=1.e-12, atol=0.)):
        raise ArithmeticError('Mass constraint failed')
    return new, prob


def margins(scores, signs):
    """Four 3 vs 2 and four useful vs explicit zero; never label the bank."""
    if signs.shape != (2,) or not (abs(signs) == 1).all():
        raise ValueError('Expected two disclosed signs')
    high = np.array([0, 2]) + (signs < 0)
    pos = np.r_[np.repeat(high, 2), np.arange(4)]
    neg = np.r_[np.tile(high ^ 1, 2), [4] * 4]
    gaps = scores[pos] - scores[neg]
    slope = -np.exp(-np.logaddexp(0., gaps)) / len(gaps)
    grad = np.zeros(len(scores))
    np.add.at(grad, pos, slope)
    np.add.at(grad, neg, -slope)
    return float(np.logaddexp(0., -gaps).mean()), grad


def encode(weights, states, basis, matrix):
    """Query-only inference: no document, label, calibration or guard."""
    w, h, e, matrix = (np.asarray(a, dtype=float) for a in
                       (weights, states, basis, matrix))
    if (w.ndim != 1 or h.ndim != 2 or len(h) != len(w) or not h.shape[1]
            or h.shape != e.shape or matrix.shape != (h.shape[1], h.shape[1])
            or not all(np.isfinite(a).all() for a in (w, h, e, matrix))
            or (w < 0).any() or not (w > 0).any()):
        raise ValueError('Invalid query')
    live = w > 0
    logits = ((h[live] @ matrix.T) * e[live]).sum(1)
    result = np.zeros_like(w)
    result[live] = move(w[live], logits)[0]
    return result


def validate(bank, matrix, alpha, temperature):
    w, h, e, hits, lex, signs = (np.asarray(a, dtype=float) for a in bank)
    if (w.ndim != 1 or h.ndim != 2 or len(h) != len(w) or not h.shape[1]
            or h.shape != e.shape or matrix.shape != (h.shape[1], h.shape[1])
            or lex.ndim != 1 or len(lex) < 5 or hits.shape != (len(lex), len(w))
            or min(alpha, temperature) <= 0.
            or not all(np.isfinite(a).all() for a in (*bank, matrix, alpha, temperature))
            or (w < 0).any() or not (w > 0).any()
            or (hits < 0).any() or (lex < 0).any()):
        raise ValueError('Invalid bank or frozen calibration')
    return Bank(w, h, e, hits, lex, signs)


def zero_price(bank, alpha, temperature):
    """If <= 1, even a free query cannot improve human loss plus unit TV."""
    w, _, _, hits, lex, signs = bank
    w, hits, lex = (np.asarray(a, dtype=float) for a in (w, hits, lex))
    scores = (hits @ w + alpha * lex) / temperature
    _, grad = margins(scores, signs)
    return float(w.sum() * np.ptp(grad @ hits[:, w > 0] / temperature))


def objective(bank, matrix, alpha, temperature, arm):
    """One training example, returning loss terms, analytic subgradient and query."""
    if arm not in ('plain', 'flat', 'rank', 'displaced', 'anchors'):
        raise ValueError('Unknown decision control')
    w, h, e, hits, lex, signs = validate(bank, matrix, alpha, temperature)
    live = w > 0
    w, h, e, hits = w[live], h[live], e[live], hits[:, live]
    mass = w.sum()
    logits = ((h @ matrix.T) * e).sum(1)
    new, prob = move(w, logits)
    scores = (hits @ new + alpha * lex) / temperature
    human, delta = margins(scores, signs)
    grad = delta @ hits / temperature
    tv = abs(new - w).sum() / (2. * mass)
    grad += np.sign(new - w) / (2. * mass)
    risk = 0.
    if arm != 'plain':
        # Rotate *contributions* not weights: preserve each old hybrid
        # score while breaking the alignment of drift with key identity.
        base = (hits @ w + alpha * lex) / temperature
        if arm == 'displaced':
            hits = np.roll(hits * w, 1, axis=1) / w
            scores = base + hits @ (new - w) / temperature
        if arm == 'anchors':
            risk, change = anchored_guard(base, scores)
        else:
            risk, change = guard(base, scores, flat=arm == 'flat')
        grad += change @ hits / temperature
    slope = (1. - FLOOR) * mass * prob * (grad - prob @ grad)
    gradient = (e.T * slope) @ h
    terms = np.array([human, tv, risk])
    if not np.isfinite(terms).all() or not np.isfinite(gradient).all():
        raise ArithmeticError('Non-finite objective')
    query = np.zeros(len(live))
    query[live] = new
    return terms, gradient, query


def match_transport(weights, actions):
    """Contract query rays for diagnosis only. No labels or bank at inference."""
    if (weights.ndim != 1 or actions.ndim != 2 or len(actions) < 2
            or actions.shape[1] != len(weights) or not (weights > 0).any()
            or not np.isfinite(actions).all() or not np.isfinite(weights).all()
            or (weights < 0).any() or (actions < 0).any()
            or not np.all((actions > 0) == (weights > 0))
            or not np.allclose(actions.sum(1), weights.sum(), rtol=1e-12, atol=0.)):
        raise ValueError('Unmatched support or mass')
    diff = actions - weights
    distances = abs(diff).sum(1)
    if distances.min() == 0.:
        return np.broadcast_to(weights, actions.shape).copy()
    return weights + diff * (distances.min() / distances)[:, None]


def fit(banks, alpha, temperature, arm, seed):
    """One fold of 192 training rows; never substitute the best epoch."""
    if len(banks) != 192 or seed not in (31011, 31013, 31019):
        raise ValueError('Unexpected fold or seed')
    rng = np.random.default_rng(seed)
    width = banks[0].states.shape[1]
    matrix = np.zeros((width, width))
    first, second = np.zeros_like(matrix), np.zeros_like(matrix)
    order = sha256()
    active = steps = 0

    def evaluate():
        rows = [objective(b, matrix, alpha, temperature, arm)[0] for b in banks]
        return np.mean(rows, axis=0)

    start = evaluate()
    prices = np.array([zero_price(b, alpha, temperature) for b in banks])
    if not np.isfinite(prices).all():
        raise ArithmeticError('Invalid zero-map bound')
    for _ in range(8):
        indexes = rng.permutation(192)
        order.update(indexes.astype('<i8').tobytes())
        for batch in np.split(indexes, 8):
            grad = np.zeros_like(matrix)
            for i in batch:
                terms, slope, _ = objective(banks[i], matrix, alpha, temperature, arm)
                grad += slope
                active += int(terms[2] > 1.e-12)
            grad /= len(batch)
            steps += 1
            first = .9 * first + .1 * grad
            second = .999 * second + .001 * grad**2
            if not np.isfinite(second).all():
                raise ArithmeticError('Invalid Adam state')
            bias = first / (1. - .9**steps)
            rms = np.sqrt(second / (1. - .999**steps))
            matrix -= .005 * bias / (rms + 1.e-8)
    end = evaluate()
    return matrix, dict(
        start=start.tolist(), end=end.tolist(), seed=seed, steps=steps,
        order=order.hexdigest(), active=active,
        idle_certified=int((prices < 1. - 1.e-10).sum()),
        interpretable=bool(end.sum() <= start.sum() and (arm == 'plain' or active)),
    )
