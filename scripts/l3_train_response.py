"""Conditional TRAIN diagnostic. No fitting, retrieval, labels or file access."""

import math

import numpy as np

from l3_supply import require


RADIUS = .25
EPS = 1.e-10
TEMP = .04434809967191162


def dot(a, b):
    return float(np.sum(a * b))


def checked(*parts):
    shape = parts[0].shape
    require(len(shape) == 2 and 0 < shape[0] == shape[1] <= 128
            and all(x.shape == shape and x.dtype == np.float64
                    and np.isfinite(x).all() for x in parts), 'Response matrix')


def feature(weights, states, basis, difference):
    """One high-minus-low document contrast on active keys, no lexical change."""
    w, h, e, x = (np.asarray(a, dtype=np.float64)
                  for a in (weights, states, basis, difference))
    require(w.ndim == 1 and 0 < len(w) <= 64 and w.shape == x.shape
            and np.isfinite(x).all() and np.all(np.abs(x) <= 65504.)
            and np.all((0. < w) & (w <= 65504.))
            and h.shape == e.shape == (len(w), 128)
            and all(np.allclose(np.linalg.norm(y, axis=1), 1., rtol=0., atol=1.e-5)
                    for y in (h, e)), 'Active features')
    centered = w * (x - (w @ x) / w.sum())
    return (e.T * centered) @ h / TEMP


def outward(head, base):
    """Remove the tangent component of the matched secant at the endpoint."""
    checked(head, base)
    u, s, vh = np.linalg.svd(head, full_matrices=False)
    require(max(s[0], np.linalg.norm(base, ord=2)) <= RADIUS + 1.e-12, 'Head cap')
    k = int(np.sum(abs(s - RADIUS) <= EPS))
    if not k:
        return np.zeros_like(head)
    left, right = u[:, :k], vh[:k]
    block = left.T @ (head - base) @ right.T
    values, vectors = np.linalg.eigh((block + block.T) * .5)
    return (left @ vectors * np.maximum(values, 0.)) @ (vectors.T @ right)


def topic(features, margins, change, normal):
    """All 3 x 2 pairs. Inputs are already aligned and temperature-scaled.

    Rows: original error, win, tie. Columns within each component:
    signed mass, gain and harm, for all, both endpoints wrong, both right.
    Components: actual, outward, tangent. Conflicts between observed and
    reconstructed signs are returned separately, not treated as evidence.
    Unavailable pairs stay in the topic denominator.
    """
    checked(change, normal)
    n = len(margins)
    require(n > 0, 'Missing pairs')
    forms = np.zeros((3, *change.shape))
    values = np.zeros((3, 3, 9))
    counts = np.zeros(4, dtype=np.int64)
    conflicts = np.zeros(3, dtype=np.int64)
    for mat, scores in zip(features, margins, strict=True):
        if mat is None or scores is None:
            require(mat is scores is None, 'Support mismatch')
            counts[3] += 1
            continue
        checked(mat, change)
        frozen, before, after = scores
        require(all(math.isfinite(v) for v in scores), 'Margins')
        i = 0 if frozen < 0 else 1 if frozen > 0 else 2
        counts[i] += 1
        forms[i] += mat
        delta, capped = dot(mat, change), dot(mat, normal)
        observed = after - before
        require(abs(delta - observed) <= EPS, 'Margin reconstruction')
        conflicts[i] += np.sign(observed) != np.sign(delta)
        components = (observed, capped, delta - capped)
        for row, amount in zip(values[i], components, strict=True):
            terms = (amount, max(0., amount), max(0., -amount))
            row[:3] += terms
            if before < 0 and after < 0:
                row[3:6] += terms
            if before > 0 and after > 0:
                row[6:] += terms
    return counts, forms / n, values / n, conflicts


def upper(head, direction, residual, budget):
    """Upper bound on the support of the two intersecting norm balls."""
    nuclear = np.linalg.svd(residual, compute_uv=False).sum()
    first = RADIUS * nuclear
    second = dot(residual, head)
    last = budget * np.linalg.norm(direction - residual)
    # Allow roundoff in the two large terms even if their difference is tiny.
    pad = 256 * len(head) * np.finfo(float).eps * (first + abs(second) + last)
    return float(first - second + last + pad)


def certificate(head, base, error, keep):
    """Bound a shared extra dose, never propose or return a model."""
    checked(head, base, error, keep)
    require(max(np.linalg.norm(w, ord=2) for w in (head, base))
            <= RADIUS + 1.e-12, 'Head cap')
    change = head - base
    budget = float(np.linalg.norm(change))
    gain, preservation = dot(error, change), min(0., dot(keep, change))
    require(np.isfinite([gain, preservation]).all(), 'Target')
    result = dict(budget=budget, target=[gain, preservation])
    if gain <= EPS:
        return dict(result, status='no_positive_target')

    # Never spend the target tolerance on an overshoot of either norm.
    safety = 32 * len(head) * np.finfo(float).eps
    pads = [safety * budget * np.linalg.norm(x) for x in (error, keep)]
    require(np.isfinite(pads).all(), 'Unbounded roundoff')
    low, high = -gain, math.inf
    best = dict(error=0., keep=0., size=0.)
    dual = None
    for j in range(9):
        p = j / 8.
        direction = p * error + (1. - p) * keep
        target = p * gain + (1. - p) * preservation
        length = np.linalg.norm(direction)
        require(math.isfinite(length), 'Mixture')
        bound = min(upper(head, direction, r, budget)
                    for r in (np.zeros_like(head), direction))
        if length > 0:
            for scale in (.25, 1., 4., 16.):
                t = scale * budget / length
                require(0. < t < math.inf, 'Step')
                u, s, vh = np.linalg.svd(head + t * direction)
                move = (u * np.minimum(s, RADIUS)) @ vh - head
                residual = direction - move / t
                bound = min(bound, upper(head, direction, residual, budget))
                # A dual probe is not itself a certified primal step.
                move *= (1. - 2 * safety) * budget / max(budget, np.linalg.norm(move))
                trial = head + move
                radius = np.linalg.norm(trial, ord=2)
                if radius > RADIUS - 2 * safety:
                    move = trial * ((RADIUS - 2 * safety) / radius) - head
                a, b = dot(error, move), dot(keep, move)
                slack = min(a - gain - pads[0], b - preservation - pads[1])
                if slack > low:
                    size = np.linalg.norm(move)
                    radius = np.linalg.norm(head + move, ord=2)
                    if size > budget * (1. - safety) or radius > RADIUS - safety:
                        continue
                    best = dict(error=a, keep=b, size=float(size), radius=float(radius),
                                p=p, scale=scale)
                    low = slack
        bound += p * pads[0] + (1. - p) * pads[1]
        if bound - target < high:
            high = float(bound - target)
            dual = dict(p=p, upper=float(bound), target=target)
    require(math.isfinite(high) and low <= high + EPS
            and not (low >= -EPS and high < -EPS), 'Inconsistent certificates')
    status = 'witness' if low >= -EPS else 'blocked' if high < -EPS else 'unresolved'
    return dict(result, status=status, lower_slack=low, upper_slack=high,
                primal=best, dual=dual)
