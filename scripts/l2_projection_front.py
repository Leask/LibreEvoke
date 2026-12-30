"""Distill lost semantic score differences into a shared query-only map."""

import numpy as np

from l1_encode import check


def leaders(scores, eligible, count=64):
    """Descending score then smaller global ID, without sorting the full pool."""
    x = scores[eligible]
    check(count <= len(x) and count > 0, 'Leader count')
    floor = np.partition(x, -count)[-count]
    high = eligible[x > floor]
    ties = eligible[x == floor]
    chosen = np.r_[high, ties[:count - len(high)]]
    return chosen[np.lexsort((chosen, -scores[chosen]))]


def competitors(full, masked, pool, rng, count=64):
    head = np.union1d(leaders(full, pool, count), leaders(masked, pool, count))
    check(2 * len(head) <= len(pool), 'Sampling pool')
    # Sample complement positions without constructing a new full-size pool.
    removed = np.searchsorted(pool, head)
    np.testing.assert_array_equal(pool[removed], head)
    pos = rng.choice(len(pool) - len(head), size=len(head), replace=False)
    shift = np.searchsorted(removed - np.arange(len(head)), pos, side='right')
    random = pool[pos + shift]
    check(not np.intersect1d(random, head).size and len(np.unique(random)) == len(head), 'Overlap')
    return head, random


def omission(e, lost):
    check(np.all(lost >= 0.) and (lost.sum(1) > 0.).all(), 'Missing mass')
    return np.einsum('bi,bij->bj', lost / lost.sum(1, keepdims=True), e)


def moments(x, keep, verify=False):
    centered = x - np.mean(x, axis=0)
    norm = float((centered ** 2).sum())
    if not norm:
        return np.zeros((x.shape[1], x.shape[1])), np.zeros(x.shape[1]), 0.
    z = centered / np.sqrt(norm)
    retained = z * keep
    y = z[:, ~keep].sum(1)
    a, b, c = retained.T @ retained, retained.T @ y, float(y @ y)
    if verify:
        r = np.linspace(-.23, .22, len(keep))
        gap = x[:, keep] @ r[keep] - x[:, ~keep].sum(1)
        all_pairs = np.triu((gap[:, None] - gap[None, :]) ** 2, 1).sum()
        np.testing.assert_allclose(all_pairs / (len(x) * norm), r @ a @ r - 2. * r @ b + c,
                                   rtol=1.e-9, atol=1.e-12)
    return a, b, c


def offsets(e, m, w):
    return np.einsum('bij,bj->bi', e, m @ w.T)


def quad(a, r):
    return np.einsum('bij,bj->bi', a, r)


def losses(design, r):
    a, b, c = design
    return (r * (quad(a, r) - 2. * b)).sum(1) + c


def risk(e, m, design, w):
    a, b, _ = design
    r = offsets(e, m, w)
    slope = 2. * (quad(a, r) - b) / len(r)
    grad = np.einsum('bi,bij->bj', slope, e).T @ m + w / len(w)
    raw = losses(design, r).mean()
    return float(raw + (w ** 2).sum() / (2 * len(w))), float(raw), grad


def solve(e, m, design):
    w = np.zeros((e.shape[2], e.shape[2]))
    trace = []
    for step in range(33):
        cost, raw, grad = risk(e, m, design, w)
        u, _, vt = np.linalg.svd(grad, full_matrices=False)
        direction = -.25 * (u @ vt) - w
        gap = -float((grad * direction).sum())
        check(gap >= -1.e-10 and np.isfinite(cost), 'Gap')
        check(not trace or cost <= trace[-1][0] + 1.e-12, 'Line search')
        trace.append((cost, raw, gap))
        if gap <= 1.e-10 or step == 32:
            break
        r = offsets(e, m, direction)
        curvature = 2. * np.mean((r * quad(design[0], r)).sum(1)) + (direction ** 2).sum() / len(w)
        check(curvature > 0., 'Curvature')
        w += min(gap / curvature, 1.) * direction
    check(np.linalg.norm(w, 2) <= .25 + 1.e-10, 'Spectral')
    return w, np.asarray(trace)
