"""Post-lock diagnostic only. No oracle labels may enter an encoder."""

from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

from l1_encode import bind, check, digest
from l13_scores import SEEDS
from l15_slates import DATA, OUT, receipt
from l19_head import bank
from l111_pairs import margins, read, weights
from l111_review import possible

RADIUS = .25
EPS = 1.e-6


def solve(x, m, focus, pad=None):
    """Find one bounded query change across all rows, keeping strict wins."""
    if pad is None:
        pad = np.full_like(m, 2 * EPS)
    upper = m + RADIUS * np.abs(x).sum(1)
    active = focus & (m <= 0.) & (upper > EPS)
    if not active.any():
        return np.zeros(x.shape[1])
    # Cap each repair at one unit, rather than maximizing already safe margins.
    n = int(active.sum())
    keep = m > 0.
    ax = sparse.vstack([sparse.csr_matrix(-x[keep]), sparse.csr_matrix(-x[active])])
    slack = sparse.vstack([sparse.csr_matrix((keep.sum(), n)), sparse.diags(pad[active] - m[active])])
    lhs = sparse.hstack([ax, slack], format='csr')
    rhs = np.r_[m[keep] - np.minimum(m[keep], pad[keep]), np.zeros(n)]
    obj = np.r_[np.zeros(x.shape[1]), -np.ones(n)]
    fit = linprog(obj, A_ub=lhs, b_ub=rhs,
                  bounds=[(-RADIUS, RADIUS)] * x.shape[1] + [(None, 1.)] * n,
                  method='highs')
    check(fit.success, 'Query LP failed')
    u = fit.x[:x.shape[1]]
    check(np.abs(u).max() <= RADIUS + 1.e-8, 'Out of range')
    check((m[keep] + x[keep] @ u >= np.minimum(m[keep], pad[keep]) - 2.e-7).all(),
          'Baseline safeguard')
    return u


def reach(q, d, e, lexical, w):
    queries = e[:, :2].ravel()
    good, bad = e[:, [2, 3]].ravel(), e[:, [3, 2]].ravel()
    before = np.zeros(len(queries))
    cap = np.zeros_like(before)
    blocks = []
    for i in np.unique(queries):
        ix = np.flatnonzero(queries == i)
        v = q[i].astype('d')
        a, b = [d[k[ix]][:, v.indices].astype('d') for k in (good, bad)]
        x = (a - b).toarray() * v.data
        # Half-precision round-to-nearest allowance; actually rescore below.
        pad = 2 * EPS + (1 + RADIUS) * ((a + b) @ v.data) / 2048
        before[ix] = x.sum(1) + lexical.ravel()[ix]
        cap[ix] = before[ix] + RADIUS * np.abs(x).sum(1)
        blocks.append((i, ix, x, pad))
    focus = (cap.reshape(-1, 2) > EPS).all(1)
    shared = before.copy()
    rounded = q.copy()
    for i, ix, x, pad in blocks:
        delta = solve(x, before[ix], focus[ix // 2], pad)
        shared[ix] += x @ delta
        sl = slice(q.indptr[i], q.indptr[i + 1])
        rounded.data[sl] = (q.data[sl] * (1. + delta)).astype('f2')
    check((rounded.data > 0.).all(), 'Dropped postings')
    real = margins(rounded, d, e) + lexical
    ref = margins(q, d, e) + lexical

    def rate(m):
        return float(w @ (m.reshape(-1, 2) > 0.).all(1))

    check((shared <= cap + 1.e-8).all(), 'Exceeded continuous bound')
    joint = (ref > 0.).all(1)
    wins = (real > 0.).all(1)
    return dict(base=rate(ref), continuous=rate(before), individual_cap=rate(cap),
                shared=rate(shared), fp16=rate(real), fp16_lost=float(w @ (joint & ~wins)),
                fp16_fixed=float(w @ (~joint & wins)), queries=len(blocks))


def direction(z, arm, w, alpha):
    m = z['base'] + alpha * z['lexical']
    moves = [z[f'{arm}-{seed}'] - z['base'] for seed in SEEDS]
    missed = m <= 0.
    helpful = np.mean([u > 0. for u in moves], axis=0)
    odds = w @ (helpful * missed).mean(1) / (w @ missed.mean(1))
    bound = np.mean([possible(m, u) for u in moves], axis=0)
    relative = np.abs(np.stack(moves)[:, m < -EPS] / m[m < -EPS])
    return dict(infinite_gain=float(w @ bound), right_sign=float(odds),
                relative_raw=np.quantile(relative, [.5, .95]).tolist())


def main():
    audit, lock = receipt('audit'), receipt('lock')
    check(digest(OUT / 'lock.json') == audit['lock'], 'Training lock')
    check(digest(OUT / 'parts.json') == lock['config']['manifests']['parts'], 'Parts')
    check(digest(OUT / 'cross.json') == lock['config']['manifests']['cross'], 'Inputs')
    path = DATA / 'hold-margins.npz'
    check(digest(path) == audit['hold']['sha'], 'Hold margins')
    e, groups = read('hold')
    w = weights(groups)
    q, d = (bank('cross', r)[0] for r in ('query', 'document'))
    alpha = lock['stats']['calibration']['alpha']
    with np.load(path, allow_pickle=False) as z:
        check(np.array_equal(groups, z['groups']), 'Wrong group order')
        check(np.array_equal(margins(q, d, e), z['base']), 'Wrong reference')
        out = reach(q, d, e, alpha * z['lexical'], w)
        arms = {k: direction(z, k, w, alpha) for k in ('U', 'O', 'X', 'N', 'A', 'R')}
    result = dict(code=digest(Path(__file__)), audit=digest(OUT / 'audit.json'),
                  query_oracle=out, direction=arms)
    bind(OUT / 'reach.json', result)
    print(result)


if __name__ == '__main__':
    main()
