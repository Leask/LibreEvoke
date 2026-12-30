"""Separate common gain from transferable semantic margin contrasts."""

import numpy as np

from l1_encode import check

DRAWS = 4095
SEED = 113701
PARTS = {'total': slice(1), 'semantic': slice(1, 2), 'cells': slice(2, 10)}


def basis(x, w):
    check(x.ndim == 2 and x.shape[1] == 10, 'Ten margins')
    check(w.shape == (len(x),) and min(w) > 0 and np.isclose(w.sum(), 1.), 'Mass')
    gram = (x.T * w) @ x
    values = np.linalg.eigvalsh(gram)
    check(values[0] > 1.e-10 * values[-1], 'Lost margin rank')
    total = np.ones(10)
    total /= np.sqrt(total @ gram @ total)
    sem = np.r_[0., np.ones(9)]
    sem -= (sem @ gram @ total) * total
    sem /= np.sqrt(sem @ gram @ sem)
    h = np.column_stack([total, sem])
    cells = np.eye(10)[:, 1:]
    residual = cells - h @ (h.T @ gram @ cells)
    check(np.max(abs(residual.sum(axis=1))) < 1.e-8, 'Residual sum')
    eig, u = np.linalg.eigh(residual.T @ gram @ residual)
    check(np.sum(eig > 1.e-10 * eig[-1]) == 8, 'Expected eight contrasts')
    z = np.column_stack([h, residual @ u[:, 1:] / np.sqrt(eig[1:])])
    err = float(np.max(abs(z.T @ gram @ z - np.eye(10))))
    check(err < 1.e-8, 'Whitening')
    return z, gram, dict(error=err, condition=float(values[-1] / values[0]))


def offdiag(x):
    n = len(x)
    check(n > 1, 'At least two queries')
    s = x.sum(axis=0)
    return float((s @ s - np.square(x).sum()) / (n * (n - 1)))


def summarize(a, b, placebo, signs):
    check(a.shape == b.shape and len(a) > 1, 'Bank shape')
    n = len(a)
    la, lb = a.mean(axis=0), b.mean(axis=0)
    cross = float(la @ lb)
    worst = float((n * cross - max(np.max(a @ lb), np.max(b @ la))) / (n - 1))
    left, right = signs
    shuffled = ((left @ a) * (right @ b)).sum(axis=1) / n ** 2
    cutoff = float(np.quantile(shuffled, .95, method='higher'))
    ua, ub = offdiag(a), offdiag(b)
    gate = min(ua, ub, worst) > 0 and cross > max(placebo, cutoff)
    return dict(a=ua, b=ub, cross=cross, worst=worst, null95=cutoff,
                placebo=placebo, passed=bool(gate))


def group(values, edges, k):
    check(k > 0 and len(edges) % k == 0, 'Pairs per query')
    a, b = edges.T
    ids = edges.reshape(-1, 2 * k) // 8
    check((ids == ids[:, :1]).all() and len(np.unique(ids)) == len(ids), 'Query roster')
    delta = values[a] - values[b]
    return delta.reshape(-1, k, values.shape[1]).mean(axis=1)


def analyze(train, mass, banks):
    z, gram, info = basis(train, mass)
    a, b = banks['source_a'], banks['source_b']
    check(all(t.shape == a.shape for t in banks.values()), 'Matched banks')
    full = float(a.mean(0) @ np.linalg.solve(gram, b.mean(0)))
    transformed = {k: t @ z for k, t in banks.items()}
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1., 1.], size=(2, DRAWS, len(a)))
    pieces = {}
    for name, cols in PARTS.items():
        left, right = (transformed['null_' + key][:, cols] for key in 'ab')
        placebo = float(left.mean(0) @ right.mean(0))
        left, right = (transformed['source_' + key][:, cols] for key in 'ab')
        pieces[name] = summarize(left, right, placebo, signs)
    error = abs(full - sum(row['cross'] for row in pieces.values()))
    check(error <= 1.e-8 * max(1., abs(full)), 'Full inner product')
    return dict(metric=info, full=full, error=error, parts=pieces)
