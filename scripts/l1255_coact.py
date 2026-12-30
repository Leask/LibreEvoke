"""Measure portability of document interactions before ranking."""

import numpy as np

from l1_encode import check

RANK = 10
WIDTH = 64
PILOT = 32
SEED = 125501
ARMS = ('coact', 'diagonal', 'permuted', 'old')


def covariance(bank, ids):
    columns = bank[:, ids]
    n = columns.shape[0]
    mean = columns.sum(axis=0).A1 / n
    moment = (columns.T @ columns).toarray() / n
    return moment - np.outer(mean, mean)


def strongest(matrix, residual):
    a = residual @ matrix @ residual
    eigen, vectors = np.linalg.eigh((a + a.T) * .5)
    order = np.argsort(-abs(eigen), kind='stable')
    strengths = abs(eigen[order])
    check(strengths[0] > 0., 'No spectral signal')
    gap = (strengths[RANK - 1] - strengths[RANK]) / strengths[0]
    check(gap > 1.e-12, 'Ambiguous cutoff')
    return vectors[:, order[:RANK]], gap


def bases(x, cov, row, source):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    old = u[:, s > 1.e-10 * s[0]]
    check(old.shape == (WIDTH, RANK) and abs(old.sum(0)).max() < 1.e-9, 'Old span')
    residual = np.eye(WIDTH) - 1. / WIDTH - old @ old.T
    diag = np.diag(np.diag(cov))
    coact, g = strongest(cov - diag, residual)
    marginal, h = strongest(diag, residual)
    perm = np.random.default_rng([SEED, row, source]).permutation(WIDTH)
    shuffled, r = np.linalg.qr(residual @ coact[perm])
    check(abs(np.diag(r)).min() > 1.e-8, 'Random rank')
    all_u = np.stack([coact, marginal, shuffled, old])
    check(np.max(abs(all_u.transpose(0, 2, 1) @ all_u - np.eye(RANK))) < 1.e-9, 'Basis')
    check(abs(residual @ all_u[:3] - all_u[:3]).max() < 1.e-8, 'Residual')
    return all_u, [g, h]


def replication(cov, u):
    off = cov.copy()
    j = np.arange(WIDTH)
    off[:, j, j] = 0.
    scale = np.prod(np.linalg.norm(off, axis=(1, 2)))
    a, b = [u.transpose(0, 1, 3, 2) @ matrix @ u for matrix in off]
    return (a * b).sum((2, 3)) / scale if scale else np.zeros(a.shape[:2])


def row(bank, ids, x, index):
    cov = np.stack([covariance(k, ids) for k in bank])
    chosen = [bases(x[k], cov[k], index, k) for k in range(2)]
    u = np.stack([v[0] for v in chosen])
    gap = np.array([v[1] for v in chosen])
    overlap = ((u[0].transpose(0, 2, 1) @ u[1]) ** 2).sum((1, 2)) / RANK
    return dict(u=u, gap=gap, overlap=overlap, score=replication(cov, u))


def summarize(saved):
    score, overlap = saved['score'], saved['overlap']
    diff = np.concatenate([score[:, :, :1], score[:, :, :1] - score[:, :, 1:]], axis=2)
    n = len(diff)
    rng = np.random.default_rng(SEED + 1)
    weights = rng.multinomial(n, np.full(n, 1. / n), size=2000)
    draws = weights @ diff.reshape(n, -1) / n
    lower = np.quantile(draws, .05, axis=0).reshape(2, -1)
    avg = overlap.mean(0)
    passed = bool(lower.min() > 0. and avg[0] > avg[2])
    return dict(score=score.mean(0).tolist(), overlap=avg.tolist(), lower=lower.tolist(),
                gap=saved['gap'].min((0, 1)).tolist(), passed=passed)


def evaluate(banks, ids, x):
    results = [row(banks, key, x[:, r], r) for r, key in enumerate(ids)]
    saved = {k: np.stack([v[k] for v in results]) for k in results[0]}
    first = row(banks, ids[0], x[:, 0], 0)
    check(all(np.array_equal(first[k], v[0]) for k, v in saved.items()), 'Isolated')
    return summarize(saved), saved
