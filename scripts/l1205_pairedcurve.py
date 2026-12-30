"""Bilateral smooth loss for a fixed query mass basis."""

import numpy as np
from scipy.special import logsumexp

from l1_encode import check
from l1198_replayfit import cross, margins, metric
from l1203_masscurve import LIMIT, RIDGE, STEPS, features, screen

ARMS = ('joint', 'neutral', 'random', 'domestic')
FIELDS = ('start', 'end', 'norm', 'motion', 'error')


def design(q, d, queries, wins, temp, prior):
    w = q.data.reshape(-1, 64)[queries].astype(float)
    ids = q.indices.reshape(-1, 64)[queries]
    losses = wins.reshape(-1, 2)[:, ::-1].ravel()
    delta = d[wins[:, None], ids].toarray().astype(float) - d[losses[:, None], ids].toarray()
    gain = w * delta
    h = LIMIT * np.einsum('ij,ijk->ik', gain, features(w))
    data = np.column_stack([gain.sum(1), h]).reshape(-1, 2, 4) / temp
    check(np.allclose(data.sum(1), prior, rtol=1.e-12, atol=1.e-12), 'Design drift')
    return data


def objective(data, y, b):
    x = data[:, :, 1:]
    m = data[:, :, 0] + x @ b
    loss, grad = 0., np.zeros(3)
    for weight, sign in ((y, -1.), (1. - y, 1.)):
        logits = sign * m
        denom = logsumexp(np.column_stack([np.zeros(len(m)), logits]), axis=1)
        prob = np.exp(logits - denom[:, None])
        loss += (weight * denom).mean()
        grad += sign * np.einsum('i,ij,ijk->k', weight, prob, x) / len(m)
    return float(loss + .5 * RIDGE * (b @ b)), grad + RIDGE * b


def train(data, y):
    check(np.isfinite(data).all() and np.isin(y, [0., .5, 1.]).all(), 'Targets')
    check(data.shape == (len(y), 2, 4) and y.ndim == 1, 'Input')
    # The categorical covariance has spectral norm at most 1/2.
    x = data[:, :, 1:].reshape(-1, 3)
    lipschitz = RIDGE + np.linalg.norm(x, 2) ** 2 / (2. * len(y))
    b = np.zeros(3)
    start, first = objective(data, y, b)
    for _ in range(STEPS):
        b -= objective(data, y, b)[1] / lipschitz
        b /= max(1., np.linalg.norm(b))
    end = objective(data, y, b)[0]
    check(end <= start + 1.e-12, 'Descent')
    return b, dict(start=start, end=end, norm=float(np.linalg.norm(b)),
                   beta=b.tolist(), gradient=first.tolist())


def judge(table, name, references):
    # Reuse the earlier gate without comparing to the other budget view.
    tasks = {}
    for k, t in table.items():
        arms = {j: t['arms'][j] for j in references}
        arms['conditional'] = arms.pop('bridge')
        arms['bridge'] = t['arms'][name]
        tasks[k] = dict(arms=arms)
    return screen(tasks)


def explain(rows, old, new):
    a, b = margins(old, rows), margins(new, rows)
    initial, actual = metric(a), metric(b)
    check(np.array_equal(cross(a, a), initial) and np.array_equal(cross(b, b), actual), 'Signs')
    return {k: (v - initial).sum(0).astype(int).tolist()
            for k, v in dict(observed=actual, contrast=cross(b, a), imbalance=cross(a, b)).items()}
