"""Query-local mass redistribution with a conditional reversal loss."""

import numpy as np
from scipy.special import expit

from l1_encode import check

ARMS = ('bridge', 'neutral', 'random', 'domestic')
FIELDS = ('start', 'end', 'norm', 'motion', 'changed')
SEED = 120301
LIMIT = .25
RIDGE = .01
STEPS = 64


def features(w):
    """Average the polynomial basis across the whole tied interval."""
    check(w.ndim == 2 and (w > 0.).all() and np.isfinite(w).all(), 'Weights')
    w = w.astype(float)
    scale = 2. / w.sum(1, keepdims=True)
    other = w[:, None, :]
    x = (other * (other < w[:, :, None])).sum(2) * scale - 1.
    y = (other * (other <= w[:, :, None])).sum(2) * scale - 1.
    s = x + y
    p = (x * x + x * y + y * y - 1.) / 2.
    r = (5. * s * (x * x + y * y) - 6. * s) / 8.
    f = np.stack([s / 2., p, r], axis=2) / np.sqrt(3.)
    check(np.linalg.norm(f, axis=2).max() <= 1. + 1.e-12, 'Movement bound')
    check(np.max(abs(np.einsum('ij,ijk->ik', w, f) * scale)) < 1.e-12, 'Mass')
    return f


def design(q, d, queries, wins, losses):
    """Pre-round log odds are exactly affine in the three parameters."""
    check(len(queries) % 2 == 0 and (np.diff(q.indptr) == 64).all(), 'Pairs')
    check(np.array_equal(wins, losses.reshape(-1, 2)[:, ::-1].ravel()), 'Not opposite')
    w = q.data.reshape(-1, 64)[queries].astype(float)
    ids = q.indices.reshape(-1, 64)[queries]
    delta = d[wins[:, None], ids].toarray().astype(float) - d[losses[:, None], ids].toarray()
    gain = w * delta
    base = gain.sum(1).reshape(-1, 2).sum(1)
    h = LIMIT * np.einsum('ij,ijk->ik', gain, features(w))
    raw = np.column_stack([base, h.reshape(-1, 2, 3).sum(1)])
    temp = float(np.sqrt(np.mean(base ** 2)))
    check(temp > 0. and np.isfinite(raw).all(), 'Temperature')
    return raw / temp, temp


def train(data, y):
    check(np.isfinite(data).all() and np.isin(y, [0., .5, 1.]).all(), 'Targets')
    a, x = data[:, 0], data[:, 1:]
    check(a.shape == y.shape and x.shape[1] == 3, 'Dimensions')
    lipschitz = RIDGE + np.linalg.norm(x, 2) ** 2 / (4. * len(x))

    def loss(b):
        z = a + x @ b
        return float((np.logaddexp(0., z) - y * z).mean() + RIDGE * (b @ b) / 2.)

    b = np.zeros(3)
    start = loss(b)
    for _ in range(STEPS):
        grad = x.T @ (expit(a + x @ b) - y) / len(y) + RIDGE * b
        b -= grad / lipschitz
        b /= max(1., np.linalg.norm(b))
    check(loss(b) <= start + 1.e-12, 'Descent')
    return b, dict(start=start, end=loss(b), norm=float(np.linalg.norm(b)), beta=b.tolist())


def encode(q, f, b):
    check(np.linalg.norm(b) <= 1. + 1.e-12, 'Radius')
    w = q.data.astype(float).reshape(-1, 64)
    v = w * (1. + LIMIT * (f @ b))
    check(np.allclose(v.sum(1), w.sum(1), rtol=1.e-12, atol=0.), 'Mass drift')
    x = q.copy()
    x.data[:] = v.ravel().astype('e')
    check((x.data > 0.).all() and np.isfinite(x.data).all(), 'Storage')
    return x


def screen(table):
    arms = table['dual']['arms']
    gate = {k: bool(np.all(np.array(arms['bridge']) > np.array(v) + 1.e-12))
            for k, v in arms.items() if k != 'bridge'}
    for task in ('ordinary', 'agree'):
        arms = table[task]['arms']
        gate[task] = all(bool((np.array(arms['bridge'][0]) + 1.e-12 >= arms[k][0]).all())
                         for k in ('live', 'soft', 'lexical'))
    return gate
