"""L2.4a: off-list competition without inferred relevance labels."""

import numpy as np


def pick(values, a, b, rng):
    """Three interleaved queues; return four columns per source."""
    if (values.ndim != 2 or values.shape[0] != 3 or not np.isfinite(values).all()
            or not 0 <= a < b <= values.shape[1] or values.shape[1] - (b - a) < 16):
        raise ValueError('Invalid candidate space')
    valid = np.ones(values.shape[1], dtype=bool)
    valid[a:b] = False
    order = np.argsort(-values, kind='stable', axis=1)
    ids = np.empty((4, 4), dtype=np.int64)
    ties = np.zeros(3, dtype=np.int64)
    zeros = np.zeros(3, dtype=np.int64)
    for slot in range(4):
        for source, queue in enumerate(order):
            row = next(i for i in queue if valid[i])
            ids[source, slot] = row
            s = values[source]
            ties[source] += np.count_nonzero(valid & (s == s[row])) > 1
            zeros[source] += s[row] == 0.
            valid[row] = False
    ids[3] = rng.choice(np.flatnonzero(valid), size=4, replace=False)
    return ids.ravel(), ties, zeros


def validate(ids, rows, count):
    if ids.shape != (len(rows), 16) or ids.dtype.kind not in 'iu':
        raise ValueError('Incorrect bank shape')
    if ids.min() < 0 or ids.max() >= count:
        raise ValueError('Outside FIT')
    for group, (_, a, b) in zip(ids, rows, strict=True):
        if len(set(group.tolist())) != 16 or ((group >= a) & (group < b)).any():
            raise ValueError('Duplicate or in-list competitor')


def centered(x):
    return x - x.mean(axis=-1, keepdims=True)


def shuffle_indices(count):
    rng = np.random.default_rng(24002)
    return np.asarray([np.concatenate([rng.permutation(4) + i for i in range(0, 16, 4)])
                       for _ in range(count)])


def residuals(target, initial, permutations):
    if (target.ndim != 2 or target.shape[1] != 16 or target.shape != initial.shape
            or permutations.shape != target.shape or not np.isfinite([target, initial]).all()
            or permutations.dtype.kind not in 'iu'
            or not (np.sort(permutations.reshape(-1, 4), axis=1).reshape(-1, 16) == np.arange(16)).all()):
        raise ValueError('Invalid targets or shuffles')
    delta = centered(target.astype(float) - initial.astype(float))
    perm = np.take_along_axis(delta, permutations, axis=1)
    n2 = np.sum(delta ** 2)
    if not n2 > 0.:
        raise ValueError('No residual')
    rms = np.sqrt(np.mean(delta ** 2, axis=1))
    report = dict(support=int((rms > 1.e-4).sum()), rms=float(np.sqrt(n2 / delta.size)),
                  changed=int((np.abs(delta - perm).max(axis=1) > 1.e-8).sum()),
                  cosine=float(np.sum(delta * perm) / n2))
    return delta, perm, report
