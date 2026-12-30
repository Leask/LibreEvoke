"""Fit a document-only nuisance correction without a serving-time peer."""

import numpy as np

from l1_encode import check

LIMIT = .10
REG = .1


def shape(d):
    """Seven statistics of the existing D384 code, without lexical inputs."""
    ptr = d.indptr
    n = np.diff(ptr)
    check((n > 0).all() and (d.data > 0.).all(), 'Empty code')
    values = d.data.astype(float)
    total = np.add.reduceat(values, ptr[:-1])
    norm = np.sqrt(np.add.reduceat(values ** 2, ptr[:-1]))
    peak = np.maximum.reduceat(values, ptr[:-1])
    entropy = np.log(total) - np.add.reduceat(values * np.log(values), ptr[:-1]) / total
    top = np.array([np.partition(values[a:b], -8)[-8:].sum() for a, b in zip(ptr, ptr[1:])])
    return np.column_stack([np.log(n), np.log(total), np.log(norm), np.log(peak),
                            entropy, peak / total, top / total])


def components(margins):
    return margins.mean(1), (margins[:, 0] - margins[:, 1]) * .5


def balance(groups):
    _, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / (n[ix] * len(n))


def train(stats, products, margins, average, groups, train_rows, held_docs, seed):
    a, b = products[train_rows].T
    train_docs = np.unique(np.r_[a, b])
    check(not np.intersect1d(train_docs, held_docs).size, 'Seen document')
    mean = stats[train_docs].mean(0)
    scale = np.maximum(stats[train_docs].std(0), 1.e-7)
    z = (stats - mean) / scale
    x = z[a] - z[b]
    _, bias = components(margins[train_rows])
    y = np.clip(-bias / np.maximum(.01, average[train_rows]), -.5, .5)
    weight = balance(groups[train_rows])
    gram = x.T @ (weight[:, None] * x) + REG * np.eye(x.shape[1])
    rng = np.random.default_rng(seed)
    params = dict(mean=mean.tolist(), scale=scale.tolist())
    result = {}

    def predict(key, target):
        beta = np.linalg.solve(gram, x.T @ (weight * target))
        params[key] = beta.tolist()
        return z[held_docs] @ beta

    result['learned'] = predict('learned', y)
    result['random'] = predict('random', y * rng.choice([-1., 1.], len(y)))
    for j, name in enumerate(['l1', 'l2'], 1):
        result[name] = np.exp(mean[j] - stats[held_docs, j]) - 1.
    result = {k: np.clip(v, -LIMIT, LIMIT) for k, v in result.items()}
    result['shuffle'] = rng.permutation(result['learned'])
    result['scalar'] = np.full(len(held_docs), result['learned'].mean())
    return result, params


def quantize(d, adjustment):
    check(np.max(np.abs(adjustment)) <= LIMIT, 'Scale outside cap')
    x = d.copy()
    x.data = (x.data * np.repeat(1. + adjustment, np.diff(x.indptr))).astype('e').astype('f')
    check((x.data > 0.).all() and np.isfinite(x.data).all(), 'Code support changed')
    return x


def calibrate(sem, lex, group, select):
    weights = balance(group[select])
    candidates = (1., .5, 2., 0., 4.)
    return max(candidates, key=lambda k: float(weights @ (sem[select] + k * lex[select] > 0.).all(1)))
