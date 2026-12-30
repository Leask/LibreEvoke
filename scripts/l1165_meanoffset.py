"""Attribute the radial score intervention to reference and residual."""

import numpy as np

from l1_encode import check

ARMS = ('live', 'continuous', 'radial', 'common', 'rest', 'balanced', 'other')
SPLITS = dict(common='rest', balanced='other')
METRICS = dict(W=('dual', 0), P=('dual', 1), ordinary=('ordinary', 0), agree=('agree', 0))


def fp16(x):
    check(np.isfinite(x.data).all() and np.array_equal(x.data, x.data.astype('e')), 'Input storage')


def mass(ids, links):
    rows = np.unique(ids)
    unique, groups, counts = np.unique(links[rows], return_counts=True, return_inverse=True)
    weights = np.zeros((len(links), 2))
    weights[rows, 0] = 1. / len(rows)
    weights[rows, 1] = 1. / (len(unique) * counts[groups])
    check(np.allclose(weights.sum(0), 1.), 'Reference mass')
    return weights


def expected(q, doc, weights, sample):
    x = q.astype(float)
    y = doc.astype(float)
    means = x.T @ weights
    shift = y @ means
    explicit = (x @ y[sample].T).toarray().T @ weights
    check(np.allclose(shift[sample], explicit, atol=1.e-12, rtol=1.e-12), 'Background')
    return shift


def decompose(table):
    result = {}
    for metric, (task, index) in METRICS.items():
        def get(name):
            return np.asarray(table[task]['arms'][name][index], dtype=float)

        change = get('radial') - get('live')
        rounding = get('radial') - get('continuous')
        parts = dict(change=change.tolist(), rounding=rounding.tolist())
        for a, b in SPLITS.items():
            shared = (get(a) - get('live') + get('radial') - get(b)) / 2.
            parts[a] = shared.tolist()
            parts[b] = (change - shared).tolist()
        result[metric] = parts
    return result


def screen(parts):
    def votes(field, threshold):
        for task, direction in [('W', -1), ('P', -1), ('ordinary', 1)]:
            v = parts[task]
            if direction * v['change'][0] <= 0.:
                return False
            if field == 'rounding':
                if abs(v[field][0]) >= threshold * abs(v['change'][0]):
                    return False
            elif direction * v[field][0] <= threshold * abs(v['change'][0]):
                return False
        return True

    return dict(rounding_small=votes('rounding', .1), shared=all(votes(k, .5) for k in SPLITS),
                residual=all(votes(k, .5) for k in SPLITS.values()))
