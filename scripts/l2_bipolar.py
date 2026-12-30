"""Context partitions on a fixed route. No title lookup at query time."""

import numpy as np
from scipy import sparse
from scipy.special import expit

from l2_metrics import delta


ARMS = ('Student', 'Sham', 'Guide', 'Flip')


def hot(q, d, cap=256):
    df = d.getnnz(axis=0)
    qf = q.getnnz(axis=0)
    ids = np.flatnonzero((df >= 128) & (qf >= 2))
    return ids[np.lexsort((ids, -df[ids].astype(np.int64) * qf[ids]))][:cap]


def axis(x, key):
    y = x.astype(float, copy=True)
    y -= y.mean(0)
    v = np.random.default_rng(23301 + key).normal(size=y.shape[1])
    for _ in range(8):
        v = y.T @ (y @ v)
        length = np.linalg.norm(v)
        if not np.isfinite(length) or length < 1.e-12:
            raise ValueError('Degenerate conditional axis')
        v /= length
    p = x @ v
    cut = np.median(p)
    labels = p >= cut
    if not .25 <= labels.mean() <= .75:
        raise ValueError('Unbalanced partition')
    return v, cut, p.std(), labels


def context(rows, key, idf):
    y = rows.astype(float, copy=True)
    y.data *= idf[y.indices]
    y.data[y.indices == key] = 0.
    y.eliminate_zeros()
    norm = np.sqrt(np.asarray(y.multiply(y).sum(axis=1)).ravel())
    y.data /= np.repeat(np.maximum(norm, 1.e-12), np.diff(y.indptr))
    return y


def hyperplane(x, labels):
    if labels.dtype != bool or not (labels.any() and (~labels).any()):
        raise ValueError('Missing label')
    coef = labels / labels.sum() - (~labels) / (~labels).sum()
    v = np.asarray(x.T @ coef).ravel().astype(np.float32)
    a = x @ v
    mid = .5 * (a[labels].mean() + a[~labels].mean())
    if not np.isfinite(a).all() or a.std() <= 1.e-12:
        raise ValueError('No identifying context')
    return v, mid, a.std()


def fit(keys, d, dense):
    idf = 1. + np.log((d.shape[0] + 1.) / (1. + d.getnnz(axis=0)))
    columns = d.tocsc()
    model = dict(keys=keys, idf=idf)
    cols = ('axis', 'median', 'sd', 'share', 'n', 'Student', 'Student_mid',
            'Student_sd', 'Sham', 'Sham_mid', 'Sham_sd')
    params = []
    for key in keys:
        ids = columns.indices[columns.indptr[key]:columns.indptr[key + 1]]
        v, cut, sd, labels = axis(dense[ids], int(key))
        x = context(d[ids], key, idf)
        sham = np.random.default_rng(23302 + int(key)).permutation(labels)
        params.append((v, cut, sd, labels.mean(), len(ids),
                       *hyperplane(x, labels), *hyperplane(x, sham)))
    model.update({k: np.stack(a) for k, a in zip(cols, zip(*params), strict=True)})
    return model


def route(model, q, d, tq, td, prefix=None):
    """Retain the encounter order of entries for exact score replay."""
    keys = model['keys'][:prefix]
    if len(set(keys)) != len(keys) or d.shape[1] != q.shape[1]:
        raise ValueError('Axis mismatch')
    width = d.shape[1]
    slots = np.full(width, -1, dtype=int)
    slots[keys] = np.arange(len(keys))
    active = np.flatnonzero(slots[q.indices] >= 0)
    qr = np.repeat(np.arange(q.shape[0]), np.diff(q.indptr))
    dr = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    target = d.indices.copy()
    predictions = {arm: np.zeros(q.nnz) for arm in ARMS}
    qp = np.argsort(q.indices, kind='stable')
    dp = np.argsort(d.indices, kind='stable')
    qi = np.r_[0, q.getnnz(axis=0).cumsum()]
    di = np.r_[0, d.getnnz(axis=0).cumsum()]
    for j, key in enumerate(keys):
        loc = dp[di[key]:di[key + 1]]
        sign = td[dr[loc]] @ model['axis'][j] >= model['median'][j]
        target[loc[sign]] = width + j
        at = qp[qi[key]:qi[key + 1]]
        ids = qr[at]
        x = context(q[ids], key, model['idf'])
        for arm in ('Student', 'Sham'):
            p = x @ model[arm][j]
            predictions[arm][at] = np.tanh((p - model[arm + '_mid'][j]) / model[arm + '_sd'][j])
        p = tq[ids] @ model['axis'][j]
        predictions['Guide'][at] = np.tanh((p - model['median'][j]) / model['sd'][j])
    predictions['Flip'] = -predictions['Student']
    docs = sparse.csr_matrix((d.data.copy(), target, d.indptr.copy()),
                             shape=(d.shape[0], width + len(keys)))
    docs.sort_indices()
    if not docs.has_canonical_format or docs.nnz != d.nnz:
        raise ValueError('Child collision')
    undo = np.r_[np.arange(width), keys]
    restored = sparse.csr_matrix((docs.data.copy(), undo[docs.indices], docs.indptr.copy()), shape=d.shape)
    restored.sort_indices()
    if (restored != d).nnz:
        raise ValueError('Parent reconstruction')

    def emit(arm, beta, rounded=True):
        move = beta * predictions[arm]
        data = np.r_[q.data * (1. - move), q.data[active] * (1. + move[active])]
        if rounded:
            data = np.maximum(data.astype(np.float32).astype(np.float16).astype(q.dtype), 2. ** -24)
        if (data <= 0).any() or not np.isfinite(data).all():
            raise ValueError('Lost query support')
        rows = np.r_[qr, qr[active]]
        cols = np.r_[q.indices, width + slots[q.indices[active]]]
        out = sparse.csr_matrix((data, (rows, cols)), shape=(q.shape[0], docs.shape[1]))
        if out.nnz != len(data):
            raise ValueError('Repeated child key')
        return out

    return docs, emit


def calibration(z, change, labels, sizes):
    left, right, weights = [], [], []
    for n, end in zip(sizes, sizes.cumsum(), strict=True):
        y = labels[end - n:end]
        a, b = np.where(y[:, None] > y)
        if not len(a):
            raise ValueError('Empty training comparison')
        left.extend(a + end - n)
        right.extend(b + end - n)
        weights.extend([1. / len(a) / len(sizes)] * len(a))
    base = z[left] - z[right]
    slope = change[left] - change[right]
    coeff = np.asarray(weights)

    def derivative(beta):
        return float(-coeff @ (slope * expit(-base - beta * slope)))

    lo, hi = 0., .5
    if derivative(lo) >= 0.:
        beta = lo
    elif derivative(hi) <= 0.:
        beta = hi
    else:
        for _ in range(48):
            mid = .5 * (lo + hi)
            if derivative(mid) < 0.:
                lo = mid
            else:
                hi = mid
        beta = .5 * (lo + hi)
    return dict(beta=beta, start=derivative(0.), end=derivative(.5), pairs=len(base))


def assess(table, fitted):
    if set(table) != {*ARMS, 'Weight', 'zero', 'WeMM'} or set(table) != set(fitted):
        raise ValueError('Missing endpoint')

    def compare(arm, ref):
        row = {}
        for name, x, y in zip(('known', 'ndcg', 'strict'), table[arm], table[ref], strict=True):
            ok = np.isfinite(x)
            if not np.array_equal(ok, np.isfinite(y)):
                raise ValueError('Mismatched exposure')
            row[name] = delta(x[ok], y[ok])
        return row

    effects = {k: compare('Student', k) for k in table if k != 'Student'}
    guide = compare('Guide', 'Weight')

    def enough(row):
        return row['ndcg']['mean'] >= .001 and row['ndcg']['ci'][0] > 0.

    checks = dict(fit=fitted['Student']['strict'] > fitted['Weight']['strict'],
                  transfer=enough(effects['Weight']),
                  controls=min(effects[k]['ndcg']['mean'] for k in ('Sham', 'Flip', 'zero')) > 0.,
                  retain=min(effects[k][m]['mean'] for k in ('Weight', 'zero')
                             for m in ('known', 'strict')) >= -.002)
    return dict(checks=checks, effects=effects, guide=guide, guide_pass=enough(guide), advance=all(checks.values()))
