"""Cross-link comparison of antisymmetric query and product directions."""

import numpy as np
from scipy.sparse import csr_matrix

from l1_encode import check

SEED = 116201
DRAWS = 511
ARMS = ('contrast', 'wedge')
FIELDS = ('alignment', 'null95', 'minimum', 'without_largest')


def unit(x):
    x = x.astype(np.float64).tocsr()
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    scale = np.divide(1., norms, out=np.zeros_like(norms), where=norms > 1.e-12)
    return x.multiply(scale[:, None]).tocsr()


def rectangles(keys, rows, links, docs):
    qa, qb, qc, qd = keys[rows, 0].T
    da, db, dc, dd = keys[rows, 1].T
    ok = (qa == qb) & (qc == qd) & (qa != qc) & (da == dd) & (db == dc) & (da != db)
    check(ok.all() and np.all(links[qa] == links[qc]), 'Rectangle')
    query = np.sort(np.column_stack([qa, qc]), axis=1)
    oriented = np.column_stack([np.where(qa < qc, da, db), np.where(qa < qc, db, da)])
    raw = np.column_stack([query, oriented])
    raw = np.unique(raw, axis=0)
    check(len(np.unique(np.c_[raw[:, :2], np.sort(raw[:, 2:], axis=1)], axis=0)) == len(raw),
          'Conflicting orientation')
    pairs, index, count = np.unique(raw[:, :2], axis=0, return_counts=True, return_inverse=True)
    index = index.ravel()
    pool = csr_matrix((1. / count[index], (index, np.arange(len(raw)))), shape=(len(pairs), len(raw)))
    ids, doc = np.unique(raw[:, 2:].ravel(), return_inverse=True)
    x = unit(docs[ids])
    delta = unit(x[doc[::2]] - x[doc[1::2]])
    return pairs, links[pairs[:, 0]], (pool @ delta).tocsr(), len(raw)


def kernels(q, pairs, groups):
    ids, inv = np.unique(pairs.ravel(), return_inverse=True)
    x = unit(q[ids])
    a, b = inv.reshape(-1, 2).T
    sim = (x @ x.T).toarray()
    ac = sim[np.ix_(a, a)]
    bd = sim[np.ix_(b, b)]
    ad = sim[np.ix_(a, b)]
    raw = dict(contrast=ac + bd - ad - ad.T, wedge=ac * bd - ad * ad.T)
    same = groups[:, None] == groups
    for k in raw.values():
        norm = np.sqrt(np.maximum(0., k.diagonal().copy()))
        s = np.divide(1., norm, out=np.zeros_like(norm), where=norm > 1.e-7)
        k *= s[:, None]
        k *= s[None, :]
        k[same] = 0.
        check(np.isfinite(k).all() and np.abs(k).max() <= 1.000001, 'Gram')
    return raw


def average(groups):
    ids, inv, count = np.unique(groups, return_inverse=True, return_counts=True)
    return csr_matrix((1. / count[inv], (inv, np.arange(len(groups)))), shape=(len(ids), len(groups))), count


def compress(pool, x):
    z = pool @ (pool @ x).T
    np.fill_diagonal(z, 0.)
    check(np.allclose(z, z.T), 'Asymmetric')
    return z


def statistic(cross, first, second, signs):
    def masses(mat):
        return np.r_[mat.sum(), mat.sum() - mat.sum(1) - mat.sum(0)]

    den = np.sqrt(masses(first) * masses(second))
    check((den > 0.).all(), 'Insufficient links')
    return masses(cross) / den, np.sum((signs @ cross) * signs, axis=1) / den[0]


def analyze(raw, delta, groups, seed):
    pool, count = average(groups)
    signs = np.random.default_rng(seed).choice([-1., 1.], size=(DRAWS, len(count)))
    # Bound sparse-to-dense scratch for popular product atoms.
    c = np.empty((len(groups), len(groups)))
    for i in range(0, len(groups), 128):
        c[i:i + 128] = (delta[i:i + 128] @ delta.T).toarray()
    second = compress(pool, c * c)
    obs, null, saved = {}, {}, dict(count=count, second=second, signs=signs)
    for name, k in raw.items():
        first = compress(pool, k * k)
        cross = compress(pool, k * c)
        saved[name + '_first'] = first
        saved[name + '_cross'] = cross
        obs[name], null[name] = statistic(cross, first, second, signs)
    for data in (obs, null):
        data['extra'] = data['wedge'] - data['contrast']
    results = {}
    for name, v in obs.items():
        limit = np.quantile(null[name], .95)
        worst = v[1:].min()
        largest = v[1 + np.argmax(count)]
        results[name] = dict(alignment=float(v[0]), null95=float(limit), minimum=float(worst),
                             without_largest=float(largest), passed=bool(v[0] > max(limit, 0.) and worst > 0.))
    return results, saved
