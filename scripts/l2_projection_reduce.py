"""L2.79: costed elimination in standardized document coordinates."""

import hashlib

import numpy as np

from l1_encode import check


def statistics(doc, limit=1024):
    """Corpus-only, implicit zeros included. Return bounded, serving-size tables."""
    check(doc.format == 'csc' and doc.has_canonical_format, 'Columns')
    n, v = doc.shape
    check(0 < limit <= v and n > 1, 'Dimensions')
    ids = np.argsort(-np.diff(doc.indptr), kind='stable')[:limit]
    slot = np.full(v, -1, 'i4')
    slot[ids] = np.arange(limit)
    hot = doc[:, ids].astype(float)
    avg = hot.sum(axis=0).A1 / n
    # Bounded dense blocks use one BLAS thread. No query statistics.
    gram = np.zeros((limit, limit))
    rows = hot.tocsr()
    for start in range(0, n, 4096):
        block = rows[start:start + 4096].toarray()
        gram += block.T @ block
    cov = gram / n - np.outer(avg, avg)
    check(np.isfinite(cov).all() and np.min(np.diag(cov)) > 0., 'Degenerate dimensions')
    scale = np.sqrt(np.diag(cov))
    corr = cov / np.outer(scale, scale)
    return slot, scale.astype('f4'), corr.astype('f4')


def optimal(z, h, keep):
    # The right-hand side includes the fixed, eliminated coordinates.
    principal = h[np.ix_(keep, keep)]
    return np.linalg.solve(principal, (h @ z)[keep]) if keep.any() else z[:0]


def adjust(z, keep, values):
    """Back off along a single ray, preserving identical strictly positive support."""
    old = z[keep]
    diff = values - old
    drop = diff < 0.
    t = min(1., float(np.min(-.9 * old[drop] / diff[drop]))) if drop.any() else 1.
    out = np.zeros_like(z)
    out[keep] = old + t * diff
    check((out[keep] > 0.).all() and np.isfinite(out).all(), 'Correction')
    return out, t


def eliminate(z, h, cost, need):
    """Return a support and unconstrained surviving optimum, in input order."""
    check(z.dtype == np.float64 and np.all(z > 0.) and np.all(cost > 0), 'Weights')
    active = np.arange(len(z))
    u = z.copy()
    p = np.linalg.inv(h)
    while len(active) and need > 0:
        diag = np.diag(p)
        check(np.all(diag > 0.), 'Curvature')
        k = int(np.argmin((u ** 2 / diag) / np.minimum(cost[active], need)))
        need -= int(cost[active[k]])
        tail = np.arange(len(u)) != k
        col = p[tail, k]
        u = u[tail] - u[k] * col / diag[k]
        p = p[np.ix_(tail, tail)] - np.outer(col, col) / diag[k]
        active = active[tail]
    keep = np.zeros(len(z), bool)
    keep[active] = True
    return keep, u


def choose(z, corr, df, need):
    h = np.asarray(corr, dtype=float) + .01 * np.eye(len(z))
    joint, weights = eliminate(z, h, df, need)
    np.testing.assert_allclose(weights, optimal(z, h, joint), atol=1.e-11, rtol=1.e-9)
    diag, _ = eliminate(z, np.eye(len(z)), df, need)
    repair, tj = adjust(z, joint, weights)
    refit, td = adjust(z, diag, optimal(z, h, diag))
    return dict(Joint=repair, Mask=z * joint, Diag=z * diag, Refit=refit), (tj, td)


def fingerprint(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def transform(q, df, stats, work):
    """Reweight queries using only the frozen lookup table and DF vector."""
    slot, scale, corr = stats
    arms = {k: q.copy() for k in ('Joint', 'Mask', 'Diag', 'Refit')}
    clip = []
    for i, visits in enumerate(work):
        a, b = q.indptr[i:i + 2]
        keys = q.indices[a:b]
        sem = np.flatnonzero(keys < len(slot))
        at = sem[slot[keys[sem]] >= 0]
        if not len(at):
            clip.append((1., 1.))
            continue
        ids = keys[at]
        rows = slot[ids]
        z = q.data[a + at] * scale[rows].astype(float)
        outputs, t = choose(z, corr[np.ix_(rows, rows)], df[ids], (int(visits) + 9) // 10)
        clip.append(t)
        for name, values in outputs.items():
            if name in ('Mask', 'Diag'):
                arms[name].data[a + at[values == 0.]] = 0.
            else:
                arms[name].data[a + at] = values / scale[rows]
    for x in arms.values():
        x.eliminate_zeros()
    for a, b in [('Joint', 'Mask'), ('Diag', 'Refit')]:
        np.testing.assert_array_equal(arms[a].indices, arms[b].indices)
        np.testing.assert_array_equal(arms[a].indptr, arms[b].indptr)
    return arms, np.asarray(clip)
