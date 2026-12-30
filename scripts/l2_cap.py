"""Static list caps in a nonnegative posting space. Fit statistics only."""

import numpy as np
from scipy import sparse

from l2_metrics import delta, evaluate


def ceiling(df, qf):
    if (df.shape != qf.shape or df.ndim != 1 or np.any(df < 0)
            or np.any(qf < 0) or df.dtype.kind not in 'iu' or qf.dtype.kind not in 'iu'):
        raise ValueError('Invalid frequencies')
    df, qf = df.astype(np.int64), qf.astype(np.int64)
    work = int(qf @ df)
    if work <= 0:
        raise ValueError('No visits')
    lo, hi = 0, int(df.max())

    def visits(limit):
        return int(qf @ np.minimum(df, limit))

    while hi - lo > 1:
        mid = (lo + hi) // 2
        if 2 * visits(mid) <= work:
            lo = mid
        else:
            hi = mid
    if not lo or not 2 * visits(lo) <= work < 2 * visits(hi):
        raise ValueError('Invalid frontier')
    return dict(cap=lo, predicted=visits(lo), next=visits(hi), base=work)


def retain(v, cap):
    if len(v) <= cap:
        return np.ones(len(v), dtype=bool)
    # The largest discarded element also excludes any boundary-spanning tie.
    return v > np.partition(v, -cap - 1)[-cap - 1]


def prune(matrix, cap):
    d = matrix.tocsc(copy=True)
    if (cap < 1 or d.nnz == 0 or not d.has_canonical_format or not (d.data > 0).all()
            or not np.isfinite(d.data).all() or not np.issubdtype(d.dtype, np.floating)):
        raise ValueError('Invalid unpruned representation')
    origin = d.data.astype(np.float64)
    keep = np.ones(d.nnz, dtype=bool)
    bias = np.zeros(d.shape[1])
    error, reduction = 0., 0.
    for j in np.flatnonzero(np.diff(d.indptr) > cap):
        a, b = d.indptr[j:j + 2]
        v = origin[a:b]
        mask = retain(v, cap)
        keep[a:b] = mask
        tail = v[~mask]
        n = d.shape[0] - mask.sum()
        bias[j] = tail.sum() / n
        error += tail @ tail
        reduction += n * bias[j] ** 2
    d.data[~keep] = 0.
    d.eliminate_zeros()
    original = d.data.astype(np.float64)
    centered = original - np.repeat(bias, np.diff(d.indptr))
    hard = d.astype(np.float32)
    soft = d.astype(np.float32)
    hard.data = original.astype(np.float16).astype(np.float32)
    soft.data = centered.astype(np.float16).astype(np.float32)
    if any(not (m.data > 0).all() or not np.isfinite(m.data).all() for m in (hard, soft)):
        raise ValueError('FP16 support drift')
    h_error = error + np.square(hard.data - original).sum()
    b_error = error - reduction + np.square(soft.data - centered).sum()
    info = dict(columns=int((bias > 0).sum()), retained=int(d.nnz),
                empty=int((d.getnnz(axis=1) == 0).sum()),
                hard_sse=float(h_error), implicit_sse=float(b_error))
    return hard.tocsr(), soft.tocsr(), bias, info


def perturbation(values, y, sizes):
    out, ranks, strict = {}, {}, {}
    for key, v in values.items():
        ranks[key], strict[key] = evaluate(v, y, sizes).T
        err = v - values['base']
        variance = [np.var(err[end - n:end]) for end, n in zip(sizes.cumsum(), sizes)]
        out[key] = dict(ndcg=float(ranks[key].mean()), accuracy=float(np.nanmean(strict[key])),
                        centered_rms=float(np.sqrt(np.mean(variance))))
    valid = np.isfinite(strict['base'])
    for name, anchor in [('H', 'base'), ('B', 'base'), ('B', 'H')]:
        out[name + '-' + anchor] = dict(
            ndcg=delta(ranks[name], ranks[anchor]),
            accuracy=delta(strict[name][valid], strict[anchor][valid]))
    return out
