"""Decompose score perturbations without relying on grades."""

import numpy as np
from scipy import sparse


def parts(q, residual, sizes):
    """Per-query variances of actual error and sum of individual variances."""
    if (len(sizes) != q.shape[0] or sizes.sum() != residual.shape[0] or (sizes <= 0).any()
            or q.shape[1] != residual.shape[1] or not np.isfinite(q.data).all()
            or not np.isfinite(residual.data).all()):
        raise ValueError('Invalid inputs')
    v = q.astype(float)
    e = residual.astype(float)
    ids = np.repeat(np.arange(len(sizes)), sizes)
    group = sparse.csr_matrix((1. / sizes[ids], (ids, np.arange(len(ids)))),
                              shape=(len(sizes), len(ids)))
    hit = v[ids].multiply(e)
    local = np.asarray(hit.sum(axis=1)).ravel()
    total = group @ (local ** 2) - (group @ local) ** 2
    avg = group @ hit
    second = group @ np.asarray(hit.power(2).sum(axis=1)).ravel()
    diag = second - np.asarray(avg.power(2).sum(axis=1)).ravel()
    var = np.asarray(e.power(2).mean(axis=0)).ravel() - np.asarray(e.mean(axis=0)).ravel() ** 2
    all_diag = v.power(2) @ var
    all_total = np.empty_like(all_diag)
    right = e.tocsc().T
    for i in range(0, len(sizes), 16):
        all_total[i:i + 16] = np.var((v[i:i + 16] @ right).toarray(), axis=1)
    return dict(pool=all_total, pool_diag=all_diag, slate=total, slate_diag=diag)
