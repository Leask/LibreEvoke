"""Exact within-text joins from original postings to replayed peak inputs."""

import numpy as np

from l1_encode import check


def transfer(old, new, peaks, hidden):
    check(old.shape == new.shape and len(peaks) == new.nnz, 'Inventory')
    check(old.has_canonical_format and new.has_canonical_format, 'Order')
    check(new.nnz > 0 and peaks.min() >= 0 and peaks.max() < len(hidden), 'Peak range')

    def keys(matrix):
        r = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
        return r * matrix.shape[1] + matrix.indices

    a, b = keys(old), keys(new)
    at = np.searchsorted(b, a).clip(max=len(b) - 1)
    ok = a == b[at]
    ids, inverse = np.unique(peaks[at[ok]], return_inverse=True)
    owner = np.full(len(ids), -1, dtype=np.int32)
    row = a[ok] // old.shape[1]
    owner[inverse] = row
    check(np.array_equal(owner[inverse], row), 'Crossed token')
    lookup = np.full(old.nnz, -1, dtype=np.int32)
    lookup[ok] = inverse
    return lookup, owner, hidden[ids]


def validate(matrix, index, owner, hidden):
    check(len(index) == matrix.nnz and len(owner) == len(hidden), 'Alignment')
    check(index.min() >= -1 and index.max() < len(hidden), 'Out of bounds')
    row = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    ok = index >= 0
    check(np.array_equal(owner[index[ok]], row[ok]), 'Wrong owner')
    check(np.unique(index[ok]).size == len(hidden), 'Unused token')
    for i in range(0, len(hidden), 8192):
        x = hidden[i:i + 8192]
        check(np.isfinite(x).all() and np.any(x != 0., axis=1).all(), 'Invalid state')
    m = matrix.data.astype(float)
    return dict(items=matrix.shape[0], tokens=len(hidden), postings=len(index),
                missing=int((~ok).sum()), support=float(ok.mean()),
                mass=float(m[ok].sum() / m.sum()))
