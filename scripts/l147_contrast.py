"""Attenuate a shared vector without adding postings or knowing products."""

import numpy as np
from scipy import sparse

from l1_encode import check


def choose(q, edges, fold):
    norm = np.sqrt(np.asarray(q.multiply(q).sum(1)).ravel())
    z = sparse.diags(1. / norm) @ q
    sim = (z @ z.T).toarray()
    real = np.zeros_like(sim, bool)
    i, j = edges.T
    real[i, j] = real[j, i] = True
    check((fold[i] == fold[j]).all() and (i != j).all(), 'Bad peers')
    other = fold[:, None] != fold
    allowed = ~np.eye(len(fold), dtype=bool)

    def pick(mask):
        check(mask.any(1).all(), 'Missing peer')
        return np.where(mask, sim, -np.inf).argmax(1)

    return dict(learned=pick(real), nearest=pick(allowed),
                exclude=pick(allowed & ~real), outside=pick(other))


def quantize(q):
    q = q.tocsr(copy=True)
    q.data = q.data.astype('e').astype(float)
    check(np.isfinite(q.data).all() and (q.data > 0.).all(), 'FP16 drift')
    return q


def edits(q, peer):
    x = q[peer]
    common = q.minimum(x).tocsr()
    common.eliminate_zeros()
    edited = q - .75 * common
    check(edited.nnz == q.nnz, 'Support drift')
    size = np.asarray(q.sum(1)).ravel()
    kept = np.asarray(edited.sum(1)).ravel()
    factor = np.divide(kept, size, out=np.ones_like(kept), where=size > 0.)
    return dict(learned=edited, opposite=q + .75 * common, mass=sparse.diags(factor) @ q,
                support=q - .75 * q.multiply(x.sign()), signed=q - .5 * x)
