"""Fixed-slot extraction and four-cell verification for TRAIN inputs."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l11_metrics import cut
from l13_data import GAINS

WIDTH = 32768
SIZE = 256
CHUNK = 32


def direction(cases, grades):
    result = []
    for a, b, x, y in cases:
        left = GAINS[grades[a, x]] - GAINS[grades[a, y]]
        right = GAINS[grades[b, x]] - GAINS[grades[b, y]]
        check(left * right < 0., 'Not a reversal')
        result.append(1 if left > 0 else -1)
    return np.array(result, dtype=np.int32)


def unpack(ids, w):
    use = ids >= 0
    check(np.all(w[~use] == 0.) and (w[use] > 0.).all() and np.isfinite(w).all(), 'Values')
    check(np.array_equal(w, w.astype('e')), 'Storage')
    check((ids[use] < WIDTH).all() and ((ids == -1) | use).all(), 'Vocabulary')
    row, _ = np.where(use)
    x = sparse.csr_matrix((w[use].astype(float), (row, ids[use])), shape=(len(ids), WIDTH))
    check(x.nnz == len(row), 'Duplicate posting')
    return x


def slots(x, limit):
    x = cut(x, limit)
    check(x.shape[1] == WIDTH and np.diff(x.indptr).min() > 0, 'Empty row')
    ids = np.full((x.shape[0], limit), -1, dtype=np.int32)
    w = np.zeros_like(ids, dtype='f')
    for i, (a, b) in enumerate(zip(x.indptr[:-1], x.indptr[1:], strict=True)):
        ids[i, :b - a] = x.indices[a:b]
        w[i, :b - a] = x.data[a:b].astype('e')
    unpack(ids, w)
    return ids, w


def inspect(data):
    qi, qw, di, dw, y = (data[k] for k in ('qi', 'qw', 'di', 'dw', 'orientation'))
    n = len(y)
    check(qi.shape == (2 * n, 64) and di.shape == (2 * n, 384), 'Widths')
    check((qi >= 0).all() and (np.abs(y) == 1).all(), 'Invalid rows')
    q, d = unpack(qi, qw), unpack(di, dw)
    check(np.diff(d.indptr).min() > 0, 'Empty documents')
    ix = np.arange(2 * n)
    scores = []
    for other in (ix, ix ^ 1):
        dot = np.asarray(q.multiply(d[other]).sum(axis=1)).ravel()
        seen = d[other[:, None], qi].toarray()
        check(np.array_equal(dot, (qw * seen).sum(1)), 'Score drift')
        scores.append(dot)
    diff = (scores[0] - scores[1]).reshape(n, 2) * y[:, None]
    c = np.sign(diff.sum(1))
    eq = [np.diff((mat[::2] - mat[1::2]).indptr) == 0 for mat in (q, d)]
    usable = int(((c != 0) & ~eq[0] & ~eq[1]).sum())
    return dict(n=n, usable=usable, qsame=int(eq[0].sum()), dsame=int(eq[1].sum()),
                positive=int((c > 0).sum()), negative=int((c < 0).sum()),
                wins=int((diff > 0).all(1).sum()), lost=int((diff < 0).all(1).sum()),
                visits=int(np.bincount(d.indices, minlength=WIDTH)[qi].sum()),
                slots=int(d.nnz), passed=10 * usable >= 9 * n)
