"""L2.49: one corpus-only majorized update on retained document postings."""

import numpy as np

from l1_encode import check
from l11_metrics import cut


def probes(doc, width=64):
    x = cut(doc.astype(float), width)
    total = x.sum(1).A1
    x.data /= np.repeat(np.where(total > 0., total, 1.), np.diff(x.indptr))
    return x


def moments(x, head, tail, block=384):
    """Stream rows of X.T @ X. Padding is one extra all-zero column."""
    check(block > 0 and head.shape == tail.shape and x.shape[1] == head.shape[1], 'Shapes')
    b = np.zeros(head.nnz)
    r = np.zeros_like(b)
    # Each offset is a position in the original CSR values array.
    pos = head.copy().astype(float)
    pos.data = np.arange(head.nnz, dtype=float)
    pos = pos.tocsc()
    xt = x.T.tocsr()
    cols = head.shape[1]
    gram = np.zeros((min(block, cols), cols + 1))
    for lo in range(0, cols, block):
        hi = min(lo + block, cols)
        valid = slice(pos.indptr[lo], pos.indptr[hi])
        offsets = pos.data[valid].astype(np.int64)
        if not len(offsets):
            continue
        gram.fill(0.)
        part = (xt[lo:hi] @ x).tocoo()
        gram[part.row, part.col] = part.data
        rows = pos.indices[valid]
        keys = head.indices[offsets] - lo
        for start in range(0, len(rows), 4096):
            sl = slice(start, start + 4096)
            row, key = rows[sl], keys[sl, None]
            # Gather in bounded batches even if a key is present in every row.
            kept = take(head, row)
            gone, weights = take(tail, row, True)
            b[offsets[sl]] = gram[key, kept].sum(1)
            r[offsets[sl]] = (gram[key, gone] * weights).sum(1)
    return b, r


def take(x, rows, values=False):
    start = x.indptr[rows]
    counts = x.indptr[rows + 1] - start
    col = np.arange(counts.max(initial=0))
    active = col < counts[:, None]
    index = np.where(active, start[:, None] + col, 0)
    keys = np.where(active, x.indices[index], x.shape[1])
    if values:
        return keys, np.where(active, x.data[index], 0.)
    return keys


def plus(head, change):
    out = head.copy()
    out.data = (head.data + change).astype(np.float16).astype(float)
    check(np.isfinite(out.data).all() and (out.data >= head.data).all(), 'Rounded update')
    return out


def project(doc, x, cap=96, block=384, seed=24901):
    check(doc.shape[0] > 0 and cap > 0 and doc.has_canonical_format, 'Invalid rows')
    check((doc.data > 0.).all() and np.isfinite(doc.data).all(), 'Invalid document impact')
    check(np.array_equal(doc.data.astype(np.float16).astype(float), doc.data), 'FP16 origin')
    check(np.isfinite(x.data).all() and (x.data >= 0.).all(), 'Invalid proxy')
    doc = doc.tocsr().astype(float)
    head = cut(doc, cap)
    tail = (doc - head).tocsr()
    tail.eliminate_zeros()
    check(head.nnz + tail.nnz == doc.nnz and (tail.data > 0.).all(), 'Partition')
    b, r = moments(x, head, tail, block)
    check(np.all((b > 0.) | (r == 0.)), 'Unidentified update')
    inc = np.divide(r, b, where=b > 0., out=np.zeros_like(r))
    added = plus(head, inc)
    rng = np.random.default_rng(seed)
    shuffled = inc.copy()
    for lo, hi in zip(head.indptr[:-1], head.indptr[1:], strict=True):
        rng.shuffle(shuffled[lo:hi])
    sham = plus(head, shuffled)
    u = added.data - head.data
    bound = b * u ** 2 - 2. * r * u
    check(np.all(bound <= 1.e-12), 'Rounded upper bound')
    bounds = np.diff(np.r_[0., np.cumsum(bound)][head.indptr])
    mass = np.abs((added - sham).sum(1).A1)
    audit = dict(imputed=int((u > 0.).sum()), missing=int((b == 0.).sum()),
                 upper_bound=float(bound.sum()), max_mass_difference=float(mass.max()),
                 mean_mass_difference=float(mass.mean()))
    return dict(Cut=head, Add=added, Shuffle=sham), bounds, audit


def prefix(doc, x, arms, bounds, n):
    a, b = arms['Cut'], arms['Add']
    before, after = 0., 0.
    for i in range(0, n, 16):
        rows = slice(i, min(i + 16, n))
        diffs = []
        for d in (a, b):
            loss = (doc[rows] - d[rows]) @ x.T
            diffs.append(loss.multiply(loss).sum(1).A1)
        check(np.all(diffs[1] - diffs[0] <= bounds[rows] + 1.e-9), 'Proxy error')
        before += float(diffs[0].sum())
        after += float(diffs[1].sum())
    return dict(n=n, cut=before, add=after)
