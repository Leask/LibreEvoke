"""Exact unskipped posting counts for aligned support changes, not latency."""

import numpy as np

from l3_supply import require


def support(x):
    """Reject duplicates and stored zeros rather than counting fake work."""
    require(x.format == 'csr' and x.ndim == 2 and min(x.shape) > 0, 'CSR shape')
    require(x.indptr.shape == (x.shape[0] + 1,) and x.indptr[0] == 0, 'CSR pointers')
    require(x.data.shape == x.indices.shape and x.indices.ndim == 1, 'CSR indices')
    require(len(x.data) == x.indptr[-1] and x.dtype.kind in 'iuf', 'Data')
    require(np.all(x.indptr[1:] >= x.indptr[:-1]), 'Offsets')
    require(np.isfinite(x.data).all() and (x.data != 0).all(), 'Zero or nonfinite')
    require((x.indices >= 0).all() and (x.indices < x.shape[1]).all(), 'Key range')
    # Check rows directly; sparse format flags can outlive in-place edits.
    order = x.indices[1:] > x.indices[:-1]
    cuts = x.indptr[1:-1]
    order[cuts[(cuts > 0) & (cuts < len(x.data))] - 1] = True
    require(order.all(), 'Repeated or unsorted key')
    return np.bincount(x.indices, minlength=x.shape[1]).astype(np.int64)


def document_counts(blocks, width, expected_rows):
    """Document blocks may stream from an immutable index; never densify."""
    df = np.zeros(width, np.int64)
    n = 0
    for block in blocks:
        require(block.shape[1] == width, 'Dictionary')
        n += block.shape[0]
        require(n <= expected_rows, 'Document overflow')
        df += support(block)
    require(n == expected_rows > 0 and np.all(df <= n), 'Document count')
    return df


def distribution(work):
    ranks = np.sort(work)
    return dict(total=int(work.sum()), mean=float(work.mean()),
                p95=int(ranks[(95 * len(ranks) - 1) // 100]), max=int(ranks[-1]))


def decomposition(q0, q1, df0, df1):
    """Caller fixes query and corpus identities; keys span BOTH channels."""
    require(q0.shape == q1.shape, 'Query shape')
    freq = [support(q) for q in (q0, q1)]
    for counts in (df0, df1):
        require(counts.shape == (q0.shape[1],) and counts.dtype.kind in 'iu'
                and np.all(counts >= 0), 'Document frequencies')
    require(4 * max(int(df0.max()), int(df1.max())) * q0.shape[0] * q0.shape[1]
            <= np.iinfo(np.int64).max, 'Work overflow')
    base, updated = [c.astype(np.int64, copy=False) for c in (df0, df1)]
    work = {}
    for name, q, f, counts in [('frozen', q0, freq[0], base), ('query', q1, freq[1], base),
                               ('document', q0, freq[0], updated), ('joint', q1, freq[1], updated)]:
        prefix = np.cumsum(counts[q.indices], dtype=np.int64)
        visits = np.diff(np.r_[np.int64(0), prefix][q.indptr])
        require(int(visits.sum()) == int(f @ counts), 'QF x DF mismatch')
        work[name] = visits
    interaction = work['joint'] - work['query'] - work['document'] + work['frozen']
    require(int(interaction.sum()) == int((freq[1] - freq[0]) @ (updated - base)), 'Interaction')
    stats = {k: distribution(v) for k, v in work.items()}
    stats['cross'] = dict(total=int(interaction.sum()), up=int((interaction > 0).sum()),
                          down=int((interaction < 0).sum()))
    return stats, work, interaction
