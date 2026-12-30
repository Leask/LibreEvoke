"""Counterfactual frozen amplitude tests on exact-support contrast banks."""

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix

from l3_supply import require
from l3_support_census import words


ALPHA = 0.004739119311605699
UNIT = 2 ** 24
WIDTH = 32768
CELLS = ('native', 'flat_q', 'flat_d', 'flat_both', 'binary')


def sparse(postings):
    keys, weights = postings
    require(keys.shape == weights.shape and keys.ndim == 2 and keys.dtype.kind in 'iu'
            and keys.size and keys.min() >= 0 and keys.max() < WIDTH
            and np.all(keys[:, 1:] > keys[:, :-1]) and np.isfinite(weights).all()
            and weights.min() >= 0 and weights.max(axis=1).min() > 0
            and np.array_equal(weights, weights.astype('f2')), 'Invalid posting bank')
    i, j = np.nonzero(weights)
    scale = (weights[i, j].astype(float) * UNIT).astype(np.int64)
    return csr_matrix((scale, (i, keys[i, j])), shape=(len(keys), WIDTH))


def tally(x):
    return int(x.sum()), float(x.mean()), int(np.quantile(x, .95, method='inverted_cdf'))


def products(q, d):
    """Four integer reductions; audit against an independent posting traversal."""
    n = q.shape[0]
    require(n >= 3 and d.shape == (2 * n, q.shape[1]), 'Wrong layout')
    qc, dc = (np.diff(x.indptr).astype(np.int64) for x in (q, d))
    require(min(qc.min(), dc.min()) > 0, 'Empty support')
    # Guard flat-document numerators as well as native scores.
    limit = int(q.data.max()) * int(d.data.max()) * int(qc.max()) * int(dc.max())
    require(limit < 2 ** 63, 'Integer range')
    qm, dm = (x.sum(axis=1).A1 for x in (q, d))
    qi, di = q.sign(), d.sign()
    matrices = [(a @ b.T).toarray() for a, b in ((q, d), (qi, d), (q, di), (qi, di))]
    visits = matrices[3].sum(1)
    dcsc = d.tocsc()
    for i in range(n):
        row = np.zeros((4, 2 * n), dtype=np.int64)
        for pos in range(q.indptr[i], q.indptr[i + 1]):
            key, u = q.indices[pos], q.data[pos]
            sl = slice(dcsc.indptr[key], dcsc.indptr[key + 1])
            loc, v = dcsc.indices[sl], dcsc.data[sl]
            row[0, loc] += u * v
            row[1, loc] += v
            row[2, loc] += u
            row[3, loc] += 1
        require(all(np.array_equal(a[i], b) for a, b in zip(matrices, row, strict=True)),
                'Posting replay')
    require(np.array_equal(qi @ np.diff(dcsc.indptr).astype(np.int64), visits), 'Visits')
    native, flat_q, flat_d, binary = matrices
    # Positive query scalars cancel from within-query ranks. Remove them before
    # comparisons; keep the original query and document masses for replay.
    cells = dict(native=(native, None), flat_q=(flat_q, None),
                 flat_d=(flat_d * dm, dc), flat_both=(binary * dm, dc),
                 binary=(binary, None))
    stats = dict(visits=tally(visits), q_nnz=tally(qc), d_nnz=tally(dc),
                 masses=sha256(qm.tobytes() + dm.tobytes()).hexdigest(),
                 products=[sha256(x.tobytes()).hexdigest() for x in matrices])
    return cells, stats


def lexical(triples):
    n = len(triples)
    docs = [words(d) for _, a, b in triples for d in (a, b)]
    lengths = np.array([len(t) for t in docs])
    require(lengths.min() > 0, 'Empty lexical row')
    inv = defaultdict(list)
    for k, d in enumerate(docs):
        for t, count in Counter(d).items():
            inv[t].append((k, count))
    fixed, bm = np.zeros((2, n, n * 2))
    visits = np.zeros(n, dtype=np.int64)
    avg = lengths.mean()
    for i, (text, _, _) in enumerate(triples):
        for term in sorted(set(words(text))):
            posting = inv[term]
            visits[i] += len(posting)
            if not posting:
                continue
            j, tf = np.asarray(posting).T
            idf = np.log1p((len(docs) - len(posting) + .5) / (len(posting) + .5))
            fixed[i, j] += idf * 2.2 * tf / (tf + 1.2)
            bm[i, j] += idf * 2.2 * tf / (tf + 1.2 * (.25 + .75 * lengths[j] / avg))
        require(fixed[i, 2 * i] == fixed[i, 2 * i + 1], 'TF mismatch')
    return lengths, fixed, bm, visits


def wins(nums, denom=None):
    require(nums.ndim == 2 and nums.shape[1] == 2 * len(nums)
            and np.isfinite(nums).all(), 'Score bank')
    left, right = nums[:, ::2], nums[:, 1::2]
    if denom is not None:
        require(denom.shape == (nums.shape[1],) and denom.min() > 0
                and nums.dtype == denom.dtype == np.int64 and nums.min() >= 0, 'Ratio')
        if int(nums.max()) * int(denom.max()) >= 2 ** 63:
            left, right = left.astype(object), right.astype(object)
        left = left * denom[1::2]
        right = right * denom[::2]
    return .5 * ((left > right).astype(int) + (left >= right).astype(int))


def exposure(nums, denom, offset):
    n = len(nums)
    ids = 2 * np.arange(n) + offset
    selected = nums[np.arange(n), ids]
    if denom is None:
        sign = np.sign(nums - selected[:, None])
    else:
        if int(nums.max()) * int(denom.max()) >= 2 ** 63:
            nums = nums.astype(object)
        a, b = nums * denom[ids, None], selected.astype(nums.dtype)[:, None] * denom
        sign = (a > b).astype(np.int8) - (a < b).astype(np.int8)
    above, ties = (sign > 0).sum(1), (sign == 0).sum(1)
    require(ties.min() >= 1, 'No rank')
    return {str(k): float(np.clip((k - above) / ties, 0, 1).mean()) for k in (10, 100)}


def interval(value, deleted):
    n = len(deleted)
    se = float(np.sqrt((n - 1) * np.mean((deleted - deleted.mean()) ** 2)))
    return [float(value), float(value - 1.96 * se), float(value + 1.96 * se)]


def measure(h):
    """Leave out both roles of a triple, not just the matched diagonal."""
    n = len(h)
    require(h.shape == (n, n) and n > 2 and np.isfinite(h).all(), 'Jackknife')
    own = h.diagonal()
    matched = own.mean()
    total = h.sum() - own.sum()
    off = total / (n * (n - 1))
    own_del = (own.sum() - own) / (n - 1)
    off_del = (total - h.sum(0) - h.sum(1) + 2 * own) / ((n - 1) * (n - 2))
    return dict(own=interval(matched, own_del), other=interval(off, off_del),
                corrected=interval(matched - off, own_del - off_del))


def contrasts(h):
    a, b, c, d, e = (h[key] for key in CELLS)
    delta = a - d
    q = ((a - b) + (c - d)) / 2
    doc = ((a - c) + (b - d)) / 2
    require(np.array_equal(q + doc, delta), 'Allocation')
    return dict(primary=measure(delta), query=measure(q), document=measure(doc),
                interaction=measure(a - b - c + d), mass=measure(d - e),
                identity=measure(e - .5))


def evaluate(triples, query, documents):
    cells, stats = products(sparse(query), sparse(documents))
    lengths, fixed, bm, lexical_visits = lexical(triples)
    n = len(triples)
    cells.update(short=(np.broadcast_to(-lengths, bm.shape), None),
                 tf=(fixed, None), bm25=(bm, None),
                 hybrid=(cells['native'][0] / UNIT ** 2 + ALPHA * bm, None))
    scores, h = {}, {}
    for key, (nums, den) in cells.items():
        h[key] = wins(nums, den)
        own = h[key].diagonal()
        scores[key] = dict(estimate=measure(h[key]), won=int(sum(own == 1)),
                           tied=int(sum(own == .5)), lost=int(sum(own == 0)),
                           e=exposure(nums, den, 0), c=exposure(nums, den, 1))
    out = contrasts(h)
    gross = h['native'].diagonal() - h['flat_both'].diagonal()
    length = lengths[::2] == lengths[1::2]
    require(np.all(h['tf'].diagonal() == .5)
            and np.all(h['bm25'].diagonal()[length] == .5), 'Lexical control')
    main = out['primary']
    verdict = 'inconclusive'
    if (main['corrected'][1] > 0 and main['own'][0] > 0
            and scores['native']['estimate']['corrected'][1] > 0):
        verdict = 'amplitude'
    if main['corrected'][2] < 0 and main['own'][0] < 0:
        verdict = 'against'
    return dict(n=n, stats=stats, scores=scores, contrasts=out, verdict=verdict,
                lexical_visits=tally(lexical_visits),
                changes=[int(np.sum(gross == v)) for v in (-1, -.5, 0, .5, 1)],
                same_length=dict(n=int(length.sum()), gain=float(gross[length].sum())))
