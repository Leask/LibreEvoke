"""One exhaustive traversal for the fixed-support T2 TRAIN heads.

Shared arithmetic does not imply shared rankings or cheaper per-model DF.
The caller authenticates the collection order, fits, and lexical scale.
"""

from typing import NamedTuple

import numpy as np

from l3_graded import LIMIT, readout
from l3_stream import ATOMS, MIN_QUERY, TILE
from l3_supply import require


class Query(NamedTuple):
    keys: np.ndarray
    weights: np.ndarray
    relative_l2: np.ndarray
    transport: np.ndarray


def project(keys, weights, states, basis, matrices):
    """Apply prechecked spectral heads, including the unmodified first row."""
    ids = np.asarray(keys)
    w, h, e, heads = (np.asarray(x, dtype=np.float64)
                      for x in (weights, states, basis, matrices))
    require(ids.ndim == 1 and ids.dtype.kind in 'iu' and 0 < len(ids) <= 64
            and ids.min() >= 0 and ids.max() < ATOMS and (ids[1:] > ids[:-1]).all()
            and ids.shape == w.shape and np.isfinite(w).all()
            and w.min() >= 0 and 0 < w.max() <= 65504.
            and np.array_equal(w, w.astype(np.float16)), 'Frozen Q64')
    require(h.shape == e.shape == (len(w), 128) and heads.ndim == 3
            and 0 < len(heads) <= 42 and heads.shape[1:] == (128, 128)
            and np.isfinite(heads).all(), 'Head shapes')
    active = w > 0
    for x in (h, e):
        require(np.allclose(np.linalg.norm(x, axis=1), active, atol=1e-5, rtol=0),
                'Feature norm')
    w, h, e = w[active], h[active], e[active]
    mass = w.sum()
    offset = ((h @ heads.transpose(0, 2, 1)) * e).sum(axis=-1)
    center = (offset * w).sum(axis=1, keepdims=True) / mass
    delta = w * (offset - center)
    q = np.vstack((w, w + delta))
    require(np.isfinite(q).all() and q.min() >= MIN_QUERY
            and np.all((q / w >= .5 - 1e-12) & (q / w <= 1.5 + 1e-12))
            and np.max(abs(q.sum(1) - mass)) <= 16 * np.spacing(mass), 'Weight envelope')
    drift = np.linalg.norm(q - w, axis=1) / np.linalg.norm(w)
    tv = abs(q - w).sum(axis=1) / (2 * mass)
    require(np.isfinite(drift).all() and np.isfinite(tv).all(), 'Drift')
    return Query(ids[active], q, drift, tv)


def bounds(ids, start, end):
    """Avoid promotion of a complete int32 list to the bounds' native width."""
    if ids.dtype == np.int32 and 0 <= start <= end < 2 ** 31:
        return ids.searchsorted(np.asarray((start, end), dtype=np.int32))
    return ids.searchsorted([start, end])


def lexical_parts(lexical, terms, scale):
    """Preserve canonical column order even when query words repeat."""
    post = lexical.post
    require(isinstance(scale, (float, np.floating)) and np.isfinite(scale)
            and scale > 0, 'Scale')
    scale = float(scale)
    parts = []
    for col in lexical.columns(terms):
        a, b = post.indptr[col:col + 2]
        df = int(b - a)
        require(0 < df <= post.shape[0], 'Lexical DF')
        weight = float(np.float32(np.log((post.shape[0] + 1.) / (.5 + df))))
        require(np.isfinite(weight * scale) and weight * scale > 0., 'Term weight')
        parts.append((post.indices[a:b], post.data[a:b], weight, weight * scale))
    return parts


def blocks(index, keys, weights, lexical, terms, scale, *, lexical_order):
    """Yield [frozen, learned..., SAE, BM25] per row and visits for this block."""
    require(index.n == lexical.post.shape[0] and index.order == lexical_order,
            'Document order')
    keys, q = np.asarray(keys), np.asarray(weights)
    require(keys.ndim == 1 and 0 < len(keys) <= 64 and keys.dtype.kind in 'iu'
            and keys[0] >= 0 and keys[-1] < ATOMS and np.all(keys[1:] > keys[:-1]),
            'Active IDs')
    require(q.dtype == np.float64 and q.ndim == 2 and 1 <= len(q) <= 43
            and q.shape[1] == len(keys) and np.isfinite(q).all()
            and q.min() >= MIN_QUERY, 'Head weights')
    keys = keys.astype(np.intp)
    factors = q.T.copy()
    cols = lexical_parts(lexical, terms, scale)
    batch = TILE * 4
    for start in range(0, index.n, batch):
        end = min(index.n, start + batch)
        scores = np.zeros((end - start, len(q) + 2))
        sem = lex = 0
        for i in range(start, end, TILE):
            tile = index.tiles[i // TILE]
            target = scores[i - start:i - start + TILE, :-2]
            lo, hi = tile.ptr[keys], tile.ptr[keys + 1]
            sem += int((hi - lo).sum())
            for j in np.flatnonzero(hi > lo):
                span = slice(lo[j], hi[j])
                impact = tile.impact[span].astype(np.float64)
                # Each ID occurs at most once in a validated posting list.
                target[tile.local[span]] += impact[:, None] * factors[j]
        scores[:, -2] = scores[:, 0]
        for ids, counts, raw, mixed in cols:
            a, b = bounds(ids, start, end)
            if a == b:
                continue
            rows = ids[a:b]
            tf = counts[a:b].astype(np.float64)
            tf = (2.2 * tf / (tf + lexical.norm[rows])).astype(np.float16)
            require(np.isfinite(tf).all() and np.all(tf > 0), 'Lexical impact')
            value = tf.astype(np.float64)
            local = rows - start
            scores[local, :-2] += (value * mixed)[:, None]
            scores[local, -1] += value * raw
            lex += int(b - a)
        require(np.isfinite(scores).all() and scores.min() >= 0., 'Score overflow')
        yield start, scores, sem, lex


def merge(head, spill, values, limit=LIMIT):
    """Unsorted top scores; a full head keeps a representative minimum first."""
    joined = np.concatenate((head, values))
    if len(joined) < limit:
        return joined, 0
    joined.partition(-limit)
    bound = joined[-limit]
    retained = spill if len(head) == limit and bound == head[0] else 0
    retained += int(np.count_nonzero(joined[:-limit] == bound))
    return joined[-limit:].copy(), retained


def cutoff(head, spill, k):
    """Full tie size and number of slots chosen; no artificial zero padding."""
    if len(head) < k:
        return 0, 0
    value = head[k - 1]
    size = int((head == value).sum()) + (spill if head[-1] == value else 0)
    return size, k - int((head > value).sum())


def summarize(stream, n, ids, grades, *, trace=False):
    ids, grades = np.asarray(ids), np.asarray(grades)
    require(type(n) is int and n > 0 and ids.ndim == 1 and len(ids) > 0
            and ids.dtype.kind in 'iu' and ids.min() >= 0 and ids.max() < n
            and len(np.unique(ids)) == len(ids), 'Judgment ordinals')
    require(grades.shape == ids.shape and grades.dtype.kind in 'iu'
            and grades.min() >= 0 and grades.max() <= 3, 'Grades')
    order = ids.argsort()
    ids, grades = ids[order].astype(np.intp), grades[order]
    capacity = max(LIMIT, len(ids) + 100) if trace else LIMIT
    at = found = sem = lex = 0
    for start, scores, v, u in stream:
        require(type(start) is int and start == at and scores.ndim == 2 and len(scores)
                and scores.dtype == np.float64 and 3 <= scores.shape[1] <= 45
                and np.isfinite(scores).all() and scores.min() >= 0., 'Score stream')
        if at == 0:
            width = scores.shape[1]
            tracked = np.empty((len(ids), width))
            heads = [(np.empty(0), 0) for _ in range(width)]
            eligible = [0] * width
        at += len(scores)
        require(at <= n and scores.shape[1] == width and min(v, u) >= 0, 'Block coverage')
        end = int(ids.searchsorted(at))
        tracked[found:end] = scores[ids[found:end] - start]
        found = end
        sem, lex = sem + v, lex + u
        for j, row in enumerate(np.ascontiguousarray(scores.T)):
            positive = row[row > 0]
            eligible[j] += len(positive)
            if len(positive):
                heads[j] = merge(*heads[j], positive, capacity)
    require(at == n and found == len(ids), 'Incomplete scores')
    result = []
    for j, (unsorted, spill) in enumerate(heads):
        head = np.sort(unsorted)[::-1]
        metrics = readout(head, spill, tracked[:, j], grades, True)
        if trace:
            from l3_rank_trace import ranks

            metrics['trace'] = ranks(head, spill, tracked[:, j], ids, grades, True)
        ties = {str(k): cutoff(head, spill, k) for k in (10, 50, 100, LIMIT)}
        result.append(dict(**metrics, eligible=eligible[j], ties=ties,
                           semantic_visits=sem if j != width - 1 else 0,
                           lexical_visits=lex if j != width - 2 else 0))
    require(len(set(eligible[:-2])) == 1, 'Unexpected hybrid support drift')
    return result
