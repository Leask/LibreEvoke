"""Offline, exhaustive Q64/D192 readout from an ordered stream of compact rows.

The source must authenticate shard contents and the corpus order. No learned
state, label lookup, top-k truncation of results or query-time second stage.
"""

import re
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from l3_supply import require


TILE = 16384
ATOMS = 32768
# The smallest positive FP16 impact is 2^-24. Keep every hit normal in FP64.
MIN_QUERY = 2. ** (-1022 + 24)


class Tile(NamedTuple):
    ptr: np.ndarray
    local: np.ndarray
    impact: np.ndarray


class Scores(NamedTuple):
    scores: np.ndarray
    semantic_visits: int
    lexical_visits: int


def checked(start, ptr, keys, values, expected):
    """Accept only canonical, contiguous inputs. Never round a fresh score."""
    require(type(start) is int and start == expected, 'Shard order')
    require(ptr.ndim == 1 and ptr.dtype.kind in 'iu' and 1 < len(ptr) <= TILE + 1
            and ptr[0] == 0 and ptr[-1] == len(keys)
            and np.all(ptr[1:] > ptr[:-1]), 'Shard pointers')
    counts = np.diff(ptr)
    require(counts.max() <= 192, 'D192')
    require(keys.ndim == 1 and keys.dtype.kind in 'iu' and keys.min() >= 0
            and keys.max() < ATOMS, 'Atom range')
    valid = keys[1:] > keys[:-1]
    valid[ptr[1:-1] - 1] = True
    require(valid.all(), 'Duplicate or unordered atom')
    require(values.shape == keys.shape and values.dtype.kind == 'f'
            and values.dtype.itemsize <= 8 and np.isfinite(values).all()
            and values.min() > 0 and values.max() <= 65504., 'Impacts')
    rounded = values.astype(np.float16, copy=False)
    require(np.array_equal(values, rounded), 'Not stored half precision')
    # A producer can reuse input buffers as soon as it yields the next shard.
    return counts.astype(np.int32), keys.astype(np.int32), rounded.copy()


def pack(parts):
    sizes, keys, values = (np.concatenate(x) for x in zip(*parts, strict=True))
    ptr = np.empty(len(sizes) + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(sizes, out=ptr[1:])
    # Transpose the half bit patterns, not rounded or widened sparse values.
    rows = csr_matrix((values.view(np.uint16), keys, ptr), shape=(len(sizes), ATOMS))
    cols = rows.tocsc()
    require(cols.dtype == np.uint16 and cols.indptr.dtype == np.int32
            and cols.has_canonical_format and cols.nnz == len(keys), 'Transpose')
    tile = Tile(cols.indptr, cols.indices.astype(np.uint16), cols.data.view(np.float16))
    for array in tile:
        array.flags.writeable = False
    return tile


def tiles(shards, n):
    """Keep only one tile of source rows plus the current incoming shard."""
    parts = []
    consumed = pending = 0
    for start, ptr, ids, weights in shards:
        sizes, keys, values = checked(start, ptr, ids, weights, consumed)
        consumed += len(sizes)
        require(consumed <= n, 'Excess rows')
        i = 0
        while i < len(sizes):
            j = min(len(sizes), i + TILE - pending)
            a, b = ptr[i], ptr[j]
            parts.append((sizes[i:j], keys[a:b], values[a:b]))
            pending += j - i
            i = j
            if pending == TILE:
                yield pack(parts)
                parts.clear()
                pending = 0
    require(consumed == n, 'Missing rows')
    if pending:
        yield pack(parts)


class Semantic:
    """Immutable document postings. Rebuild when the document encoder changes."""

    def __init__(self, shards, n, *, order):
        require(type(n) is int and n > 0 and type(order) is str
                and re.fullmatch('[0-9a-f]{64}', order), 'Corpus identity')
        self.n = n
        self.order = order
        self.tiles = tuple(tiles(shards, n))

    def frequencies(self):
        df = np.zeros(ATOMS, dtype=np.int64)
        for tile in self.tiles:
            df += np.diff(tile.ptr)
        return df

    def score(self, keys, weights):
        keys, weights = np.asarray(keys), np.asarray(weights)
        require(keys.ndim == 1 and keys.dtype.kind in 'iu' and 0 < len(keys) <= 64
                and keys[0] >= 0 and keys[-1] < ATOMS
                and (keys[1:] > keys[:-1]).all(), 'Q64')
        require(weights.shape == keys.shape and weights.dtype.kind == 'f'
                and weights.dtype.itemsize <= 8 and np.isfinite(weights).all()
                and float(weights.min()) >= MIN_QUERY, 'Query weights')
        ids = keys.astype(np.intp)
        q = weights.astype(np.float64, copy=False)
        scores = np.zeros(self.n)
        visits = 0
        for i, tile in enumerate(self.tiles):
            out = scores[i * TILE:(i + 1) * TILE]
            lo, hi = tile.ptr[ids], tile.ptr[ids + 1]
            visits += int((hi - lo).sum())
            for j in np.flatnonzero(hi > lo):
                span = slice(lo[j], hi[j])
                out[tile.local[span]] += q[j] * tile.impact[span].astype(np.float64)
        require(np.isfinite(scores).all(), 'Semantic overflow')
        return Scores(scores, visits, 0)

    def hybrid(self, keys, weights, lexical, terms, scale, *, lexical_order):
        """Require the externally verified lexical order, not just matching N."""
        require(lexical.post.shape[0] == self.n and lexical_order == self.order, 'Corpus mismatch')
        initial, visits, _ = self.score(keys, weights)
        result = lexical.score(terms, scale, initial=initial)
        return Scores(result.scores, visits, result.full_visits)
