"""Offline BM25 additions to a single sparse accumulator.

Input is the verified, immutable CSC from l3_lex_cache.read. No document
selector, grading, scale fitting, or real-data entry point lives here.
"""

from typing import NamedTuple

import numpy as np

from l3_blind_inputs import View
from l3_lex_cache import key
from l3_supply import require


class Result(NamedTuple):
    scores: np.ndarray
    full_visits: int


class Lexical:
    """One corpus for both full ranking and private slate preparation."""

    def __init__(self, postings, lengths, keys):
        n, m = postings.shape
        require(postings.format == 'csc' and postings.has_canonical_format
                and postings.dtype == np.int32 and n > 0 and m > 0, 'TF layout')
        require(keys.shape == (m,) and keys.dtype == np.dtype('V32'), 'Vocabulary')
        require(lengths.shape == (n,) and lengths.dtype == np.int32
                and lengths.min() >= 0 and lengths.max() > 0, 'Lengths')
        self.post = postings
        self.order = keys.argsort()
        self.sorted_keys = keys[self.order]
        require(not np.any(self.sorted_keys[1:] == self.sorted_keys[:-1]), 'Duplicate key')
        self.norm = 1.2 * (.25 + .75 * lengths / lengths.mean())

    def columns(self, terms):
        require(not isinstance(terms, (str, bytes)), 'Expected token sequence')
        names = set(terms)
        require(all(type(t) is str and t and '\0' not in t for t in names), 'Query keys')
        sought = np.asarray([key(t) for t in names], dtype='V32')
        pos = self.sorted_keys.searchsorted(sought).clip(max=len(self.order) - 1)
        found = self.order[pos[self.sorted_keys[pos] == sought]]
        # Digest order is for lookup only. Preserve original column order.
        return np.sort(found)

    def score(self, terms, scale, *, positions=None, initial=None):
        """Full corpus, or only the supplied distinct ordinals in caller order.

        full_visits always means full list lengths, not binary-search work.
        initial must already be evaluated on the same rows in the same order.
        """
        n = self.post.shape[0]
        require(isinstance(scale, (float, np.floating)) and np.isfinite(scale)
                and scale > 0., 'Positive frozen scale')
        if positions is not None:
            positions = np.asarray(positions)
            require(positions.ndim == 1 and positions.dtype.kind in 'iu' and len(positions)
                    and positions.min() >= 0 and positions.max() < n
                    and np.unique(positions).size == len(positions), 'Row positions')
            positions = positions.astype(np.int32)
        size = n if positions is None else len(positions)
        if initial is None:
            out = np.zeros(size, dtype=np.float64)
        else:
            require(initial.dtype == np.float64 and initial.shape == (size,)
                    and np.isfinite(initial).all() and initial.min() >= 0, 'Sparse seed')
            out = initial.copy()

        visits = 0
        for column in self.columns(terms):
            a, b = self.post.indptr[column:column + 2]
            df = int(b - a)
            require(0 < df <= n, 'DF range')
            visits += df
            weight = float(np.float32(np.log((n + 1.) / (.5 + df)))) * float(scale)
            ids = self.post.indices[a:b]
            counts = self.post.data[a:b]
            if positions is None:
                target = ids
            else:
                at = ids.searchsorted(positions).clip(max=df - 1)
                target = np.flatnonzero(ids[at] == positions)
                ids = positions[target]
                counts = counts[at[target]]
            tf = counts.astype(np.float64)
            impact = (2.2 * tf / (tf + self.norm[ids])).astype(np.float16)
            require(np.isfinite(weight) and weight > 0 and np.all(impact > 0), 'Rounding')
            out[target] += weight * impact.astype(np.float64)
        require(np.isfinite(out).all(), 'Overflow')
        return Result(out, visits)

    def offsets(self, view, query_input, terms, mapping, scale):
        """Private join only. Do not send source IDs or the mapping to replay."""
        require(type(view) is View and query_input == view.query and len(mapping) == 5
                and len(view.documents) == 5 and set(view.documents) == set(mapping),
                'Display binding')
        rows = [mapping[d] for d in view.documents]
        require(all(type(i) is int for i in rows), 'Document ordinal')
        return self.score(terms, scale, positions=rows).scores
