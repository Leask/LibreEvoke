"""Signed, exhaustive WeMM controls over authenticated T2 TRAIN arrays.

Only scores of recurring slots cross a tile boundary. A repeated neural
input still has independent BM25 contributions and its own judgment.
"""

from hashlib import sha256
import math
from typing import NamedTuple

import numpy as np

from l2_reference_metrics import centered, coefficient
from l3_dense_inventory import BLOCK
from l3_graded import LIMIT, readout
from l3_supply import require
from l3_train_readout import bounds, cutoff, lexical_parts, merge


TILE = BLOCK * 16
BATCH = 128
SYSTEMS = ('dense', 'dense_bm25')


class Corpus(NamedTuple):
    order: str
    slot: np.ndarray
    first: np.ndarray
    mapping: dict
    vectors: tuple  # independent SHA-256 pins, one per FP32 block


class Queries(NamedTuple):
    topics: np.ndarray
    vectors: np.ndarray
    digest: str
    terms: tuple


class Judgments(NamedTuple):
    order: str
    topics: np.ndarray
    rows: tuple  # one (positions, grades) pair per topic


def calibration(dense, bm25):
    """Only takes prealigned, exposed FIT channels. Never a development panel."""
    require(all(x.shape == (256, 5) and x.dtype.str == '<f8'
                and x.flags.c_contiguous and np.isfinite(x).all()
                for x in (dense, bm25)), 'FIT channels')
    require(abs(dense).max() <= 1.00003 and bm25.min() >= 0, 'FIT ranges')
    require(all(np.ptp(x, axis=1).any() for x in (dense, bm25)), 'Constant FIT channel')
    d, b = ([centered(row) for row in x] for x in (dense, bm25))
    scale = coefficient(d, b)
    require(math.isfinite(scale) and scale > 0., 'FIT coefficient')
    return dict(beta=scale, dense_energy=math.fsum(d), bm25_energy=math.fsum(b),
                dense_sha256=sha256(dense).hexdigest(), bm25_sha256=sha256(bm25).hexdigest())


def check_vectors(x, shape, pin):
    require(x.shape == shape and x.dtype.str == '<f4' and x.flags.c_contiguous
            and sha256(x).hexdigest() == pin and np.isfinite(x).all()
            and np.all(abs(np.linalg.norm(x, axis=1) - 1.) <= 1e-5), 'Vector block')


def recurring(corpus):
    """Return only slots reused beyond the tile of their first occurrence."""
    slot, first = corpus.slot, corpus.first
    n, u = len(slot), len(first)
    require(0 < u <= n < 2 ** 31 and len(corpus.vectors) == (u + BLOCK - 1) // BLOCK,
            'Vector coverage')
    for name, x in (('slot', slot), ('first', first)):
        require(x.ndim == 1 and x.dtype.str == '<i4' and x.flags.c_contiguous
                and sha256(x).hexdigest() == corpus.mapping[name], 'Ordinal mapping')
    require(first[0] == 0 and first[-1] < n and np.all(first[1:] > first[:-1])
            and slot.min() >= 0 and slot.max() < u
            and np.array_equal(slot[first], np.arange(u)), 'Representative')
    position = np.arange(n, dtype=np.int32)
    origin = first[slot]
    require((origin <= position).all(), 'Forward alias')
    aliases = np.flatnonzero(origin < position)
    start = first[::TILE]
    later = start.searchsorted(aliases, side='right') - 1
    return np.unique(slot[aliases][slot[aliases] // TILE < later])


def tiles(corpus, stream, width):
    """Verify the concatenation of fixed-size FP32 shards once, including EOF."""
    stream = iter(stream)
    u = len(corpus.first)
    buffer = np.empty((min(TILE, u), width), dtype=np.float64)
    for a in range(0, u, TILE):
        b = min(a + TILE, u)
        for at in range(a, b, BLOCK):
            start, x = next(stream, (None, None))
            require(type(start) is int and start == at, 'Block order')
            count = min(BLOCK, u - at)
            check_vectors(x, (count, width), corpus.vectors[at // BLOCK])
            buffer[at - a:at - a + count] = x
        yield a, b, buffer[:b - a]
    marker = object()
    require(next(stream, marker) is marker, 'Trailing block')


def _operand(queries):
    ids, q = queries.topics, queries.vectors
    require(ids.ndim == 1 and ids.dtype.kind in 'iu' and len(ids) == len(queries.terms)
            and len(ids) > 0 and ids.min() >= 0 and len(np.unique(ids)) == len(ids)
            and q.ndim == 2 and q.shape[1] > 0, 'Query layout')
    check_vectors(q, (len(ids), q.shape[1]), queries.digest)
    return q.astype(np.float64)


def _dot_groups(corpus, stream, groups):
    """Only share the document tile. Keep role-local matrix shapes and aliases."""
    operands = [_operand(q) for q in groups]
    require(len({x.shape[1] for x in operands}) == 1, 'Query widths')
    saved = recurring(corpus)
    buffers = [np.full((len(x), len(saved)), np.nan) for x in operands]
    first = corpus.first
    for a, b, documents in tiles(corpus, stream, operands[0].shape[1]):
        left = int(first[a])
        right = int(first[b]) if b < len(first) else len(corpus.slot)
        slots = corpus.slot[left:right]
        prior = slots < a
        take = saved.searchsorted(slots[prior])
        require(np.array_equal(saved[take], slots[prior]), 'Missing alias')
        lo, hi = saved.searchsorted([a, b])
        for group, x in enumerate(operands):
            memory = buffers[group]
            for start in range(0, len(x), BATCH):
                end = min(len(x), start + BATCH)
                raw = x[start:end] @ documents.T
                if hi > lo:
                    memory[start:end, lo:hi] = raw[:, saved[lo:hi] - a]
                if len(slots) == b - a:
                    scores = raw
                else:
                    scores = np.take(raw, np.maximum(slots - a, 0), axis=1)
                    scores[:, prior] = memory[start:end, take]
                require(np.isfinite(scores).all(), 'Invalid signed score')
                yield group, left, start, scores


def dots(corpus, stream, queries):
    """Yield consecutive PID tiles in batches, expanding aliases after the dot."""
    for _, left, start, scores in _dot_groups(corpus, stream, (queries,)):
        yield left, start, scores


def lexical_tile(parts, norm, start, length):
    """Raw B: term additions in original column order, before beta."""
    out = np.zeros(length)
    visits = 0
    for ids, counts, raw, _ in parts:
        a, b = bounds(ids, start, start + length)
        if a < b:
            rows = ids[a:b]
            tf = counts[a:b].astype(np.float64)
            impact = (2.2 * tf / (tf + norm[rows])).astype(np.float16)
            require(np.isfinite(impact).all() and (impact > 0).all(), 'Term impact')
            out[rows - start] += impact.astype(np.float64) * raw
            visits += int(b - a)
    return out, visits


class Signed:
    """Two independent frontiers; never filter on sign or judgment."""
    def __init__(self, n, ids, grades, parts, *, trace=False):
        ids, grades = np.asarray(ids), np.asarray(grades)
        require(ids.ndim == 1 and len(ids) and ids.dtype.kind in 'iu'
                and ids.min() >= 0 and ids.max() < n
                and len(np.unique(ids)) == len(ids), 'Judged positions')
        require(grades.shape == ids.shape and grades.dtype.kind in 'iu'
                and grades.min() >= 0 and grades.max() <= 3, 'Grading')
        order = ids.argsort()
        self.ids = ids[order].astype(np.intp)
        self.grades = grades[order]
        self.tracked = np.full((2, len(ids)), np.nan)
        self.heads = [(np.empty(0), 0) for _ in SYSTEMS]
        self.n, self.parts = n, parts
        self.at = self.visits = 0
        self.trace = trace
        self.capacity = max(LIMIT, len(ids) + 100) if trace else LIMIT

    def consume(self, start, scores, norm, beta):
        end = start + len(scores)
        require(start == self.at < end <= self.n, 'Score coverage')
        lo, hi = self.ids.searchsorted([start, end])
        bm25, work = lexical_tile(self.parts, norm, start, len(scores))
        fused = scores + beta * bm25
        require(np.isfinite(fused).all(), 'Fusion overflow')
        for i, row in enumerate((scores, fused)):
            self.tracked[i, lo:hi] = row[self.ids[lo:hi] - start]
            self.heads[i] = merge(*self.heads[i], row, self.capacity)
        self.at = end
        self.visits += work

    def finish(self):
        require(self.at == self.n and np.isfinite(self.tracked).all()
                and self.visits == sum(len(p[0]) for p in self.parts), 'Incomplete readout')
        result = {}
        for i, name in enumerate(SYSTEMS):
            values, spill = self.heads[i]
            head = np.sort(values)[::-1]
            info = readout(head, spill, self.tracked[i], self.grades, False)
            if self.trace:
                from l3_rank_trace import ranks

                info['trace'] = ranks(head, spill, self.tracked[i], self.ids, self.grades, False)
            ties = {str(k): cutoff(head, spill, k) for k in (10, 50, 100, LIMIT)}
            result[name] = dict(**info, eligible=self.n, ties=ties,
                                lexical_visits=self.visits if i else 0)
        return result


def _states(corpus, queries, truth, lexical, lexical_order, beta, trace):
    n = len(corpus.slot)
    require(corpus.order == truth.order == lexical_order
            and len(bytes.fromhex(lexical_order)) == 32
            and lexical.post.shape[0] == n, 'PID identity')
    require(queries.topics.ndim == 1 and len(queries.topics) > 0, 'Topic layout')
    require(queries.topics.dtype.kind in 'iu' and truth.topics.dtype.kind in 'iu'
            and np.array_equal(queries.topics, truth.topics)
            and len(truth.rows) == len(queries.topics), 'Topic order')
    require(type(beta) is float and math.isfinite(beta) and beta > 0., 'Frozen scale')
    return [
        Signed(n, ids, grades, lexical_parts(lexical, terms, 1.), trace=trace)
        for (ids, grades), terms in zip(truth.rows, queries.terms, strict=True)
    ]


def _finish(queries, states):
    return [(int(i), state.finish()) for i, state in zip(queries.topics, states, strict=True)]


def score(corpus, stream, queries, truth, lexical, *, lexical_order, beta, trace=False):
    """Return ordinal-bound rows for the two dense ledgers after complete EOF."""
    states = _states(corpus, queries, truth, lexical, lexical_order, beta, trace)
    for left, start, scores in dots(corpus, stream, queries):
        for j, row in enumerate(scores, start):
            states[j].consume(left, row, lexical.norm, beta)
    return _finish(queries, states)


def score_roles(corpus, stream, study, depth, general, lexical, *,
                study_pin, lexical_order, beta):
    """Take (role, origin, queries) from each authenticated encoder join."""
    require(study.digest() == study_pin, 'Grade pin')
    d, g = study.depth, study.general
    require((d.role, g.role) == ('depth', 'general') and d.origin == g.origin,
            'Role lineage')
    require(set(d.topics).isdisjoint(g.topics)
            and set(d.roots).isdisjoint(g.roots)
            and set(study.fit_roots).isdisjoint(d.roots + g.roots), 'Role overlap')
    groups, states = [], []
    for labels, (role, origin, queries) in ((d, depth), (g, general)):
        truth = labels.truth(role, origin, queries.topics)
        states.append(_states(corpus, queries, truth, lexical, lexical_order, beta, True))
        groups.append(queries)

    for group, left, start, scores in _dot_groups(corpus, stream, groups):
        for j, row in enumerate(scores, start):
            states[group][j].consume(left, row, lexical.norm, beta)
    # Commit neither ledger until the iterator has also validated EOF.
    return tuple(_finish(q, rows) for q, rows in zip(groups, states, strict=True))
