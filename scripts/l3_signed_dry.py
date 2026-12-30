"""Synthetic one-thread rehearsal. No model, disk vectors or input arguments."""

from hashlib import sha256
import json
import platform
import signal
from statistics import median
import time
import tracemalloc
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix

import l3_dense_readout as reader
from l3_dense_screen import BETA, BLOCK, ORDER, peak, sha
from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_query_grading import Group, Study
from l3_supply import require
from l3_train_dry import N, lexical
from l3_train_readout import bounds, lexical_parts


def original(ids, start, end):
    return ids.searchsorted([start, end])


def _lexical(parts, norm, start, length, seek):
    """Raw B: term additions in original column order, before beta."""
    out = np.zeros(length)
    visits = 0
    for ids, counts, raw, _ in parts:
        a, b = seek(ids, start, start + length)
        if a < b:
            rows = ids[a:b]
            tf = counts[a:b].astype(np.float64)
            impact = (2.2 * tf / (tf + norm[rows])).astype(np.float16)
            require(np.isfinite(impact).all() and (impact > 0).all(), 'Term impact')
            out[rows - start] += impact.astype(np.float64) * raw
            visits += int(b - a)
    return out, visits


def timer(parts, norm, size, seek):
    scores = np.empty(N, dtype=np.float64)
    visits = 0
    start = time.perf_counter()
    for i in range(0, N, size):
        count = min(N - i, size)
        scores[i:i + count], seen = _lexical(parts, norm, i, count, seek)
        visits += seen
    duration = time.perf_counter() - start
    return duration, visits, sha256(scores).hexdigest()


def allocation(ids, seek):
    tracemalloc.start()
    try:
        a, b = seek(ids, 0, 8192)
        peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    require((a, b) == (0, 2731), 'Column offsets')
    return peak_bytes


def lexical_replay():
    lex, terms = lexical()
    parts = lexical_parts(lex, terms, 1.)
    ids = parts[0][0]
    oracle = lex.score(terms, 1.)
    expected = oracle.full_visits, sha256(oracle.scores).hexdigest()
    result = dict(count=N, df=len(ids), dtype=ids.dtype.str, visits=expected[0],
                  digest=expected[1], lookup_bytes=[allocation(ids, f)
                                                  for f in (original, bounds)])
    for size in (8192, 65536):
        pairs = []
        for j in range(6):
            methods = (original, bounds) if j % 2 == 0 else (bounds, original)
            pair = []
            for seek in methods:
                seconds, visit, pin = timer(parts, lex.norm, size, seek)
                require((visit, pin) == expected, 'BM25 arithmetic')
                pair.append(seconds)
            if j > 0:
                pairs.append(pair if j % 2 == 0 else pair[::-1])
        old, new = map(median, zip(*pairs, strict=True))
        result[str(size)] = dict(seconds=pairs, baseline=old, typed=new,
                                 reduction=1. - new / old)
    result['pass'] = (result['8192']['reduction'] >= .10
                      and result['65536']['reduction'] >= -.05)
    return result


def fixture(u, aliases, width, sizes):
    n = u + aliases
    first = np.arange(u, dtype='<i4')
    slots = np.concatenate([first, first[:aliases]])
    rng = np.random.default_rng(34048)
    docs = rng.integers(0, 2, size=(u, width), dtype=np.int8).astype('<f4')
    docs *= 2.
    docs -= 1.
    docs /= np.sqrt(width)
    pins = tuple(sha(docs[i:i + BLOCK]) for i in range(0, u, BLOCK))
    corpus = reader.Corpus(ORDER, slots, first, dict(slot=sha(slots), first=sha(first)), pins)
    # The first neural slot has a lexical match; its alias at u does not.
    hits = np.arange(0, u, 7, dtype=np.int32)
    post = csc_matrix((np.ones(len(hits), dtype=np.int32), hits, [0, len(hits)]),
                      shape=(n, 1))
    lex = Lexical(post, np.full(n, 2, dtype=np.int32), np.asarray([key('x')], dtype='V32'))
    groups, encodings = [], []
    for j, (role, count) in enumerate(zip(('depth', 'general'), sizes, strict=True)):
        topics = tuple(range(j, 2 * count, 2))
        q = rng.standard_normal((count, width), dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        q[0] = 0.
        q[0, 0] = 1. if not j else -1.
        terms = tuple(('x', 'x') if i % 3 != 1 else ('z',) for i in range(count))
        queries = reader.Queries(np.asarray(topics, dtype='<i4'), q, sha(q), terms)
        rows = (((0, u - 1, u, n - 1), (3 - 3 * j, 2, 3 * j, 1)),) * count
        groups.append(Group(role, '7' * 64, ORDER, topics, topics, rows))
        encodings.append((role, groups[-1].origin, queries))
    return corpus, docs, lex, Study((2 * sum(sizes),), *groups), encodings


def replay(u, aliases, width, sizes):
    """Hash every frontier input in order, not just the eventual winners."""
    corpus, docs, lex, study, encodings = fixture(u, aliases, width, sizes)
    options = dict(lexical_order=ORDER, beta=BETA)
    dot, merge = reader._dot_groups, reader.merge

    def measure(joint):
        digests = [sha256(), sha256()]
        counts = [0, 0]
        starts = [0, 0]
        traversals = raw_bytes = 0

        def stream():
            nonlocal traversals, raw_bytes
            traversals += 1
            for i in range(0, u, BLOCK):
                data = docs[i:i + BLOCK]
                raw_bytes += data.nbytes
                yield i, data

        def observe(*args):
            nonlocal role_id
            for g, left, start, scores in dot(*args):
                role_id = offset + g
                length = min(reader.BATCH, sizes[role_id] - start)
                require(start == starts[role_id] and len(scores) == length, 'Batch boundary')
                starts[role_id] = (start + length) % sizes[role_id]
                digests[role_id].update(f'{left}:{start}:{scores.shape}:'.encode())
                yield g, left, start, scores

        def capture(head, spill, values, limit):
            digests[role_id].update(values)
            counts[role_id] += len(values)
            return merge(head, spill, values, limit)

        offset = role_id = 0
        with patch.object(reader, '_dot_groups', observe), patch.object(reader, 'merge', capture):
            if joint:
                result = reader.score_roles(corpus, stream(), study, *encodings, lex,
                                            study_pin=study.digest(), **options)
            else:
                separate = []
                for offset, labels in enumerate((study.depth, study.general)):
                    role, origin, q = encodings[offset]
                    truth = labels.truth(role, origin, q.topics)
                    separate.append(reader.score(corpus, stream(), q, truth, lex,
                                                 **options, trace=True))
                result = tuple(separate)
        require(counts == [2 * (u + aliases) * k for k in sizes], 'Missing values')
        require(traversals == (1 if joint else 2)
                and raw_bytes == traversals * docs.nbytes, 'Vector traffic')
        return result, [d.hexdigest() for d in digests], raw_bytes

    tick = time.perf_counter()
    separate, old, before = measure(False)
    combined, new, after = measure(True)
    require(old == new and separate == combined, 'Role mismatch')
    return dict(slots=u, aliases=aliases, width=width, queries=sizes,
                separate_bytes=before, shared_bytes=after, score_sha256=new,
                comparisons_per_arm=(u + aliases) * sum(sizes),
                wall_s=time.perf_counter() - tick, peak_bytes=peak())


def main():
    signal.alarm(120)
    tick = time.perf_counter()
    result = dict(lexical=lexical_replay(), roles=[
        replay(2301297, 2346, 8, (1, 1)),
        replay(8192 + 17, 3, 4096, (129, 131)),
        replay(8192 + 27, 9, 16, (1249, 2048)),
    ])
    result.update(peak_bytes=peak(), wall_s=time.perf_counter() - tick,
                  python=platform.python_version(), numpy=np.__version__)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
