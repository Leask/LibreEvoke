"""Bounded Ann-only rehearsal of the signed reader. No model or private rows."""

from hashlib import sha256
import json
import resource
import signal
import sys
import time

import numpy as np
from scipy.sparse import csc_matrix

from l3_dense_readout import (
    BATCH, BLOCK, SYSTEMS, TILE, Corpus, Judgments, Queries, recurring, score,
)
from l3_graded import evaluate
from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_supply import require


ORDER = '4' * 64
BETA = .0625


def peak():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    size = n if sys.platform == 'darwin' else n * 1024
    require(size < 3 * 2 ** 30, 'Peak limit')
    return size


def sha(x):
    return sha256(x).hexdigest()


def trial(u, aliases, count, width):
    """Exact signed dot reference is a single document coordinate."""
    tick = time.monotonic()
    n = u + aliases
    slots = np.concatenate([np.arange(u, dtype='<i4'), np.arange(aliases, dtype='<i4')])
    first = np.arange(u, dtype='<i4')
    rng = np.random.default_rng(34043)
    docs = rng.integers(0, 2, size=(u, width), dtype=np.int8).astype('<f4')
    docs *= 2.
    docs -= 1.
    docs /= np.sqrt(width)
    pins = tuple(sha(docs[i:i + BLOCK]) for i in range(0, u, BLOCK))
    corpus = Corpus(ORDER, slots, first, dict(slot=sha(slots), first=sha(first)), pins)
    cross = len(recurring(corpus))

    def stream():
        for i in range(0, u, BLOCK):
            if i % TILE == 0:
                peak()
            yield i, docs[i:i + BLOCK]

    topics = np.arange(count, dtype=np.int32)
    coordinate = (topics * 73) % width
    q = np.zeros((count, width), dtype='<f4')
    q[topics, coordinate] = 1
    terms = tuple(('x', 'x') if i % 2 else ('z',) for i in topics)
    queries = Queries(topics, q, sha(q), terms)
    rows = [([n - 1, 0, u - 1, 1], [3, 2, i % 2, 0]) for i in range(count)]
    truth = Judgments(ORDER, topics, rows)
    hits = np.arange(3, n, 17, dtype=np.int32)
    x = np.ones(len(hits), dtype=np.int32)
    post = csc_matrix((x, hits, [0, len(hits)]), shape=(n, 1))
    lex = Lexical(post, np.full(n, 2, dtype=np.int32), np.asarray([key('x')], dtype='V32'))
    begin = time.monotonic()
    result = score(corpus, stream(), queries, truth, lex, lexical_order=ORDER, beta=BETA)
    seconds = time.monotonic() - begin
    peak()
    require(len(result) == count, 'Missing query')
    for i, (ordinal, outcome) in enumerate(result):
        require(i == ordinal, 'Scored order')
        d = docs[:, coordinate[i]][slots].astype(np.float64)
        raw = lex.score(terms[i], 1.)
        for name, values in zip(SYSTEMS, (d, d + BETA * raw.scores), strict=True):
            expected = evaluate([(0, values)], n, *rows[i], sparse=False)
            ties = {}
            for k in (10, 50, 100, 1000):
                bound = np.partition(values, -k)[-k]
                ties[str(k)] = int((values == bound).sum()), k - int((values > bound).sum())
            work = raw.full_visits if name == 'dense_bm25' else 0
            require(outcome[name] == dict(expected, ties=ties, lexical_visits=work),
                    'Independent classification')
    return dict(positions=n, unique=u, queries=count, width=width, reused_slots=cross,
                signed_pairs=n * count, bytes_alias=8 * count * cross,
                tile_slots=TILE, batch_queries=BATCH, block_slots=BLOCK,
                elapsed=time.monotonic() - tick, scoring=seconds,
                checked_ledgers=2 * count, peak_bytes=peak())


def main():
    signal.alarm(120)
    checks = [
        trial(2301297, 2346, 3, 4),
        trial(TILE + 37, 4, BATCH + 1, 4096),
        trial(1117, 7, 3297, 16),
    ]
    print(json.dumps(dict(synthetic=True, numpy=np.__version__, checks=checks)))
    signal.alarm(0)


if __name__ == '__main__':
    main()
