"""One deterministic full-size geometry check, no experiment inputs."""

from hashlib import sha256
import json
import resource
import sys
import time

import numpy as np
from scipy.sparse import csc_matrix

from l3_graded import evaluate
from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_stream import Semantic, TILE
from l3_supply import require
from l3_train_readout import blocks, project, summarize


N = 2303643
SEED = 34011
ORDER = '0' * 64


def semantic(rng):
    # Reuse the same immutable tile references to stress tie boundaries.
    # Memory and time here are not an index size or latency measurement.
    def shard(n):
        first = (np.arange(n, dtype=np.int32) * 37) % 30000
        k = first[:, None] + np.arange(192, dtype=np.int32)
        k[::2, 0] = 0
        k[::6, 1] = 1
        w = rng.integers(1, 50, size=k.shape, dtype=np.int32).astype(np.float16) / 64
        return 0, np.arange(n + 1, dtype=np.int32) * 192, k.ravel(), w.ravel()

    reps, tail = divmod(N, TILE)
    base = Semantic([shard(TILE)], TILE, order=ORDER)
    last = Semantic([shard(tail)], tail, order=ORDER)
    base.tiles = base.tiles * reps + last.tiles
    base.n = N
    return base


def lexical():
    terms = ['a', 'b', 'c', 'd']
    rows = [np.arange(0, N, i, dtype=np.int32) for i in (3, 5, 17, 333)]
    ptr = np.cumsum([0] + [len(x) for x in rows], dtype=np.int32)
    pos = np.concatenate(rows)
    tf = 1 + pos % 4
    post = csc_matrix((tf, pos, ptr), shape=(N, len(terms)))
    sizes = np.asarray(post.sum(axis=1)).ravel().astype(np.int32)
    return Lexical(post, sizes, np.asarray([key(t) for t in terms], dtype='V32')), terms


def check():
    started = time.monotonic()
    rng = np.random.default_rng(SEED)
    index = semantic(rng)
    lex, terms = lexical()
    eyes = np.eye(128)[:64]
    heads = np.stack([np.diag(rng.uniform(-.25, .25, 128)) for _ in range(42)])
    q = project(np.arange(64), np.arange(1, 65) / 64., eyes, eyes, heads)
    alpha = .005
    ids = np.array([N - 1, 0, TILE * 4, 19, 37, 1, TILE + 27])
    grades = np.array([1, 3, 2, 1, 0, 2, 3])
    shared = time.monotonic()
    probe = {j: sha256() for j in (0, 1, 42, 43, 44)}

    def stream():
        for item in blocks(index, q.keys, q.weights, lex, terms, alpha, lexical_order=ORDER):
            for j, digest in probe.items():
                digest.update(item[1][:, j].tobytes())
            yield item

    results = summarize(stream(), N, ids, grades)
    elapsed = time.monotonic() - shared
    require(len(results) == 45, 'Head count')
    for j, digest in probe.items():
        if j == 44:
            scores, work = lex.score(terms, 1.)
            sem = 0
        elif j == 43:
            scores, sem, work = index.score(q.keys, q.weights[0])
        else:
            scores, sem, work = index.hybrid(
                q.keys, q.weights[j], lex, terms, alpha, lexical_order=ORDER)
        require(sha256(scores.tobytes()).digest() == digest.digest(), 'Score mismatch')
        expected = evaluate([(0, scores)], N, ids, grades, sparse=True)
        row = results[j]
        require(all(row[k] == val for k, val in expected.items())
                and row['semantic_visits'] == sem and row['lexical_visits'] == work,
                'Readout mismatch')
    duration = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    require(duration < 120 and rss < 3 * 2 ** 30, 'Synthetic budget')
    return dict(synthetic=True, seed=SEED, positions=N, systems=len(results),
                tiles=len(index.tiles), shared_wall=elapsed, total_wall=duration,
                peak_bytes=rss, platform=sys.platform, numpy=np.__version__,
                semantic_visits=results[0]['semantic_visits'],
                lexical_visits=results[0]['lexical_visits'],
                semantic_eligible=results[-2]['eligible'],
                hybrid_eligible=results[0]['eligible'],
                hashes={j: d.hexdigest() for j, d in probe.items()})


if __name__ == '__main__':
    print(json.dumps(check(), sort_keys=True))
