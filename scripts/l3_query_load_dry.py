"""Synthetic resource check of the frozen readers, one case per process."""

from hashlib import sha256
import json
import signal
import sys
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix

import l3_dense_readout as dense
from l3_dense_screen import BETA, ORDER, peak
from l3_graded import evaluate
from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_query_load import WIDTH, geometry, postings
from l3_signed_dry import fixture
from l3_stream import Semantic, TILE
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_dry import N
from l3_train_heads import ALPHA, LEARNED
from l3_train_readout import blocks, project, summarize


SEED = 34073
SIZES = (1249, 2048)
SLOTS = 2301297
CASES = {'low': (1, False), 'medium': (6, False), 'lexical': (6, True), 'high': (18, True)}


def lexicon(n, busy):
    steps = (1, 2, 4, 16) if busy else (3, 5, 17, 333)
    terms = tuple('abcd')
    lengths = np.zeros(n, dtype='<i4')
    ids = [np.arange(0, n, step, dtype='<i4') for step in steps]
    for row in ids:
        lengths[row] += 1 + row % 4
    ptr = np.cumsum([0] + list(map(len, ids)), dtype='<i4')
    indices = np.concatenate(ids)
    post = csc_matrix((1 + indices % 4, indices, ptr), shape=(n, len(terms)))
    keys = np.asarray([key(t) for t in terms], dtype='V32')
    return Lexical(post, lengths, keys), terms


def repeated(n, overlap, rng):
    """Exactly D192. Reuse backing tiles; not a measure of index RSS."""
    def part(size):
        ids = np.arange(size, dtype='<i4')[:, None]
        keys = (ids * 37 + np.arange(192, dtype='<i4')) % 30000 + 64
        keys[:, :overlap] = (ids * 37 + np.arange(overlap)) % 64
        keys.sort(axis=1)
        values = rng.integers(1, 65, size=keys.shape, dtype='<i4').astype('<f2') / 64
        ptr = np.arange(size + 1, dtype='<i4') * 192
        return Semantic([(0, ptr, keys.ravel(), values.ravel())], size, order=ORDER)

    count, tail = divmod(n, TILE)
    require(count > 0 and 1 <= overlap <= 64, 'Geometry')
    idx = part(TILE)
    idx.tiles = idx.tiles * count + (part(tail).tiles if tail else ())
    idx.n = n
    return idx


def sparse(case, n=N, repetitions=3):
    overlap, busy = CASES[case]
    rng = np.random.default_rng(SEED)
    idx = repeated(n, overlap, rng)
    lex, terms = lexicon(n, busy)
    ids = np.array([n - 1, 0, 19, 37, 1, TILE + 27, TILE - 1])
    grades = np.array([1, 3, 2, 1, 0, 2, 3])
    eye = np.eye(128)[:64]
    heads = np.stack([np.diag(rng.uniform(-.25, .25, 128)) for _ in LEARNED])
    query = project(np.arange(64), np.arange(1, 65) / 64., eye, eye, heads)
    sem, word = n * overlap, lex.post.nnz
    require(int(idx.frequencies()[query.keys].sum()) == sem, 'Semantic visits')

    def source():
        return blocks(idx, query.keys, query.weights, lex, terms, ALPHA, lexical_order=ORDER)

    next(source())
    times = []
    for _ in range(repetitions):
        elapsed = 0.

        def measured():
            nonlocal elapsed
            it = source()
            while True:
                start = perf_counter()
                item = next(it, None)
                elapsed += perf_counter() - start
                if item is None:
                    return
                yield item

        start, cpu = perf_counter(), process_time()
        rows = summarize(measured(), n, ids, grades, trace=True)
        times.append(dict(wall=perf_counter() - start, cpu=process_time() - cpu,
                          accumulate=elapsed))
        peak()
        pin = sha(encode(rows))
        if len(times) == 1:
            reference = pin
        require(pin == reference and len(rows) == 45, 'Sparse parity')
        for j, row in enumerate(rows):
            require(row['semantic_visits'] == (0 if j == 44 else sem)
                    and row['lexical_visits'] == (0 if j == 43 else word), 'Work parity')

    checks = {j: sha256() for j in (0, 1, 42, 43, 44)}
    for _, values, _, _ in source():
        for j, digest in checks.items():
            digest.update(values[:, j].tobytes())
    for j, digest in checks.items():
        if j == 44:
            scores, _ = lex.score(terms, 1.)
        elif j == 43:
            scores = idx.score(query.keys, query.weights[0]).scores
        else:
            scores = idx.hybrid(query.keys, query.weights[j], lex, terms,
                                ALPHA, lexical_order=ORDER).scores
        require(sha(scores) == digest.hexdigest(), 'Independent scores')
        expected = evaluate([(0, scores)], n, ids, grades, sparse=True)
        require(all(rows[j][k] == v for k, v in expected.items()), 'Sparse metrics')
    return dict(work=postings(sem, word), rows=n, digest=reference, checked=list(checks),
                overlap=overlap, busy=busy, times=times)


def signed_fixture(slots, aliases, sizes):
    ref, docs, _, study, roles = fixture(slots, aliases, WIDTH, sizes)
    rng = np.random.default_rng(SEED)
    lex, terms = lexicon(slots + aliases, False)
    headers = []
    for name, origin, q in roles:
        vectors = rng.integers(0, 2, size=q.vectors.shape, dtype=np.int8).astype('<f4')
        vectors *= 2.
        vectors -= 1.
        vectors /= 64.
        headers.append((name, origin, dense.Queries(q.topics, vectors, sha(vectors),
                                                   (terms,) * len(vectors))))
    return ref, docs, study, lex, headers


def _verify_signed(ref, docs, study, lex, headers, outputs):
    """Integer sign agreement, independent full sorting and explicit cutoff ties."""
    for group, (_, _, queries), run in zip(study[1:], headers, outputs, strict=True):
        require(len(run) == len(group.topics), 'Role count')
        for i, (topic, results) in enumerate(run):
            require(topic == group.topics[i] and tuple(results) == dense.SYSTEMS, 'Signed row')
            for name, row in results.items():
                require(row['eligible'] == len(ref.slot)
                        and row['lexical_visits'] == (0 if name == 'dense' else lex.post.nnz),
                        'Signed accounting')
            if i not in (0, len(run) - 1):
                continue
            agreements = np.count_nonzero(docs == queries.vectors[i], axis=1)
            dot = (2 * agreements[ref.slot] - WIDTH) / WIDTH
            bm25 = lex.score(queries.terms[i], 1.).scores
            ids, grades = group.rows[i]
            for name, scores in zip(dense.SYSTEMS, (dot, dot + BETA * bm25), strict=True):
                expected = evaluate([(0, scores)], len(scores), ids, grades, sparse=False)
                actual = results[name]
                require(all(actual[k] == v for k, v in expected.items()), 'Signed metrics')
                ranked = np.sort(scores)[::-1]
                for k, tie in actual['ties'].items():
                    value = ranked[int(k) - 1]
                    require(tie == (int((ranked == value).sum()),
                                    int(k) - int((ranked > value).sum())), 'Signed ties')


def signed(slots=2 * dense.TILE + SLOTS % dense.TILE, aliases=N - SLOTS, sizes=SIZES):
    ref, docs, study, lex, headers = signed_fixture(slots, aliases, sizes)
    geom = geometry(len(ref.slot), slots, sizes)
    require(len(dense.recurring(ref)) == aliases, 'Late aliases')
    original, checked = dense._dot_groups, dense.check_vectors
    times = []
    eof = False
    validated = 0.

    def source():
        nonlocal eof
        for a in range(0, slots, dense.BLOCK):
            yield a, docs[a:a + dense.BLOCK]
        eof = True

    def validation(*args):
        nonlocal validated
        start = perf_counter()
        checked(*args)
        validated += perf_counter() - start

    def measured(*args):
        it = original(*args)
        for _ in range(geom['tiles']):
            peak()
            wall, cpu, before = perf_counter(), process_time(), validated
            scoring = ranking = count = 0
            for role, size in enumerate(sizes):
                for a in range(0, size, dense.BATCH):
                    start = perf_counter()
                    g, left, pos, scores = item = next(it)
                    scoring += perf_counter() - start
                    require((g, pos) == (role, a) and len(scores) == min(size - a, dense.BATCH)
                            and left == len(times) * dense.TILE, 'Batch alignment')
                    count += scores.size
                    start = perf_counter()
                    yield item
                    ranking += perf_counter() - start
            times.append(dict(wall=perf_counter() - wall, cpu=process_time() - cpu,
                              scored=count, dot_and_layout=scoring, signed_frontiers=ranking,
                              validation_in_dot=validated - before))
        require(next(it, None) is None and eof, 'Source completion')

    start = perf_counter()
    with patch.object(dense, '_dot_groups', measured), patch.object(dense, 'check_vectors', validation):
        outputs = dense.score_roles(ref, source(), study, *headers, lex,
                                    study_pin=study.digest(), lexical_order=ORDER, beta=BETA)
    elapsed = perf_counter() - start
    require(sum(t['scored'] for t in times) * 2 == geom['signed_positions'], 'Signed coverage')
    _verify_signed(ref, docs, study, lex, headers, outputs)
    return dict(geometry=geom, aliases=aliases, lexical=lex.post.nnz * sum(sizes),
                checked_topics=4, digest=sha(encode(outputs)), readout=elapsed, times=times)


def rehearsal(name):
    signal.alarm(120)
    start = perf_counter()
    result = signed() if name == 'signed' else sparse(name)
    elapsed = perf_counter() - start
    require(elapsed < 120, 'Time limit')
    return dict(synthetic=True, seed=SEED, case=name, result=result, elapsed=elapsed,
                rss_bytes=peak(), platform=sys.platform, numpy=np.__version__)


if __name__ == '__main__':
    print(json.dumps(rehearsal(sys.argv[1]), sort_keys=True))
