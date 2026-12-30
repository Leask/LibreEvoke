"""Generated parity and CPU timing only, outside the frozen readers."""

from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import signal
import sys
from time import perf_counter, process_time
import unittest

import numpy as np
import scipy
from scipy.sparse import csc_matrix

import l3_query_accum as direct
from l3_query_load_dry import CASES, N, SEED, lexicon, peak, repeated
from l3_stream import Semantic, TILE
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_heads import ALPHA, LEARNED
from l3_train_readout import blocks, project, summarize


def contraction():
    q = np.ones((2, 43))
    q[1] = np.nextafter(1., 2.)
    result = csc_matrix([[.75, 1.25], [2., 0.]]) @ q
    ref = np.multiply(.75, q[0]) + np.multiply(1.25, q[1])
    require((ref == 2.).all(), 'Host rounding')
    return dict(first=result[0, 0].hex(), reference=ref[0].hex(),
                different=int(np.sum(result[0] != ref)), ties=int(np.sum(result[0] == result[1])))


def candidate():
    lib = direct.library(os.environ['L3_ACCUM_LIB'], os.environ['L3_ACCUM_SHA'])
    return partial(direct.blocks, lib)


def matched(source):
    digest = sha256()
    counts = [0, 0]
    for a, b in zip(source(blocks), source(candidate()), strict=True):
        require(a[0] == b[0] and a[2:] == b[2:] and a[1].shape == b[1].shape
                and a[1].dtype == b[1].dtype == np.float64
                and np.array_equal(a[1].view(np.uint64), b[1].view(np.uint64)), 'Score bits')
        digest.update(a[1])
        counts[0] += a[2]
        counts[1] += a[3]
    return digest.hexdigest(), counts


def index(rows):
    ptr = np.cumsum([0] + list(map(len, rows)), dtype=np.int32)
    keys, values = zip(*(entry for row in rows for entry in row), strict=True)
    return Semantic([(0, ptr, np.array(keys), np.array(values, dtype=np.float16))],
                    len(rows), order='1' * 64)


@unittest.skipUnless(os.environ.get('L3_ACCUM_LIB'), 'Requires pinned experimental library')
class Parity(unittest.TestCase):
    def check(self, idx, ids, q, terms):
        lex, _ = lexicon(idx.n, True)
        labels = [0, idx.n - 1]

        def run(method):
            return method(idx, ids, q, lex, terms, ALPHA, lexical_order=idx.order)

        matched(run)
        scores = [summarize(run(fn), idx.n, labels, [3, 2], trace=True)
                  for fn in (blocks, candidate())]
        self.assertEqual(encode(scores[0]), encode(scores[1]))

    def test_hard_rounding_and_tie(self):
        idx = index([[(1, .75), (4, 1.25)], [(1, 2.)]])
        q = np.ones((43, 2))
        q[:, 1] = np.nextafter(1., 2.)
        self.check(idx, [1, 4], q, ())
        lex, _ = lexicon(2, False)
        score = next(candidate()(idx, [1, 4], q, lex, (), ALPHA, lexical_order=idx.order))[1]
        self.assertTrue((score[:, :-1] == 2.).all())
        self.assertTrue((score[:, -1] == 0.).all())

    def test_gaps_extremes_and_missing(self):
        idx = index([[(0, 2. ** -24), (32767, 65504.)], [(17, 1.)], [(0, 3.)]])
        for heads in (1, 2, 17, 42, 43):
            self.check(idx, [0, 17, 32767], np.full((heads, 3), 1. / 3), ('a', 'b', 'a'))
            self.check(idx, [1], np.ones((heads, 1)), ())

    def test_irregular_lists(self):
        rng = np.random.default_rng(SEED)
        for n in (7, 301, 1031):
            rows = []
            for _ in range(n):
                count = int(rng.integers(1, 18))
                keys = np.sort(rng.choice(101, count, replace=False))
                rows.append(list(zip(keys, rng.uniform(.01, 100., count), strict=True)))
            idx = index(rows)
            for heads in (1, 43):
                keys = np.sort(rng.choice(103, 64, replace=False))
                self.check(idx, keys, rng.uniform(.01, 1., (heads, 64)), ('d', 'a', 'a'))

    def test_batch_boundary(self):
        idx = repeated(4 * TILE + 7, 6, np.random.default_rng(SEED))
        self.check(idx, np.arange(64), np.full((43, 64), .1), ('c', 'b', 'c'))

    def test_bad_postings_and_shape(self):
        lex, _ = lexicon(2, False)
        for field, i, value in [('ptr', 2, 3), ('local', 0, 2), ('local', 1, 0),
                                ('impact', 0, np.nan), ('impact', 0, -1.)]:
            idx = index([[(1, .75)], [(1, 2.)]])
            t = idx.tiles[0]
            array = getattr(t, field).copy()
            array[i] = value
            idx.tiles = (t._replace(**{field: array}),)
            with self.assertRaisesRegex(ValueError, 'Invalid posting'):
                next(candidate()(idx, [1], np.ones((1, 1)), lex, (), ALPHA,
                                 lexical_order=idx.order))
        for keys in ([1, 1], [2, 1], [-1], [32768]):
            with self.assertRaisesRegex(ValueError, 'Active IDs'):
                next(candidate()(idx, keys, np.ones((1, len(keys))), lex, (), ALPHA,
                                 lexical_order=idx.order))
        with self.assertRaisesRegex(ValueError, 'Unreviewed'):
            direct.library(os.environ['L3_ACCUM_LIB'], '0' * 64)


def run_case(name):
    signal.alarm(120)
    start = perf_counter()
    fast = candidate()
    paths = dict(frozen=blocks, candidate=fast)
    overlap, busy = CASES[name]
    rng = np.random.default_rng(SEED)
    idx = repeated(N, overlap, rng)
    lex, terms = lexicon(N, busy)
    ids = np.array([N - 1, 0, 19, 37, 1, TILE + 27, TILE - 1])
    grades = np.array([1, 3, 2, 1, 0, 2, 3])
    eye = np.eye(128)[:64]
    heads = np.stack([np.diag(rng.uniform(-.25, .25, 128)) for _ in LEARNED])
    query = project(np.arange(64), np.arange(1, 65) / 64., eye, eye, heads)
    frame = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports/l3-4-load.json'
    published = json.loads(frame.read_bytes())['cases'][name]['result']['digest']

    def source(method):
        return method(idx, query.keys, query.weights, lex, terms, ALPHA, lexical_order=idx.order)

    for method in paths.values():
        next(source(method))
    raw, counts = matched(source)
    require(counts == [N * overlap, int(lex.post.nnz)], 'Visit count')
    times = []
    for i in range(3):
        pair = {}
        flip = (list(CASES).index(name) + i) % 2
        for label in list(paths)[::1 - 2 * flip]:
            wall, cpu = perf_counter(), process_time()
            rows = summarize(source(paths[label]), N, ids, grades, trace=True)
            pair[label] = dict(wall=perf_counter() - wall, cpu=process_time() - cpu)
            require(len(rows) == 45 and sha(encode(rows)) == published, 'Trace digest')
            peak()
        pair['ratio'] = pair['frozen']['wall'] / pair['candidate']['wall']
        pair['first'] = 'candidate' if flip else 'frozen'
        times.append(pair)
    elapsed = perf_counter() - start
    require(elapsed < 120 and peak() < 3 * 2 ** 30, 'Time or RSS')
    ratio = float(np.median([p['ratio'] for p in times]))
    return dict(case=name, synthetic=True, compiler_host=platform.machine(),
                numpy=np.__version__, scipy=scipy.__version__, trap=contraction(),
                seconds=elapsed, peak_bytes=peak(), library=os.environ['L3_ACCUM_SHA'],
                ledger=published, raw=raw, rows=N, columns=45, visits=counts, times=times,
                median_ratio=ratio, screen=ratio >= (.95 if name == 'low' else 1.20))


if __name__ == '__main__':
    print(json.dumps(run_case(sys.argv[1]), sort_keys=True, allow_nan=False))
