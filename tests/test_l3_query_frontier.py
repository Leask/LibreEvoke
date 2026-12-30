"""Generated prefix oracles and paired offline timings. Never reads real data."""

from functools import partial
import json
import os
from pathlib import Path
import signal
import sys
from time import perf_counter, process_time
import unittest

import numpy as np

import l3_query_frontier as compact
from l3_query_load_dry import CASES, N, SEED, lexicon, peak, repeated
from l3_stream import TILE
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_heads import ALPHA, LEARNED
from l3_train_readout import project, summarize


ORDERS = ('increasing', 'decreasing', 'shuffled', 'equal')


def library():
    return compact.library(os.environ['L3_FRONTIER_LIB'], os.environ['L3_FRONTIER_SHA'])


@unittest.skipUnless(os.environ.get('L3_FRONTIER_LIB'), 'Requires pinned experimental library')
class Threshold(unittest.TestCase):
    def setUp(self):
        self.kernel = library()

    def compare_prefixes(self, values, capacity, lengths):
        state = compact.Frontier(self.kernel, values.shape[1], capacity)
        at = 0
        for length in lengths:
            end = at + length
            state.ingest(values[at:end])
            for j, (head, spill) in enumerate(state.heads):
                col = values[:end, j]
                live = np.sort(col[col > 0])
                self.assertEqual(state.eligible[j], len(live))
                np.testing.assert_array_equal(np.sort(head), live[-capacity:])
                if len(head) == capacity:
                    self.assertEqual(head[0], live[-capacity])
                    self.assertEqual(spill, np.count_nonzero(live[:-capacity] == head[0]))
                else:
                    self.assertEqual(spill, 0)
            at = end
        self.assertEqual(at, len(values))

    def test_threshold_ties(self):
        row = np.repeat([0., 1., np.nextafter(1., 2.), 2., 3.], [3, 8, 5, 11, 1])
        other = np.repeat([-0., np.nextafter(0., 1.)], [7, 21])
        values = np.stack((row, other, row[::-1], np.zeros_like(row))).T
        for k in (1, 4, 7, 28):
            self.compare_prefixes(values, k, (3, 4, 5, 3, 1, 5, 7))

    def test_random_partitions(self):
        rng = np.random.default_rng(SEED)
        for width in (3, 5, 45):
            values = rng.integers(0, 11, (3278, width)).astype(float)
            for k in (25, 1000):
                self.compare_prefixes(values, k, (1, 900, 99, 23, 53, 1, 700, 1501))

    def test_large_trace_and_judged_miss(self):
        rng = np.random.default_rng(SEED)
        data = rng.integers(0, 4, (3600, 3)).astype(float)
        data[:4] = 0.
        ids = np.arange(1100)[::-1]
        grades = ids % 4
        for trace in (True, False):
            for scores in (data, data * 0.):
                stream = [(i, scores[i:i + 360], 7, 4) for i in range(0, 3600, 360)]
                args = (stream, len(scores), ids, grades)
                expected = summarize(*args, trace=trace)
                actual = compact.summarize(self.kernel, *args, trace=trace)
                self.assertEqual(encode(actual), encode(expected))

    def test_bad_scores_and_stream(self):
        with self.assertRaisesRegex(ValueError, 'Unreviewed'):
            compact.library(os.environ['L3_FRONTIER_LIB'], '0' * 64)
        for x in (np.nan, np.inf, -np.inf, -1.):
            data = np.ones((3000, 3))
            data[-1, -1] = x
            with self.assertRaisesRegex(ValueError, 'Invalid sparse score'):
                self.compare_prefixes(data, 10, (2000, 1000))
        one = np.ones((1, 3))
        for bad in ([], [(1, one, 0, 0)], [(0, one, 0, 0)],
                    [(0, one, 0, 0), (1, np.ones((1, 4)), 0, 0)],
                    [(0, np.ones((2, 3), np.float32), 0, 0)],
                    [(0, np.array([[1., 0., 1., 1.]] * 2), 0, 0)]):
            with self.assertRaises(ValueError):
                compact.summarize(self.kernel, bad, 2, [0], [3])


def workload(name):
    rng = np.random.default_rng(SEED)
    if name in ORDERS:
        n = 16 * TILE
        x = np.arange(1, n + 1, dtype=float)
        if name == 'decreasing':
            x = x[::-1]
        elif name == 'shuffled':
            rng.shuffle(x)
        elif name == 'equal':
            x.fill(1.)
        data = np.repeat(x[:, None], 45, axis=1)
        source = [(i, data[i:i + 4 * TILE], 0, 0) for i in range(0, n, 4 * TILE)]
        return n, lambda: iter(source), None

    from test_l3_query_accum import candidate

    fast = candidate()
    overlap, busy = CASES[name]
    idx = repeated(N, overlap, rng)
    lex, terms = lexicon(N, busy)
    eye = np.eye(128)[:64]
    heads = np.stack([np.diag(rng.uniform(-.25, .25, 128)) for _ in LEARNED])
    query = project(np.arange(64), np.arange(1, 65) / 64., eye, eye, heads)
    frame = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports/l3-4-load.json'
    pin = json.loads(frame.read_bytes())['cases'][name]['result']['digest']

    def source():
        return fast(idx, query.keys, query.weights, lex, terms, ALPHA, lexical_order=idx.order)

    return N, source, pin


def measure(name):
    signal.alarm(120)
    start = perf_counter()
    methods = dict(reference=summarize, compact=partial(compact.summarize, library()))
    n, source, pin = workload(name)
    ids = np.array([n - 1, 0, 19, 37, 1, TILE + 27, TILE - 1])
    grades = np.array([1, 3, 2, 1, 0, 2, 3])
    for method in methods.values():
        first = next(source())
        method([first], len(first[1]), ids[1:], grades[1:], trace=True)
    times = []
    previous = None
    for i in range(3):
        flip = ((*CASES, *ORDERS).index(name) + i) % 2
        pair = {}
        for key in list(methods)[::1 - 2 * flip]:
            produced = 0.

            def stream():
                nonlocal produced
                feed = source()
                while True:
                    tick = perf_counter()
                    item = next(feed, None)
                    produced += perf_counter() - tick
                    if item is None:
                        return
                    yield item

            stats = {}
            kwargs = {'audit': stats} if key == 'compact' else {}
            wall, cpu = perf_counter(), process_time()
            rows = methods[key](stream(), n, ids, grades, trace=True, **kwargs)
            pair[key] = dict(wall=perf_counter() - wall, cpu=process_time() - cpu,
                             producer=produced)
            digest = sha(encode(rows))
            if pin is None:
                pin = digest
            require(len(rows) == 45 and digest == pin, 'Trace mismatch')
            if stats:
                require(stats['positive'] == sum(row['eligible'] for row in rows)
                        and stats['submitted'] + stats['equal'] <= stats['positive']
                        and previous in (None, stats), 'Accounting')
                previous = stats
        pair['ratio'] = pair['reference']['wall'] / pair['compact']['wall']
        pair['first'] = 'compact' if flip else 'reference'
        times.append(pair)
    elapsed = perf_counter() - start
    require(elapsed < 120 and peak() < 3 * 2 ** 30, 'Time or RSS')
    ratio = float(np.median([p['ratio'] for p in times]))
    return dict(case=name, rows=n, columns=45, digest=pin, seconds=elapsed,
                peak_bytes=peak(), times=times, counts=previous, median_ratio=ratio,
                screen=ratio >= (.90 if name in ORDERS else 1.10))


if __name__ == '__main__':
    print(json.dumps(measure(sys.argv[1]), sort_keys=True, allow_nan=False))
