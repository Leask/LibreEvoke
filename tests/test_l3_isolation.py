"""Synthetic coverage, replay and storage checks; no source data required."""

from array import array
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

from l3_isolation import (
    BLOCKS, Components, Edges, aliases, attachment, blocks, indexed, load_roots,
    order_sha, readout, subset, write_private,
)
from l3_isolation_run import COUNTERS, replay
from l3_supply import Links


def pair(i, j):
    return max(i, j) << 32 | min(i, j)


class Coverage(unittest.TestCase):
    def test_order(self):
        self.assertNotEqual(order_sha(['1', '23']), order_sha(['12', '3']))
        self.assertNotEqual(order_sha(['1', '2']), order_sha(['2', '1']))
        self.assertRaises(ValueError, order_sha, ['a\0b'])
        self.assertEqual(blocks('abcdefgh', 'abefh'), 'ABCCABCA')
        self.assertEqual(list(subset('CABACB', 'AC', 1)), [0, 1])
        self.assertRaises(ValueError, subset, 'CABACB', 'AB', 3)
        self.assertRaises(ValueError, blocks, 'abc', 'ad')

    def test_exact(self):
        docs = {'a': (1, 4), 'b': (1, 4), 'c': (1, 4), 'd': (2, 4)}
        edges = aliases(docs, 'CCAC')
        self.assertEqual(set(edges), {pair(0, 2), pair(1, 2), pair(2, 3)})
        roots = [0] * 5
        self.assertEqual(attachment(roots, 1, 'CCAC', [edges])['direct'], 3)
        self.assertRaises(ValueError, aliases, {'a': (1, None)}, 'A')

    def test_loss(self):
        edges = Edges('AACB')
        edges.insert('AB', [pair(1, 0)])
        self.assertRaises(ValueError, edges.insert, 'AC', [])
        edges = Edges('AACB')
        edges.insert('AB', [])
        self.assertRaises(ValueError, edges.insert, 'AB', [])
        self.assertRaises(ValueError, edges.finish)
        for key in [pair(0, 1), pair(0, 0), pair(1, 8)]:
            self.assertRaises(ValueError, Edges('ABC').insert, 'AC', [key])

    def test_pin(self):
        counters = dict.fromkeys(COUNTERS, 1)
        replay(counters, counters)
        for key in counters:
            self.assertRaises(ValueError, replay, counters, {**counters, key: 0})

    def test_enumeration(self):
        rng = random.Random(71)
        for n in range(33):
            for _ in range(4):
                labels = ''.join(rng.choices('ABC', k=n))
                expected = {pair(i, j) for i in range(n) for j in range(i) if rng.randrange(3) == 1}
                edges = Edges(labels)
                for block in rng.sample(BLOCKS, 3):
                    idx = list(subset(labels, block))
                    rng.shuffle(idx)
                    matches = [pair(i, j) for i in idx for j in idx if i > j and pair(i, j) in expected]
                    edges.insert(block, matches)
                self.assertEqual(list(edges.finish()), sorted(expected))

    def test_bridge(self):
        rows = {'2': {'a': 2}, '1': {'b': 3}}
        pids, labels = 'acdbet', 'ACCBCC'
        graph = Components(rows, pids, {'a': '2', 'b': '1'}, Links(rows))
        groups = indexed(rows, {'primary': rows})
        self.assertEqual(readout(graph, groups)['all_query_groups'], 2)
        path = [pair(i, i + 1) for i in range(3)] + [pair(1, 4)]
        self.assertEqual(graph.join(path), 4)
        roots = graph.roots()
        graph.verify(rows, pids, roots)
        self.assertEqual(list(roots), [0] * 7 + [7])
        self.assertEqual(attachment(roots, 2, labels, [path]),
                         dict(direct=2, indirect=1, total=3, no_query=1))
        self.assertEqual(readout(graph, groups)['all_query_groups'], 1)
        self.assertRaises(ValueError, attachment, roots, 2, labels, [[pair(4, 5)]])
        self.assertRaises(ValueError, graph.join, [pair(5, 6)])

    def test_random_graph(self):
        rng = random.Random(442)
        for size in range(1, 31):
            rows = {i: {i: 0} for i in range(size)}
            pids = list(range(size * 3))
            graph = Components(rows, pids, {i: i for i in rows}, Links(rows))
            adj = {i: set() for i in range(size * 4)}
            for i in rows:
                adj[i].add(i + size)
                adj[i + size].add(i)
            for _ in range(size * 3):
                i, j = rng.sample(pids, 2)
                adj[size + i].add(size + j)
                adj[size + j].add(size + i)
                graph.join([pair(i, j)])
            expected = {}
            for start in adj:
                if start in expected:
                    continue
                waiting = [start]
                while waiting:
                    u = waiting.pop()
                    if u not in expected:
                        expected[u] = start
                        waiting.extend(adj[u])
            self.assertEqual(list(graph.roots()), [expected[i] for i in adj])

    def test_file(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp).resolve() / 'roots.bin'
            data = array('I', [0, 0, 2, 2])
            meta = write_private(p, data)
            self.assertEqual(load_roots(p, meta, 4), data)
            self.assertRaises(FileExistsError, write_private, p, data)
            self.assertRaises(ValueError, load_roots, p, meta, 5)
            for k in ['sha256', 'size', 'entries']:
                self.assertRaises(ValueError, load_roots, p, {**meta, k: 0}, 4)
            for i, seq in enumerate(([1, 1], [0, 0, 1])):
                other = p.with_name(str(i))
                bad = write_private(other, array('I', seq))
                self.assertEqual(hashlib.sha256(other.read_bytes()).hexdigest(), bad['sha256'])
                self.assertRaises(ValueError, load_roots, other, bad, len(seq))
