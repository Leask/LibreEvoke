"""Independent graph controls for the TRAIN supply audit."""

from collections import defaultdict
from itertools import combinations
import random
import unittest

from l3_supply import Links
from l3_t2_graph import analyze, compact, document_cuts, edits, giant, reversals, sizes
from l3_t2_graph_run import reconcile


def brute(adj, targets, removed):
    seen = {removed}
    largest = 0
    for q in targets:
        if q not in seen:
            pending = [q]
            component = set()
            while pending:
                v = pending.pop()
                if v not in seen:
                    seen.add(v)
                    component.add(v)
                    pending.extend(adj[v])
            largest = max(largest, len(component & targets))
    return largest


class GraphTests(unittest.TestCase):
    def test_all_vertex_cuts(self):
        rng = random.Random(123)
        for n in range(2, 20):
            for _ in range(12):
                adj = defaultdict(list)
                for i in range(n):
                    for j in range(n):
                        if j in (i, i + 1) or rng.random() < .085:
                            adj[0, i].append((1, j))
                            adj[1, j].append((0, i))
                targets = {(0, i) for i in range(n) if rng.randrange(3)}
                want = {i: brute(adj, targets, (1, i)) for i in range(n)}
                self.assertEqual(document_cuts(adj, targets, (0, rng.randrange(n))), want)

    def test_depth_and_disconnected(self):
        adj = defaultdict(list)
        for i in range(2100):
            for j in (i, i + 1):
                adj[1, i].append((0, j))
                adj[0, j].append((1, i))
        cuts = document_cuts(adj, {(0, i) for i in range(2101)}, (0, 0))
        self.assertEqual(min(cuts.values()), 1051)
        adj[0, 3000] = []
        with self.assertRaisesRegex(ValueError, 'not connected'):
            document_cuts(adj, {(0, 0)}, (0, 0))

    def test_non_target_bridge_and_grades(self):
        rows = {'a': {'x': 0}, 'b': {'y': 2}, 'c': {'x': 0, 'y': 0}, 'd': {'z': 0}}
        links = Links(rows)
        for q, row in rows.items():
            for p in row:
                links.add(q, p)
        hub = giant(rows, links, {'a', 'b', 'd'})
        self.assertEqual((hub['queries'], hub['targets'], hub['shared']), (3, 2, 2))
        self.assertEqual((hub['positive_bearing'], hub['explicit_zero_only'], hub['opposite']), (1, 1, 1))
        self.assertTrue(hub['bridges_matter'] and hub['bottleneck'])
        self.assertEqual(hub['articulating'], 2)

    def test_duplicate_pairs_and_bad_topics(self):
        rows = {'a': {'x': 0, 'y': 3}, 'b': {'x': 2, 'y': 0}, 'c': {'x': 0, 'y': 3},
                'd': {'x': 2, 'y': 3}, 'e': {'y': 2, 'x': 3}, 'f': {'x': 1, 'y': 2}}
        self.assertEqual(reversals(rows, set(), {2, 3}, {0}),
                         (dict(bipolar_pids=2, pairs=1, topics=3), {'a', 'b', 'c'}))
        self.assertEqual(reversals(rows, set(), {3}, {2})[1], {'d', 'e'})
        self.assertFalse(reversals(rows, {'b'}, {2, 3}, {0})[1])

    def test_single_flip_is_not_a_pair(self):
        rows = {'a': {'x': 0, 'y': 2}, 'b': {'x': 2, 'z': 0}}
        info, topics = reversals(rows, set(), {2, 3}, {0})
        self.assertFalse(topics)
        self.assertEqual(info, dict(bipolar_pids=1, pairs=0, topics=0))

    def test_orientation_bruteforce(self):
        rng = random.Random(33)
        for _ in range(40):
            rows = {i: {j: rng.randrange(4) for j in range(7) if rng.randrange(2)} for i in range(15)}
            for high, low in [({3, 2}, {0}), ({3}, {2})]:
                qset, pset = set(), set()
                for a, b in combinations(range(1, 15), 2):
                    for i in rows[a].keys() & rows[b].keys():
                        for j in rows[a].keys() & rows[b].keys():
                            if (rows[a][i] in high and rows[b][i] in low
                                    and rows[a][j] in low and rows[b][j] in high):
                                pset.add(tuple(sorted([i, j])))
                                qset.update([a, b])
                info, topics = reversals(rows, {0}, high, low)
                self.assertEqual((info['pairs'], topics), (len(pset), qset))

    def test_query_signatures(self):
        for word, match in [('abcdefgh', True), ('abc!def gh', True), ('abcxefgh', True),
                            ('abcdefghi', True), ('xabcdefgh', True), ('abcdefg', False),
                            ('abdcefgh', False), ('abdefghc', False), ('abcdefxx', False)]:
            links = Links([0, 1])
            words, _ = compact({0: 'abcdefgh', 1: word}, links)
            edits(words, links)
            self.assertEqual(links.find(1) == 0, match, word)
        words, joined = compact({0: '!!!', 1: '?'}, Links([0, 1]))
        self.assertEqual((words, joined), ({}, 0))

    def test_stages_and_empty_cohort(self):
        rows = {q: {q: 3} for q in 'abcd'}
        docs = {'a': ('u', 'v'), 'b': ('u', 'z'), 'c': ('y', 'z'), 'd': ('t', 's')}
        queries = dict(a='abc', b='xyz', c='中文', d='中 文')
        result = analyze(rows, docs, queries, set(rows), set(rows), set())
        vals = [s['clean_triple']['squares'] for s in result['stages'].values()]
        self.assertEqual(vals, [4, 6, 10, 10, 16, 16])
        self.assertFalse(result['reversals']['fine']['scale'])
        self.assertEqual(sizes(Links([]), set())['largest'], 0)
        wrong = dict(graph={k: dict(primary=dict(groups=1, largest=4)) for k in ['pid']})
        with self.assertRaisesRegex(ValueError, 'Prior components'):
            reconcile(wrong, result)
