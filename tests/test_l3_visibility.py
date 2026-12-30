"""Exact student input controls on artificial strings, rows and graphs."""

from array import array
from collections import Counter
from itertools import combinations
from random import Random
import unittest

from l3_visibility import CONTENT, Identity, ROLES, dual, merge, payload, recheck, relations


class Tokenizer:
    def __init__(self):
        self.backend_tokenizer = self
        self.calls = []
        self.limit = self.pad = True

    def no_truncation(self):
        self.limit = False

    def no_padding(self):
        self.pad = False

    def encode_batch(self, texts, add_special_tokens):
        if self.limit or self.pad or add_special_tokens:
            raise ValueError('Settings')
        self.calls.append(texts)
        return [type('Row', (), {'ids': list(map(ord, s))}) for s in texts]


class Visibility(unittest.TestCase):
    def test_views(self):
        tok = Tokenizer()
        a, b = dual(tok, ['中' * 768 + '文', 'a', ''], 'query')
        self.assertEqual(list(map(len, a)), [769, 1, 0])
        self.assertEqual(list(map(len, b)), [768, 1, 0])
        self.assertEqual(tok.calls[1], ['中' * 768])
        self.assertEqual(a[1:], b[1:])

    def test_role_and_limits(self):
        for role, marker in ROLES.items():
            for n in (0, 508, 509, 510, 2031):
                ids = [4] * n
                value = array('I')
                value.frombytes(payload(ids, role))
                self.assertEqual(list(value), [2, marker] + ids[:509] + [1])
        self.assertNotEqual(payload([], 'query'), payload([], 'document'))
        prefix = [2] * CONTENT
        self.assertEqual(payload(prefix + [9], 'query'), payload(prefix, 'query'))

    def test_identity(self):
        t = Identity()
        for i, x in enumerate([[], [7] * 509, [7] * 511, [7] * 510]):
            t.add(i, payload(x, 'document'), len(x))
        self.assertRaises(ValueError, t.add, 2, b'something else', 5)
        self.assertEqual(t.same, {2: 1, 3: 1})
        self.assertEqual(t.finish(), dict(records=4, truncated=2, raw_tokens=1530,
                                         lost_tokens=3, empty_content=1, duplicates=2))
        self.assertFalse(t.first)

    def test_nontrivial_replay(self):
        same = {2: 1, 3: 1}
        records = [(1, b'x'), (2, b'x'), (3, b'x')]
        recheck({}, [])
        recheck(same, records)
        for broken in (records[1:], records[:-1], records + records, records[:-1] + [(3, b'y')]):
            self.assertRaises(ValueError, recheck, same, broken)

    def test_keep_old_edges(self):
        roots = array('I', [0, 1, 0, 3, 1, 0, 6])
        self.assertEqual(merge(roots, {3: 2, 4: 2, 5: 2}), 2)
        self.assertEqual(list(roots), [0] * 6 + [6])
        self.assertEqual(merge(roots, {3: 2, 4: 2, 5: 2}), 0)
        self.assertRaises(ValueError, merge, roots, {3: 2, 4: 3})

    def test_direct_not_transitive(self):
        rows = {'q': {'d1': 0, 'd2': 2, 'd3': 3}, 'r': {'d1': 3, 'd2': 2}}
        pos = {'d1': 2, 'd2': 3, 'd3': 4}
        roots = [0] * 5
        res = relations(rows, pos, {3: 2}, roots)
        self.assertEqual(res['unequal'], dict(components=1, affected_queries=2, pairs=4, equal_inputs=2))
        self.assertEqual(res['fine']['equal_inputs'], 1)
        self.assertEqual(res['coarse']['equal_inputs'], 1)
        self.assertEqual(relations(rows, pos, {}, roots)['unequal']['equal_inputs'], 0)
        self.assertRaises(ValueError, relations, rows, pos, {3: 1}, roots)

    def test_exhaustive_pairs(self):
        rng = Random(713)
        for _ in range(100):
            n = rng.randint(2, 14)
            rows = {0: {i: rng.randrange(4) for i in range(n)}}
            key = [rng.randrange(4) for i in range(n)]
            same = {i + 1: key.index(v) + 1 for i, v in enumerate(key) if key.index(v) < i}
            got = relations(rows, {i: i + 1 for i in range(n)}, same, [0] * (n + 1))
            expected = Counter()
            for i, j in combinations(range(n), 2):
                lo, hi = sorted((rows[0][i], rows[0][j]))
                for k, ok in [('unequal', lo != hi), ('coarse', lo == 0 and hi >= 2), ('fine', (lo, hi) == (2, 3))]:
                    if ok:
                        expected[k, 'pairs'] += 1
                        expected[k, 'equal_inputs'] += int(key[i] == key[j])
            for k, result in got.items():
                for field in ('pairs', 'equal_inputs'):
                    self.assertEqual(result[field], expected[k, field])
                self.assertEqual(result['affected_queries'], int(expected[k, 'equal_inputs'] > 0))
