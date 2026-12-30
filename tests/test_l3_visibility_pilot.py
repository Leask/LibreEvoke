"""Controls for the isolation replay and the TRAIN input preflight."""

from array import array
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

from l3_isolation import order_sha
from l3_isolation_replay import Forest, query_edges, reconstruct
from l3_supply_run import save
from l3_visibility_pilot import documents, indices, measure, receipt, selected, topics


class Replay(unittest.TestCase):
    def test_same_histogram_wrong_membership(self):
        queries = dict(a='ab-c', b='a-bc', c='xy-z', d='x-yz')
        rows = {q: {'d' + q: 0} for q in queries}
        ids = ['da', 'db', 'dc', 'dd']
        cohorts = {'all': set(range(4))}
        qedges, counts = query_edges(queries, rows)
        self.assertEqual(counts, dict(grams=0, compact=2, edit=0))
        files = dict(exact=[], full=[], prefix=[])
        s = dict(groups=2, largest=2, second=2, singles=0, squares=8)
        states = dict.fromkeys(['judged', *files], dict(stages=dict(all=s), unions=0, all_query_groups=2))
        args = rows, ids, 'ABAB', cohorts, qedges, files, states
        self.assertEqual(reconstruct(*args, [0, 0, 2, 2] * 2), dict(checked=8, mismatches=0))
        for wrong in ([0, 1, 0, 1], [0, 0, 0, 3]):
            with self.assertRaisesRegex(ValueError, 'Assignment mismatch'):
                reconstruct(*args, wrong * 2)

    def test_background_bridge(self):
        rows = {'q': {'x': 3}, 'r': {'y': 2}}
        files = dict(exact=[2 << 32], full=[(2 << 32) | 1], prefix=[(2 << 32) | 1])
        states = {k: dict(stages={}, all_query_groups=n, unions=u) for k, n, u in
                  [('judged', 2, 0), ('exact', 2, 1), ('full', 1, 1), ('prefix', 1, 0)]}
        args = rows, ['x', 'y', 'z'], 'ABC', {}, [], files
        self.assertEqual(reconstruct(*args, states, [0] * 5)['checked'], 5)
        bad = deepcopy(states)
        bad['full']['unions'] = 0
        self.assertRaises(ValueError, reconstruct, *args, bad, [0] * 5)

    def test_query_only(self):
        queries = {'a': '12345678', 'b': '12345679', 'c': '123456790', 'd': '12345679-'}
        edges, counts = query_edges(queries, dict.fromkeys(reversed(queries)))
        self.assertEqual(len(edges), 3)
        self.assertEqual(counts['edit'], 2)
        self.assertEqual(counts['compact'], 1)
        self.assertRaises(ValueError, query_edges, queries, {})

    def test_equivalence_to_exhaustive(self):
        rng = Random(367)
        for n in range(1, 42):
            for _ in range(5):
                g = Forest(n)
                a = list(range(n))
                for _ in range(rng.randrange(2 * n)):
                    i, j = rng.randrange(n), rng.randrange(n)
                    self.assertEqual(g.link(i, j), a[i] != a[j])
                    low, high = sorted((a[i], a[j]))
                    a = [low if k == high else k for k in a]
                self.assertEqual(g.compare(array('I', a)), dict(checked=n, mismatches=0))


class Pilot(unittest.TestCase):
    def test_prelocked_ordinals(self):
        self.assertEqual(indices(17, 4), [2, 6, 10, 14])
        self.assertEqual(indices(4, 4), list(range(4)))
        self.assertRaises(ValueError, indices, 12, 32)
        for total in (258042, 2303643):
            self.assertEqual(len(selected(total)), 4384)

    def test_raw_qrel_order(self):
        rows = {'2': {}, '1': {}}
        lines = ['qid\ttext', '1\t  Foo  Bar ', '2\t CAt']
        self.assertEqual(topics(lines, rows, order_sha(rows), {0, 1}), {0: 'CAt', 1: 'Foo  Bar'})
        self.assertRaises(ValueError, topics, lines, rows, order_sha(reversed(rows)), {1})
        self.assertRaises(ValueError, topics, lines + ['1\tFoo'], rows, order_sha(rows), {0})

    def test_raw_doc_delimiters(self):
        b = b'pid\ttext\n5\t  X\t y \r\n10\tanother\n'
        order = order_sha(['5', '10'])
        pin = hashlib.sha256(b).hexdigest()
        self.assertEqual(documents(BytesIO(b), 2, order, pin, {0}), {0: 'X\t y'})
        self.assertRaises(ValueError, documents, BytesIO(b), 2, order, 'wrong', {0})
        self.assertRaises(ValueError, documents, BytesIO(b), 2, 'wrong', pin, {0})
        self.assertRaises(ValueError, documents, BytesIO(b), 2, order, pin, {2})

    def test_views_and_verification(self):
        def fake(tok, texts, role, verify=False):
            self.assertTrue(verify)
            self.assertLessEqual(len(texts), 16)
            self.assertEqual(role, 'document')
            return [[0] * n for n in texts], [[0] * 508 for n in texts]

        with patch('l3_visibility_pilot.dual', fake):
            result = measure(None, 'document', [508, 509, 510] * 9)
        self.assertEqual(result['changed'], 18)
        self.assertEqual(result['views']['student']['lost_tokens'], 9)
        self.assertEqual(result['views']['student']['rows'], 27)
        self.assertEqual(result['views']['chars_then_student']['truncated'], 0)

    def test_receipt_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            save(root / 'lock.json', {'run': 'h'})
            pin = save(root / 'receipt.json', dict(run='h', ok=True))
            save(root / 'done.json', dict(sha256=pin))
            self.assertTrue(receipt(root, pin)['ok'])
            self.assertRaises(ValueError, receipt, root, 'other')
            (root / 'lock.json').write_text(json.dumps(dict(run='other')))
            self.assertRaises(ValueError, receipt, root, pin)
