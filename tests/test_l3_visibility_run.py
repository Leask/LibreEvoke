"""Synthetic end-to-end witnesses for the TRAIN identity census."""

from array import array
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from l3_isolation import order_sha
from l3_visibility import VIEWS
from l3_visibility_run import groups, records, report, scan


def artificial(tok, texts, role, verify=False):
    if not verify or len(texts) > 16:
        raise ValueError('Witness')
    return [list(map(ord, t)) for t in texts], [list(map(ord, t[:768])) for t in texts]


class Census(unittest.TestCase):
    def test_cross_role_rejected(self):
        empty = {k: ({}, {}) for k in VIEWS}
        wrong = {k: ({}, {2: 0}) for k in VIEWS}
        self.assertRaises(ValueError, groups, array('I', [0, 1, 2]), 2, wrong, empty)
        self.assertRaises(ValueError, groups, array('I', [0, 1, 2]), 2, empty, wrong)

    def test_union_order(self):
        before = array('I', [0, 1, 2, 0, 1, 2, 6])
        native, clipped = VIEWS
        q = {native: ({}, {2: 1}), clipped: ({}, {})}
        d = {native: ({}, {6: 3}), clipped: ({}, {6: 5})}
        table, counts = groups(before, 3, q, d)
        self.assertEqual(list(table), [0] * 7)
        self.assertEqual(counts['both']['query_groups'], 1)
        self.assertEqual(counts['reverse']['query_groups'], 1)
        self.assertEqual(counts[native]['query_groups'], 2)
        self.assertEqual(counts[clipped]['query_groups'], 3)
        self.assertEqual(before[-1], 6)

    @patch('l3_visibility_scan.dual', artificial)
    def test_stream_to_contrast(self):
        rows = {'q': {'1': 2, '2': 3, '3': 0}, 'r': {'4': 0, '5': 2}}
        q = ['z', 'r']
        a = 'x' * 509
        texts = [a, a + 'y', 'B', 'B', 'C']
        data = 'pid\ttext\n' + ''.join(f'{i}\t{t}\n' for i, t in enumerate(texts, 1))
        with tempfile.TemporaryDirectory() as td:
            f = Path(td).resolve() / 'artificial'
            f.write_bytes(data.encode())
            positions = {}
            keys = order_sha(list('12345'))
            pin = hashlib.sha256(data.encode()).hexdigest()

            def docs(wanted):
                return records(f, 2, 5, pin, keys, positions if wanted is None else None, wanted)

            def questions(wanted):
                return ((i, t) for i, t in enumerate(q) if wanted is None or i in wanted)

            qlinks, _ = scan(None, 'query', questions, 0, 2)
            dlinks, stats = scan(None, 'document', docs, 2, 5)
            self.assertEqual(stats['stats']['student']['raw_duplicates'], 1)
            self.assertEqual(stats['stats']['student']['duplicates'], 2)
            self.assertRaises(ValueError, list, records(f, 2, 5, pin, 'badorder'))
            self.assertRaises(ValueError, list, records(f, 2, 5, 'wrong', keys))
        table, _ = groups(array('I', [0, 1, 0, 0, 0, 1, 1]), 2, qlinks, dlinks)
        self.assertEqual(list(table), [0] * 7)
        result = report(rows, positions, dlinks, table)
        self.assertEqual(result['eligible'], dict(unequal=2, coarse=2, fine=1))
        self.assertEqual(result['effects']['fine']['native_new']['pairs'], 1)
        self.assertEqual(result['effects']['coarse']['native_new']['pairs'], 0)
        self.assertEqual(result['at_least_half_percent'], dict(coarse=False, fine=True))

    def test_precommitted_boundary(self):
        for n, meets in [(199, True), (200, True), (201, False)]:
            rows = {i: {3 * i: 0, 3 * i + 1: 2, 3 * i + 2: 3} for i in range(n)}
            positions = {i: n + i for i in range(3 * n)}
            doc = {name: ({}, {n + 1: n}) for name in VIEWS}
            data = report(rows, positions, doc, [0] * (4 * n))
            self.assertEqual(data['at_least_half_percent']['coarse'], meets)
