"""Negative readback controls, including well-formed but wrong edges."""

from array import array
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from l3_isolation import order_sha, write_private
from l3_isolation_verify import check_counts, corpus_ids, coverage, endpoints, read_array


class Verify(unittest.TestCase):
    def test_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            p = d / 'roots.bin'
            meta = write_private(p, array('I', [0, 1, 0]))
            doc = {'files': {'roots': meta}}
            self.assertEqual(list(read_array(d, doc, 'roots', 3)), [0, 1, 0])
            self.assertRaises(ValueError, read_array, d, doc, 'roots', 2)
            meta['sha256'] = '0' * 64
            self.assertRaises(ValueError, read_array, d, doc, 'roots', 3)

    def test_rows(self):
        rows = {'z': {'1': 2, '3': 0}, 'x': {'3': 0}}
        doc = dict(queries=2, corpus=dict(count=3), counts=dict(A=1, B=1, C=1),
                   order=dict(documents=order_sha('123'), queries=order_sha(rows)))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'tiny'
            raw = b'pid\ttext\n1\tA\n2\tB\n3\tC\n'
            with p.open('xb') as f:
                f.write(raw)
            doc['input_sha256'] = {'collection.tsv': hashlib.sha256(raw).hexdigest()}
            ids = corpus_ids(p, doc)
            self.assertEqual(ids, list('123'))
            doc['order']['documents'] = order_sha('132')
            self.assertRaises(ValueError, corpus_ids, p, doc)
        self.assertEqual(endpoints(rows, ids, [0, 0, 0, 3, 0], doc), 'ACB')
        for table in ([0, 1, 0, 3, 0], [0, 0, 0, 3, 4], [0, 0, 1, 3, 0]):
            self.assertRaises(ValueError, endpoints, rows, ids, table, doc)

    def test_diagonal(self):
        # One AA edge occurs in two joins; the AC edge occurs only once.
        records = {'full': {b: dict(pairs=n) for b, n in zip(('AB', 'AC', 'BC'), (1, 2, 0))}}
        edges = [1 << 32, 2 << 32]
        table = [0, 0, 0, 0, 4]
        args = ('AACB', 1, {'full': edges}, records)
        self.assertEqual(coverage(table, *args)['direct'], 1)
        self.assertRaises(ValueError, coverage, [0, 0, 0, 3, 4], *args)
        edges.reverse()
        self.assertRaises(ValueError, coverage, table, *args)
        edges.reverse()
        records['full']['AC']['pairs'] = 1
        self.assertRaises(ValueError, coverage, table, *args)

    def test_balance(self):
        def stage(n, merges, unions):
            sample = dict(groups=n, largest=3 - n, squares=6 - n * 2)
            return dict(all_query_groups=n, query_merges=merges, unions=unions,
                        supply=False, mass_flag=False, squares_flag=n == 1,
                        stages=dict(clean_triple=sample))
        states = dict(judged=stage(2, 0, 0), exact=stage(2, 0, 1),
                      full=stage(1, 1, 1), prefix=stage(1, 0, 0))
        args = ('ABC', [0, 0, 0, 0, 0], 2)
        check_counts(states, *args)
        for key in ('unions', 'query_merges', 'mass_flag', 'supply', 'squares_flag'):
            changed = copy.deepcopy(states)
            changed['full'][key] = int(not changed['full'][key])
            self.assertRaises(ValueError, check_counts, changed, *args)
