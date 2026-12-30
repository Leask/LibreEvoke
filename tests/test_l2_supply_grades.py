import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from l2_supply_grades import labels, stats, summary


def stream(docs, split=None):
    n = len(docs)
    out = pa.BufferOutputStream()
    table = pa.table({
        'query_id': [1] * n, 'product_id': list(docs),
        'product_locale': ['us'] * n, 'small_version': [0] * n,
        'split': split or ['train'] * n, 'esci_label': list('ECIS'[:n]),
    })
    pq.write_table(table, out, row_group_size=2)
    return pa.BufferReader(out.getvalue())


class Grades(unittest.TestCase):
    rows = [[1, 'group', 4, [('c', 1), ('a', 2)]]]

    def test_select_in_original_order(self):
        source = stream('abcd', ['train', 'test', 'train', 'train'])
        self.assertEqual(labels(source, self.rows), ['IE'])

    def test_reject_broken_membership(self):
        for source in (stream('abd'), stream('acda'), stream('ac', ['test', 'train'])):
            with self.assertRaises(ValueError):
                labels(source, self.rows)

    def test_strict_disjoint_and_weight(self):
        rows = [[1, 'g', 5, [1] * 4]] * 3
        res = stats(rows, ['EIII', 'ECSI', 'CCCC'])
        self.assertEqual(res['disjoint_pairs'], 3)
        self.assertEqual(res['strict_pairs'], 9)
        self.assertEqual(res['strict_lists'], 2)
        self.assertEqual(res['exact_vs_lower'], 2)
        self.assertAlmostEqual(res['pair_kish'], 81 / 45)
        self.assertEqual(res['filtered'], 3)

    def test_prefix_gate_and_flats(self):
        rows = self.rows * 6000
        grades = ['IE'] * len(rows)
        self.assertTrue(summary(rows, grades)['eligible_for_design'])
        grades[1024:1131] = ['II'] * 107
        self.assertFalse(summary(rows, grades)['eligible_for_design'])
        self.assertEqual(stats(rows, ['II'] * len(rows))['pair_kish'], 0.)
