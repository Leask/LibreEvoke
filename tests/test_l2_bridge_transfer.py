"""L2.25b comparisons must hold on the same finite rows."""

import unittest

import numpy as np

from l2_bridge import ARMS
from l2_transfer import compare, decide


class TransferTest(unittest.TestCase):
    def setUp(self):
        self.table = {k: {v: np.zeros(8) for v in ('known', 'ndcg', 'strict', 'mse', 'centered')}
                      for k in ('zero', *ARMS)}
        for row in self.table.values():
            row['known'][0] = np.nan
            row['centered'][:] = 1.
        self.table['Link']['known'][1:] = .01
        self.table['Link']['centered'][:] = .8
        self.work = {k: dict(mean=100., p95=150.) for k in self.table}

    def test_coverage_must_transfer(self):
        self.assertTrue(decide(compare(self.table), self.work)['advance'])
        self.table['Center']['known'][1:] = .011
        self.assertFalse(decide(compare(self.table), self.work)['advance'])

    def test_raw_or_work_regression(self):
        self.table['Link']['mse'][0] = 1.
        self.work['Link']['p95'] = 154.
        flags = decide(compare(self.table), self.work)['checks']
        self.assertFalse(flags['raw'])
        self.assertFalse(flags['work'])

    def test_changed_denominator(self):
        self.table['Shuffle']['strict'][3] = np.nan
        with self.assertRaises(ValueError):
            compare(self.table)
