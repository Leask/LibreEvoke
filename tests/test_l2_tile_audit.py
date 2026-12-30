"""Adversarial ties, empty keys, tile boundary and tail alignment on CPU."""

from pathlib import Path
import platform
import shutil
import tempfile
import unittest

import numpy as np
from scipy import sparse

from l2_tile_audit import WIDTH, check_sparse, native, prepare, summaries, trial


def example():
    n = 2 * WIDTH + 3
    keys = [0, WIDTH - 1, WIDTH, WIDTH + 1, 2 * WIDTH, n - 1]
    rows = np.r_[keys, np.arange(0, n, 17), np.arange(n)]
    col = np.repeat([0, 2, 3], [len(keys), len(range(0, n, 17)), n])
    weights = np.ones(len(rows), 'f4')
    weights[0] = .5
    base = sparse.csc_matrix((weights, (rows, col)), shape=(n, 5))
    q = sparse.csr_matrix(np.array([[1, 0, 1, 1, 0], [0, 7, 0, 0, 2],
                                    [1, 2, 0, 0, 0], [0, 0, 0, 1, 0]], 'f4'))
    return q, base


class TileAudit(unittest.TestCase):
    def test_layout(self):
        q, b = example()
        with tempfile.TemporaryDirectory() as tmp:
            layouts, sizes = prepare(Path(tmp), q, b)
        self.assertEqual(sizes['Flat']['size'], 6 * b.nnz + 24)
        self.assertEqual(sizes['Tile16']['size'], 4 * b.nnz + 5 * 4 * 4)
        self.assertEqual(layouts[3][0][:8].tolist(), [0, 2, 4, 6, 6, 6, 6, 6])
        self.assertEqual(layouts[3][1][:6].tolist(), [0, WIDTH - 1, 0, 1, 0, 2])
        b.data[0] = .3333
        self.assertRaises(ValueError, check_sparse, q, b)

    @unittest.skipUnless(shutil.which('g++') and platform.machine() == 'x86_64'
                         and Path('/proc/cpuinfo').exists()
                         and {'avx2', 'fma', 'f16c'} <= set(Path('/proc/cpuinfo').read_text().split()),
                         'Requires native x86-64 controls')
    def test_native(self):
        q, base = example()
        with tempfile.TemporaryDirectory() as tmp:
            engine = native(Path(tmp))
            layouts, _ = prepare(Path(tmp), q, base)
            elapsed, work, checks = trial(q, base, layouts, engine)
        self.assertTrue((elapsed > 0).all())
        self.assertEqual(checks['max_abs_error'], 0.)
        self.assertEqual(work.tolist(), [base.nnz, 0, 6, base.shape[0]])

    def test_comparisons(self):
        sizes = {k: dict(size=100) for k in ('Flat', 'Heap', 'Tile32', 'Tile16')}
        sizes['Tile16']['size'] = 72
        ns = np.repeat([4, 1, 3, 2], 16).reshape((4, 16))
        result = summaries(ns, sizes, np.ones(16), np.ones(16), 3, 16)
        self.assertFalse(result['cost_gate'])
        self.assertTrue(result['speed_from_ids'])
        self.assertEqual(result['ratios']['Heap']['p95']['ci'], [2., 2.])
