"""Boundary, cost and native equivalence checks for L2.78."""

from pathlib import Path
import platform
import shutil
import tempfile
import unittest

import numpy as np
from scipy import sparse

from l2_projection_measure import gate, stable_reference, timing
from l2_projection_mixed import WIDTH, execute, layouts, native


def fixture(lengths):
    n = WIDTH + 7
    docs = [0, WIDTH - 1, WIDTH, n - 1, 1, 2, 3, 4]
    ptr = np.r_[0, np.cumsum(lengths)].astype('i4')
    ids = np.asarray([j for d in lengths for j in sorted(docs[:d])], dtype='i4')
    scores = (np.arange(len(ids), dtype='f4') % 7 + 1) / 8.
    index = sparse.csc_matrix((scores, ids, ptr), shape=(n, len(lengths)))
    q = sparse.csr_matrix(np.arange(1, len(lengths) + 1, dtype='f4')[None, :])
    return q, index


class MixedLayout(unittest.TestCase):
    def test_threshold(self):
        q, index = fixture([5, 6, 0, 7, 1])
        data = layouts(q, index)[2]
        np.testing.assert_array_equal(data[1], [-1, 0, -6, 1, -6])
        np.testing.assert_array_equal(data[5], [0, 1, WIDTH - 1, WIDTH, WIDTH + 6, 0])

    def test_same_traffic(self):
        x = np.tile(np.arange(1, 9), (3, 1))
        _, ratios = timing(x, np.arange(8) % 4, 32)
        sizes = {k: {'size': v} for k, v in [('Mixed', 90), ('Tile16', 100), ('Heap', 120)]}
        self.assertTrue(gate(sizes, ratios)['pass_both'])
        self.assertFalse(any(gate(sizes, ratios)['faster'].values()))
        ratios['Heap']['p95'][2] = 1.050001
        self.assertFalse(gate(sizes, ratios)['pass_both'])

    def test_invalid_scratch(self):
        with self.assertRaises((AssertionError, RuntimeError, ValueError)):
            execute(None, 2, WIDTH + 3, [], [], None, (np.zeros(1), np.zeros(2), np.zeros(100)))

    @unittest.skipUnless(platform.system() == 'Linux' and shutil.which('g++')
                         and {'avx2', 'f16c', 'fma'} <= set(Path('/proc/cpuinfo').read_text().split()),
                         'Rio x86 kernels only')
    def test_native_equivalence(self):
        with tempfile.TemporaryDirectory() as d:
            engine = native(Path(d))
            for lengths in ([0, 1, 4], [8, 6], [5, 6, 0, 8, 4]):
                q, index = fixture(lengths)
                n = index.shape[0]
                work = np.empty(q.nnz, 'i4'), np.empty(n, 'f4'), np.empty(100, 'i4')
                data = layouts(q, index)
                for prefix in (q.nnz, 0, 1):
                    keys, weights = q.indices[:prefix], q.data[:prefix]
                    baseline = None
                    for arm, row in enumerate(data):
                        work[1].fill(np.nan)
                        execute(engine, arm, n, keys, weights, row, work)
                        stable_reference(index, keys, weights, *work[1:])
                        raw = work[1].tobytes(), work[2].tobytes()
                        if baseline is None:
                            baseline = raw
                        self.assertEqual(raw, baseline)


if __name__ == '__main__':
    unittest.main()
