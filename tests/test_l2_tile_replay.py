"""Test small-index eligibility and nonadjacent replay on exact boundaries."""

from pathlib import Path
import platform
import shutil
import tempfile
import unittest

import numpy as np
from scipy import sparse

from l2_tile_audit import NAMES, native
from l2_tile_replay import SHORT, categories, setup, sweeps


class ReplayTest(unittest.TestCase):
    def fixture(self, n):
        docs = sparse.csc_matrix(np.ones((n, 2), dtype='f4'))
        q = sparse.csr_matrix(np.eye(2, dtype='f4'))
        return q, docs

    def test_capacity(self):
        for n in (65536, 65537):
            with tempfile.TemporaryDirectory() as tmp:
                q, docs = self.fixture(n)
                if n == 65536:
                    _, layouts, _ = setup(Path(tmp), q, docs, True)
                    self.assertEqual(layouts[-1][1][-1], 65535)
                else:
                    with self.assertRaisesRegex(ValueError, 'Local ID overflow'):
                        setup(Path(tmp), q, docs, True)

    @unittest.skipUnless(shutil.which('g++') and platform.machine() == 'x86_64'
                         and Path('/proc/cpuinfo').exists()
                         and {'avx2', 'fma', 'f16c'} <= set(Path('/proc/cpuinfo').read_text().split()),
                         'Requires native x86-64 controls')
    def test_all_sweeps(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, docs = self.fixture(65536)
            docs.data[-1] = 4.
            _, layouts, _ = setup(Path(tmp), q, docs, True)
            ns, visits, checks = sweeps(native(Path(tmp)), docs, q, layouts)
            self.assertEqual(ns.shape, (5, 2))
            self.assertEqual(checks['max_abs_error'], 0.)
            self.assertEqual(visits.tolist(), [65536, 65536])

    def test_per_arm_gate(self):
        names = (*NAMES, SHORT)
        sizes = {k: dict(size=60 if k in names[3:] else 100) for k in names}
        times = np.repeat([4, 2, 2, 3, 1], 20).reshape(5, 20)
        result = categories(names, times, sizes, 26702, 8)
        self.assertEqual(result['gates'], {'Tile16': False, SHORT: True})
