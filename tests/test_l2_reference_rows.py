"""Test bounded CSR access on synthetic in-memory files only."""

from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from l2_reference_rows import fit_rows


class Cache(BytesIO):
    def fileno(self):
        return 0

    def open(self, mode, buffering):
        return self


class Access(unittest.TestCase):
    def test_only_selected_rows(self):
        f = Cache()
        matrix = sparse.csr_matrix([[0, 1, 0], [3, 0, 4], [0, 0, 0], [8, 9, 7]], dtype='f4')
        sparse.save_npz(f, matrix, compressed=False)
        reads = []

        def pread(fd, length, pos):
            reads.append(length)
            return f.getvalue()[pos:pos + length]

        with patch('l2_reference_rows.os.pread', pread):
            result = fit_rows(f, np.array([2, 0]), 3)
        np.testing.assert_array_equal(result.toarray(), matrix[[2, 0]].toarray())
        self.assertEqual(reads, [8, 8, 0, 4, 0, 4])

    def test_reject_before_open(self):
        for req in ([0, 3], [-1], [2, 2], [], [0.]):
            with self.assertRaises(ValueError):
                fit_rows(None, np.array(req), 3)

    def test_reject_compressed(self):
        f = Cache()
        sparse.save_npz(f, sparse.eye(5, format='csr'), compressed=True)
        with self.assertRaises(ValueError):
            fit_rows(f, np.array([0]), 1)
