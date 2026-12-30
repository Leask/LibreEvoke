"""Dependency handshake and immutable score checks; no disk writes."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import l2_angle_parent as parent
from l2_angle_run import references, training_panel


class ParentTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, 'pidfd_open'), 'Requires Linux pidfd')
    def test_wrong_live_pid(self):
        with self.assertRaises(ValueError):
            parent.wait_parent(os.getpid(), timeout=0)

    def test_wrong_command_closes_pidfd(self):
        with patch.object(os, 'pidfd_open', return_value=42, create=True), \
                patch.object(Path, 'read_bytes', return_value=b'other\0'), \
                patch.object(os, 'close') as close:
            with self.assertRaisesRegex(ValueError, 'Unexpected parent PID'):
                parent.wait_parent(123, timeout=0)
            close.assert_called_once_with(42)

    def test_missing_or_failed(self):
        with patch.object(Path, 'is_file', return_value=False), self.assertRaises(ValueError):
            parent.wait_parent(None)
        with patch.object(Path, 'is_file', return_value=True), patch.object(Path, 'exists', return_value=True):
            with self.assertRaises(ValueError):
                parent.wait_parent(None)

    def test_chunk(self):
        sizes = np.array([2, 1])
        v = np.eye(3, 4096, dtype=np.float32)
        data = dict(q=v[:2], d=v, scores=np.array([1., 0., 0.]))
        meta = dict(sha='a', rows=2, start=3, titles=3)
        path = Path('stub.npz')
        with patch.object(parent, 'read', return_value=meta), patch.object(parent, 'digest', return_value='a'):
            with patch.object(np, 'load') as loader:
                loader.return_value.__enter__.return_value = data
                np.testing.assert_equal(parent.chunk(path, sizes, 3, 'a'), data['scores'])
                with self.assertRaises(ValueError):
                    parent.chunk(path, sizes, 2, 'a')
                with self.assertRaises(ValueError):
                    parent.chunk(path, sizes, 3, 'b')
                data['scores'][-1] = 2.
                with self.assertRaises(ValueError):
                    parent.chunk(path, sizes, 3, 'a')

    def test_panel_selection(self):
        rows = [(2, 2, 4), (4, 5, 7)]
        db = dict(rows=rows, grade=np.array([1, 1, 3, 0, 3, 0, 2]))
        got = training_panel(db, [np.array([1., 0.]), np.array([0., 1.])])
        self.assertEqual(got['strict'], 1.)
        sizes = np.full(1538, 2)
        y = np.tile([3, 0], 1538)
        stats = references({'R': dict(mixed=y[-4:].astype(float))}, y, -y, sizes, y)
        self.assertEqual(stats['dense_gaps']['R-dense']['mean'], 0.)
        self.assertGreater(stats['dense_gaps']['R-dense_mix']['mean'], 0.)


if __name__ == '__main__':
    unittest.main()
