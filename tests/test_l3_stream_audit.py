"""Check the independently ordered, document-only bitstream audit."""

import unittest

import numpy as np

from l3_stream import Semantic, TILE
from l3_stream_audit import Fingerprint, bounds, source, verify


def noop():
    pass


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.before = Fingerprint()

        def rows():
            for start, n in [(0, 128), (128, TILE)]:
                keys = np.tile([1, 3], n)
                values = np.arange(1, 2 * n + 1, dtype=np.float32).astype(np.float16)
                self.before.update(np.full(n, 2), keys, values)
                yield start, np.arange(n + 1) * 2, keys, values

        self.index = Semantic(rows(), TILE + 128, order='a' * 64)

    def test_independent_order(self):
        got = verify(self.index, self.before, noop)
        self.assertEqual(got['rows'], TILE + 128)
        self.assertEqual(got['nnz'], 2 * (TILE + 128))
        self.assertEqual(got['tiles'], 2)
        for name, value in self.before.summary().items():
            self.assertEqual(got[name], value)

    def test_detect_permuted_values(self):
        tile, tail = self.index.tiles
        weights = tile.impact.copy()
        weights[[0, 1]] = weights[[1, 0]]
        weights.flags.writeable = False
        self.index.tiles = (tile._replace(impact=weights), tail)
        with self.assertRaisesRegex(ValueError, 'Round trip'):
            verify(self.index, self.before, noop)

    def test_reject_noncanonical_column(self):
        tile, tail = self.index.tiles
        ids = tail.local.copy()
        ids[[0, 1]] = ids[[1, 0]]
        ids.flags.writeable = False
        self.index.tiles = (tile, tail._replace(local=ids))
        with self.assertRaisesRegex(ValueError, 'Column order'):
            verify(self.index, self.before, noop)

    def test_reject_partial_archive_before_open(self):
        with self.assertRaisesRegex(ValueError, 'Document list'):
            next(source(None, {'query-000000.npz': '', 'document-000000.npz': ''}, self.before, noop))

    def test_metadata_is_integral(self):
        size = np.array([224, 32768])
        bounds(np.array(32), size, 32, 256)
        for start, shape in [(32.5, size), (32., size), ([32], size), (31, size),
                             (32, size.astype(float)), (32, size[:, None])]:
            with self.assertRaisesRegex(ValueError, 'Shard bounds'):
                bounds(np.asarray(start), shape, 32, 256)

    def test_reject_reshaped_flat_payload(self):
        tile, tail = self.index.tiles
        self.index.tiles = (tile._replace(impact=tile.impact[:, None]), tail)
        with self.assertRaisesRegex(ValueError, 'Tile layout'):
            verify(self.index, self.before, noop)


if __name__ == '__main__':
    unittest.main()
