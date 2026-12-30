"""Intervals, resource ceilings and original document order."""

import gzip
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from l2_dense_capture import GIB, LIMIT, encode, fitted_inputs, guard, windows
from l2_dense_inventory import describe, partition


class CaptureTest(unittest.TestCase):
    def test_windows(self):
        for n in (4096, 4097, 279210):
            intervals = list(windows(n))
            self.assertEqual(intervals[:3], [(0, 32), (32, 256), (256, 512)])
            self.assertEqual(intervals[-1][1], n)
            self.assertEqual(sum(b - a for a, b in intervals), n)
            self.assertTrue(all(0 < b - a <= 512 for a, b in intervals))
            self.assertTrue(all(x[1] == y[0] for x, y in zip(intervals, intervals[1:])))

    def test_budget(self):
        guard(20 * GIB, 20 * GIB, 0, 0, 0, 0, 279210)
        guard(12 * GIB, 12 * GIB, 20 * GIB, 100, 35, 256, 279210)
        for args in [(15, 20, 0, 0, 0, 0), (9, 7, 10, 98, 20, 256),
                     (10, 11, 23, 94, 33, 256), (10, 11, 21, 300, 67, 256),
                     (10, 11, 21, 2000, 1200, 4096), (9, 9, 21, LIMIT, 0, 512)]:
            disk, ram, vram, elapsed, measured, done = args
            with self.assertRaises(RuntimeError):
                guard(disk * GIB, ram * GIB, vram * GIB, elapsed, measured, done, 279210)

    def test_batch_order(self):
        def normalized(_, texts, role):
            self.assertEqual(role, 'document')
            self.assertLessEqual(len(texts), 4)
            out = np.zeros((len(texts), 4096), dtype='f4')
            for i, t in enumerate(texts):
                out[i, len(t)] = 1.
            return out

        sizes = [7, 3, 4, 11, 1, 7]
        out = encode(None, ['x' * k for k in sizes], normalized)
        np.testing.assert_array_equal(out.argmax(1), sizes)

    def test_mapping(self):
        rows = [dict(docid=str(i), title='', text=str(i % 11)) for i in range(13)]
        keys, order, _ = describe(rows, 768)
        ids = np.arange(8)[::-1]
        fresh, slots, _, _ = partition(keys, ids, [8], [8])
        case = dict(new=[8], lookup=[8])
        spec = dict(limit=768, order=order, remaining=len(fresh),
                    slot_sha=hashlib.sha256(slots.tobytes()).hexdigest(),
                    fresh_sha=hashlib.sha256(fresh.tobytes()).hexdigest())
        payload = gzip.compress(b'\n'.join(json.dumps(r).encode() for r in rows))

        def stream(*args):
            import io
            return gzip.GzipFile(fileobj=io.BytesIO(payload))

        with patch('l2_dense_capture.gzip.open', side_effect=stream):
            texts, added, offsets, pos, old = fitted_inputs(None, case, ids, spec)
            np.testing.assert_array_equal(added, [9, 10])
            np.testing.assert_array_equal(offsets, slots)
            self.assertEqual(texts, ['9', '10'])
            self.assertEqual(old, [str(i) for i in ids[pos]])
            with self.assertRaises(ValueError):
                fitted_inputs(None, case, ids, dict(spec, order='changed'))
