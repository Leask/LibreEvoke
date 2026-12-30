"""A valid packet hash alone cannot authorize a reordered prefix."""

from hashlib import sha256
from io import BytesIO
import unittest

import numpy as np

from l3_polqa_bank import SIZES, hashes
from l3_polqa_readout import unpack


class Custody(unittest.TestCase):
    def fixture(self):
        buf = BytesIO()
        entries, stages = {}, {}
        for role, n in SIZES.items():
            width = 64 if role == 'query' else 192
            k = np.tile(np.arange(width, dtype=np.int32), (n, 1))
            w = np.ones(k.shape, dtype=np.float32)
            entries[role + '_k'] = k
            entries[role + '_w'] = w
            stages[role] = {str(m): dict(pins=hashes(k[:m], w[:m])) for m in (32, 256, n)}
        np.savez(buf, **entries)
        raw = buf.getvalue()
        return raw, dict(packet=sha256(raw).hexdigest(), size=len(raw), stages=stages)

    def test_identity(self):
        raw, meta = self.fixture()
        result = unpack(raw, meta)
        self.assertEqual(result['document'][0].shape, (2988, 192))
        with self.assertRaises(ValueError):
            unpack(raw[:-1] + b'x', meta)

    def test_reject_broken_prefix(self):
        raw, meta = self.fixture()
        meta['stages']['query']['32']['pins'][0] = meta['stages']['query']['256']['pins'][0]
        with self.assertRaises(ValueError):
            unpack(raw, meta)
