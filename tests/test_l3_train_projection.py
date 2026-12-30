"""Synthetic projection boundary. No query, sign, or held target is needed."""

from base64 import b64encode
from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np

from l3_supply_run import encode, sha
from l3_train_projection import DRAW, documents, project
from l3_train_terminal import IDENTITY, projection
from l3_visibility import payload


def tokens(i):
    return payload([i + 50] * (1 + i % 3), 'document')


class Boundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = []
        for i in range(256):
            fields = [b64encode(tokens(5 * i + j)).decode() for j in range(5)]
            rows.append([['not base64!', *fields], [1., 2., 3., 4., 5.]])
        raw = encode(rows + [[['unused'], []]] * (2048 - len(rows))) + b'\n'
        cls.data = {('ta3103', 'inputs.json'): raw}
        cls.draw = dict(fit=2048, files={'inputs.json': sha(raw)},
                        sources={'collection.tsv': IDENTITY['corpus']},
                        order=dict(documents=IDENTITY['order']),
                        prefixes={str(n): dict(inputs=sha(encode(rows[:n]))) for n in (32, 256)})
        cls.refs = {}
        for a, b in ((0, 32), (32, 256)):
            positions = np.arange(a * 5, b * 5, dtype='<i4')[:, None]
            k = positions + np.arange(192, dtype='<i4')
            w = np.zeros_like(k, dtype='<f4')
            w[:, 0] = .25
            buf = BytesIO()
            np.savez(buf, dk=k.reshape(-1, 5, 192), dw=w.reshape(-1, 5, 192))
            with ZipFile(buf, 'a') as z:
                z.writestr('qk.npy', b'not an array')
            name = f'block-{a}-{b}.npz'
            cls.data['tb3101', name] = buf.getvalue()
            cls.refs[name] = sha(buf.getvalue())
        cls.features = dict(model=IDENTITY['model'], source=IDENTITY['source'],
                            draw=DRAW, files=cls.refs)

    def test_exact_rows_and_access(self):
        reads = []

        def load(run, path):
            reads.append((run, path))
            return self.data[run, path]

        blob = project(load, self.draw, self.features)
        self.assertEqual(reads, list(self.data))
        actual = projection(blob, sha(blob))
        self.assertEqual(list(actual), sorted(actual))
        self.assertEqual(len(actual), 1280)
        for i in range(1280):
            self.assertEqual(actual[tokens(i)], (i.to_bytes(2, 'little'), b'\0\x34'))
        self.assertNotIn(b'not base64!', blob)
        self.assertNotIn(b'unused', blob)

    def test_bad_parent_and_block(self):
        def load(run, path):
            return self.data[run, path]

        with self.assertRaisesRegex(ValueError, 'lineage'):
            project(load, self.draw, dict(self.features, draw='other'))
        wrong = {k: 'wrong' for k in self.refs}
        with self.assertRaisesRegex(ValueError, 'Feature file'):
            project(load, self.draw, dict(self.features, files=wrong))

    def test_prefix_swaps(self):
        raw = self.data['ta3103', 'inputs.json']
        for n in (0, 160, 1275):
            left, right = b64encode(tokens(n)), b64encode(tokens(n + 1))
            moved = raw.replace(left, b'!swap!').replace(right, left).replace(b'!swap!', right)
            spec = dict(self.draw, files={'inputs.json': sha(moved)})
            with self.assertRaisesRegex(ValueError, 'prefix'):
                documents(moved, spec)

    def test_unparsed_tail_is_still_authenticated(self):
        raw = self.data['ta3103', 'inputs.json']
        with self.assertRaisesRegex(ValueError, 'Input file'):
            documents(raw[:-2], self.draw)
