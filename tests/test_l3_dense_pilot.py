"""Model-free tests of the teacher pilot, scheduling and disk readback."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from l3_dense_batches import paired, windows
from l3_dense_inventory import BLOCK, samples
from l3_dense_pilot import prediction, put, read_one, schedule, witness
from l3_dense_teacher import verify_probe
from test_l3_dense_batches import model, texts


class Tokenizer:
    def token_to_id(self, key):
        return 9 if key == '<embedding>' else None

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError('Template owns special tokens')
        return SimpleNamespace(ids=[len(text), 9])


def process(*, text):
    return dict(input_ids=np.array([[len(text.strip()), 9]]),
                attention_mask=np.ones((1, 2)), position_ids=np.zeros((3, 1, 2)))


class Inputs(unittest.TestCase):
    def test_untimed_then_recompute(self):
        calls = []

        def render(raw):
            calls.append(raw)
            return raw.strip()

        raw = ['a ', 'xyz']
        self.assertEqual(witness(raw, process, Tokenizer(), render), [2, 2])
        self.assertEqual(prediction(raw, Tokenizer(), render), [2, 2])
        self.assertEqual(calls, raw + raw)

    def test_equal_length_wrong_ids(self):
        for key, tensor in [('input_ids', [[2, 9]]), ('input_ids', [[1, 8]]),
                            ('attention_mask', [[0, 1]]), ('position_ids', [[1, 2]])]:
            def bad(**kw):
                return {**process(**kw), key: np.asarray(tensor)}

            with self.assertRaises(ValueError):
                witness(['a'], bad, Tokenizer(), str.strip)

    def test_probe(self):
        valid = dict(cos_min=.999, examples=4, dim=4096, seconds=.2, peak_mib=20000)
        verify_probe(valid)
        for key, n in [('cos_min', .998), ('seconds', float('nan')), ('dim', 2048),
                       ('examples', 8), ('peak_mib', 22529)]:
            with self.assertRaises(ValueError):
                verify_probe({**valid, key: n})

    def test_not_a_prefix(self):
        n = 2301297
        starts = samples(n)
        self.assertEqual(starts[0], 71680)
        rest = schedule(n, starts)
        self.assertEqual(rest[:3], [(0, 32), (32, 256), (256, 512)])
        self.assertEqual(n - rest[-1][0], 369)
        self.assertEqual(sorted(rest + [(i, i + BLOCK) for i in starts]), list(windows(n)))
        for wrong in (starts[1:], starts[::-1], list(range(0, BLOCK * 16, BLOCK))):
            with self.assertRaises(ValueError):
                schedule(n, wrong)


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.texts = texts(BLOCK)
        self.actual = list(range(1, BLOCK + 1))
        self.x, self.row = paired(0, BLOCK, self.texts, self.actual, model, lambda: None,
                                  lambda _: self.actual)
        self.pin = put(self.root, BLOCK, self.x, self.row, self.actual)

    def load(self, pin=None):
        return read_one(self.root, BLOCK, pin or self.pin, self.texts)

    def test_bit_flip(self):
        x, _ = self.load()
        self.assertEqual(x.tobytes(), self.x.tobytes())
        path = next(self.root.glob('*.npy'))
        with path.open('r+b') as f:
            f.seek(-1, 2)
            f.write(b'\x01')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.load()

    def test_wrong_origin(self):
        with self.assertRaisesRegex(ValueError, 'Sidecar'):
            self.load('0' * 64)
        self.texts.reverse()
        with self.assertRaisesRegex(ValueError, 'Slot'):
            self.load()

    def test_rehashed_but_wrong(self):
        for i, (key, bad) in enumerate([('order', '0' * 64), ('padded', 0), ('output', '0' * 64)]):
            other = self.root / str(i)
            other.mkdir()
            row = dict(self.row, chars={**self.row['chars'], key: bad})
            pin = put(other, BLOCK, self.x, row, self.actual)
            with self.assertRaises(ValueError):
                read_one(other, BLOCK, pin, self.texts)

    def test_missing_sidecar_is_not_retried(self):
        next(self.root.glob('*.json')).unlink()
        with self.assertRaises(ValueError):
            self.load()
        with self.assertRaises(FileExistsError):
            put(self.root, BLOCK, self.x, self.row, self.actual)
