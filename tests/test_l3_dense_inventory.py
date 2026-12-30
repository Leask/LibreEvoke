"""Exact document slots, including distinct lexical competitors with one input."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from l3_dense_inventory import (
    BLOCK, Source, audit, contract, inspect, inventory, persist, read_window, restore, samples,
)


def fixture(texts, pids=None):
    header = b'pid\ttext\r\n'
    pids = pids if pids is not None else list(range(len(texts)))
    lines = [f'{i}\t{t}\r\n'.encode() for i, t in zip(pids, texts, strict=True)]
    raw = header + b''.join(lines)
    order = sha256(b''.join(f'{i}\0'.encode() for i in pids)).hexdigest()
    full = [t.strip() for t in texts]
    prefixes = [t[:768] for t in full]
    spec = Source(len(raw), sha256(raw).hexdigest(), order, len(texts), len(set(prefixes)),
                  sum(len(t) > 768 for t in full), sum(t != t.strip() for t in prefixes))
    return raw, spec, full


class Exact(unittest.TestCase):
    def setUp(self):
        self.texts = [
            ' \U00020001' * 2, 'A\tb', 'x' * 767 + ' g', 'A', 'a', '\uff21',
            '\U00020001' * 768 + 'Z', '\U00020001' * 768 + 'X', 'x' * 767,
            'A\tb ', 'x' * 767 + ' H', 'more', ' A ', 'last',
        ]
        self.raw, self.spec, self.full = fixture(self.texts)
        self.plan = inventory(BytesIO(self.raw), self.spec)

    def test_every_ordinal(self):
        prefixes = [t[:768] for t in self.full]
        unique = list(dict.fromkeys(prefixes))
        first = [prefixes.index(t) for t in unique]
        lines = self.raw.splitlines(keepends=True)
        offsets = [sum(map(len, lines[:i + 1])) for i in first]
        np.testing.assert_array_equal(self.plan.slot, [unique.index(t) for t in prefixes])
        np.testing.assert_array_equal(self.plan.first, first)
        np.testing.assert_array_equal(self.plan.offset, offsets)
        digests = [sha256(t.encode()).digest() for t in unique]
        self.assertEqual(self.plan.key.tobytes(), b''.join(digests))
        chain = audit(self.plan, enumerate(self.full), self.spec)
        self.assertEqual(chain, sha256(b''.join(digests[i] for i in self.plan.slot)).hexdigest())
        self.assertEqual(read_window(BytesIO(self.raw), self.plan, 0, len(first)), unique)
        self.assertEqual(read_window(BytesIO(self.raw), self.plan, 2, 6), unique[2:6])
        self.assertEqual(self.spec.trimmed, 2)
        self.assertNotEqual(self.plan.slot[2], self.plan.slot[8])

    def test_different_lexical_outcomes(self):
        slots = self.plan.slot[[6, 7]]
        self.assertEqual(*slots)
        scores = np.linspace(-1., 0., self.spec.unique)[slots]
        self.assertLess(scores[0], 0.)
        scores += np.array([0., 2.])
        self.assertLess(scores[0], 0.)
        self.assertGreater(scores[1], 0.)

    def test_collision(self):
        with patch('l3_dense_inventory.identity', return_value=b'\0' * 32):
            with self.assertRaisesRegex(ValueError, 'collision'):
                inventory(BytesIO(self.raw), self.spec)

    def test_source_drift(self):
        for raw in (self.raw[:-1], self.raw + b'0\tmore\n',
                    self.raw.replace(b'text', b'body'), self.raw.replace(b'more', b'less')):
            with self.assertRaises(ValueError):
                inventory(BytesIO(raw), self.spec)
        for name in ('order', 'trimmed', 'unique', 'clipped', 'size'):
            value = '0' * 64 if name == 'order' else getattr(self.spec, name) + 1
            with self.assertRaises(ValueError):
                inventory(BytesIO(self.raw), self.spec._replace(**{name: value}))
        for names in ([4, 4], [7, 3], ['four', 'five']):
            raw, spec, _ = fixture(['A', 'B'], names)
            with self.assertRaises(ValueError):
                inventory(BytesIO(raw), spec)
        raw, spec, _ = fixture([' '])
        with self.assertRaises(ValueError):
            inventory(BytesIO(raw), spec)

    def test_replay(self):
        for rows in (enumerate(self.full[:-1]), enumerate(reversed(self.full)),
                     enumerate(self.full, 1), enumerate(self.full + ['x'])):
            with self.assertRaises(ValueError):
                audit(self.plan, rows, self.spec)

        def failing():
            yield from enumerate(self.full)
            raise ValueError('Terminal')

        with self.assertRaisesRegex(ValueError, 'Terminal'):
            audit(self.plan, failing(), self.spec)

    def test_mapping_guards(self):
        for name in self.plan._fields:
            changed = getattr(self.plan, name).copy()
            changed[0] = changed[1]
            with self.assertRaises(ValueError):
                inspect(self.plan._replace(**{name: changed}), self.spec)
        for slot in (self.plan.slot.astype('>i4'), self.plan.slot[:-1], self.plan.slot[::-1]):
            with self.assertRaises(ValueError):
                inspect(self.plan._replace(slot=slot), self.spec)
        with self.assertRaises(ValueError):
            inspect(self.plan._replace(slot=self.plan.slot - 1), self.spec)

    def test_offset_and_position(self):
        delta = self.plan.offset.copy()
        delta[0] += 1
        with self.assertRaisesRegex(ValueError, 'boundary'):
            read_window(BytesIO(self.raw), self.plan._replace(offset=delta), 0, 2)
        with self.assertRaisesRegex(ValueError, 'identity'):
            read_window(BytesIO(self.raw.replace(b'A\tb', b'B\tb')), self.plan, 0, 3)
        for a, b in ((0, 0), (-1, 4), (1, 999)):
            with self.assertRaises(ValueError):
                read_window(BytesIO(self.raw), self.plan, a, b)

    def test_archive(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve() / 'mapping.npz'
            pins = persist(path, self.plan, self.spec)
            reread = restore(path, self.spec, pins)
            self.assertFalse(any(a.flags.writeable for a in reread))
            with self.assertRaises(FileExistsError):
                persist(path, self.plan, self.spec)
            with self.assertRaises(ValueError):
                restore(path, self.spec, dict(pins, first='wrong'))
            with path.open('wb') as out:
                np.savez(out, **self.plan._asdict(), extra=[])
            with self.assertRaises(ValueError):
                restore(path, self.spec, pins)

    def test_receipts(self):
        with self.assertRaisesRegex(ValueError, 'Summary'):
            contract(b'{}', b'{}')

    def test_inserted_alias_boundaries(self):
        from l3_dense_dry import ordinals

        slots, first = ordinals(28, 4, 6)
        rows = list(range(24))
        for i in range(4):
            rows.insert((i + 1) * 6, i)
        np.testing.assert_array_equal(slots, rows)
        np.testing.assert_array_equal(first, [rows.index(i) for i in range(24)])
        raw, spec, _ = fixture(list(map(str, rows)))
        actual = inventory(BytesIO(raw), spec)
        np.testing.assert_array_equal(actual.slot, slots)
        np.testing.assert_array_equal(actual.first, first)

    def test_document_only_producer(self):
        from l3_dense_inventory import prepare

        texts = [str(i) for i in range(16 * BLOCK + 9)]
        texts.insert(510, texts[5])
        texts.append(texts[20])
        raw, spec, _ = fixture(texts)
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            out = root / 'results' / 'synthetic'
            out.mkdir(parents=True)
            for run in ('u3001', 'e3001'):
                path = root / 'results' / run
                path.mkdir()
                (path / 'receipt.json').write_bytes(b'{}')
            cache = root / 'cache/t2'
            cache.mkdir(parents=True)
            (cache / spec.digest).write_bytes(raw)
            # Substitute the fixture contract only. The real independent reader runs.
            with patch('l3_dense_inventory.contract', return_value=spec):
                result = prepare(root, out)
            self.assertEqual(result['starts'], list(range(0, 16 * BLOCK, BLOCK)))
            self.assertEqual(result['vectors_bytes'], (len(texts) - 2) * 4096 * 4)
            chain = sha256(b''.join(sha256(t.encode()).digest() for t in texts))
            self.assertEqual(result['sequence'], chain.hexdigest())
            plan = restore(out / 'mapping.npz', spec, result['mapping'])
            self.assertEqual(plan.slot[5], plan.slot[510])
            self.assertEqual(plan.slot[20], plan.slot[-1])

    def test_coverage(self):
        windows = samples(2301297)
        self.assertEqual(len(windows), 16)
        self.assertEqual(len(set(windows)), 16)
        self.assertTrue(all(0 <= x < 2301297 - BLOCK and x % BLOCK == 0 for x in windows))
        self.assertEqual(samples(16 * BLOCK), list(range(0, 16 * BLOCK, BLOCK)))
        with self.assertRaises(ValueError):
            samples(16 * BLOCK - 1)
