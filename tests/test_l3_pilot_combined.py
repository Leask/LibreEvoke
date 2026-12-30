"""Once-per-package disk rehearsal of the complete L3.5 custody chain."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from l3_dense_admit import accept, mapping, package
from l3_dense_inventory import BLOCK, prepare, samples
from l3_dense_pilot import capture
from l3_dense_teacher import PINS, REVISION, TOKENIZER, VERSIONS, Teacher
from l3_train_guard import digest
from test_l3_dense_handoff import envelope
from test_l3_dense_inventory import fixture


class Rehearsal(unittest.TestCase):
    def test_joint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            a, b = 'tg3501', 'th3501'
            ca, cb = (root / 'results' / name for name in (a, b))
            for sub in ('logs', 'cache/t2', 'code/' + a, 'code/' + b):
                (root / sub).mkdir(parents=True)
            for name in (a, b, 'e3001', 'u3001'):
                path = root / 'results' / name
                path.mkdir(parents=True)
                if name not in (a, b):
                    (path / 'receipt.json').write_bytes(b'{}')
            n = 32 * BLOCK + 369
            texts = [str(i) for i in range(n)]
            texts.insert(BLOCK + 2, '1')
            texts.append('2')
            raw, spec, _ = fixture(texts)
            (root / 'cache/t2' / spec.digest).write_bytes(raw)
            pin = package(root / 'code' / a)
            with patch('l3_dense_inventory.contract', return_value=spec):
                base = prepare(root, ca)
            base['file'] = digest(ca / 'mapping.npz')
            args = list(envelope(root, a, pin, [], base))
            with patch('l3_dense_admit.contract', return_value=spec):
                source, plan = mapping(root, pin, args)
            probes, calls, checks = [], [], []

            def predict(rows):
                probes.append(len(rows))
                return [int(t) % BLOCK + 1 for t in rows]

            def forward(rows, role):
                self.assertEqual(role, 'document')
                self.assertEqual(len(rows), 4)
                calls.append(len(rows))
                x = np.zeros((4, 4096), dtype='<f4')
                x[np.arange(4), [int(t) % 4096 for t in rows]] = -1.
                if len(calls) == BLOCK // 4 + 1:
                    x[0, 4095] = np.finfo(np.float32).smallest_subnormal
                return x

            def witness(rows):
                checks.append(len(rows))
                return [int(t) % BLOCK + 1 for t in rows]

            teacher = Teacher(forward, lambda: None, predict, witness)
            folder = cb / 'vectors'
            with redirect_stdout(StringIO()):
                result = capture(folder, source, plan, teacher, lambda: None)
            self.assertEqual((probes, checks), ([BLOCK], [BLOCK] * 16))
            self.assertEqual(sum(calls), 17 * BLOCK)
            self.assertTrue(result['screen']['veto'])
            self.assertIsNone(result['screen']['saving'])
            self.assertEqual(result['screen']['pairs'], 1)
            self.assertEqual(result['screen']['remaining'], n - 8192)
            for start in samples(n):
                x = np.load(folder / f'document-{start:07d}.npy', allow_pickle=False)
                self.assertEqual(x.min(), -1.)
                self.assertEqual(np.count_nonzero(x), BLOCK)
                np.testing.assert_array_equal(x.argmin(1), np.arange(start, start + BLOCK) % 4096)
            probe = dict(cos_min=1., examples=4, dim=4096, seconds=.01, peak_mib=100)
            info = dict(sources=PINS, versions=VERSIONS, revision=REVISION, seed=27001,
                        role='document', tf32=False, batch=4, tokenizer=TOKENIZER, probe=probe,
                        warmup=sha256(b'synthetic').hexdigest())
            parent = envelope(root, b, pin, args, dict(teacher=info, pilot=result))
            with patch('l3_dense_admit.contract', return_value=spec), \
                    patch('l3_dense_admit.sources'):
                rest = accept(root, pin, args, parent)
                self.assertEqual(rest[:3], [(0, 32), (32, 256), (256, 512)])
                self.assertEqual(rest[-1], (n - 369, n))
                left = [i for lo, hi in rest for i in range(lo, hi)]
                seen = [i for s in samples(n) for i in range(s, s + BLOCK)]
                self.assertEqual(sorted(left + seen), list(range(n)))
                extra = folder / 'document-0000000.npy'
                extra.touch()
                with self.assertRaisesRegex(ValueError, 'File set'):
                    accept(root, pin, args, parent)
                extra.unlink()
                (folder / f'document-{samples(n)[0]:07d}.json').unlink()
                with self.assertRaisesRegex(ValueError, 'File set'):
                    accept(root, pin, args, parent)
