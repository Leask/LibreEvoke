"""Independent negatives for terminal lineage and corpus materialization."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from l3_supply_run import encode, save, sha
from l3_train_corpus import BLOCK, bind
from l3_train_replay import Replay
from l3_train_terminal import (
    IDENTITY, LOCKS, PILOT, assemble, files, projection, terminal,
)
from l3_visibility import payload


class Receipt(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = 'te3301'
        self.base = self.root / 'results' / self.run
        self.base.mkdir(parents=True)
        logs = self.root / 'logs'
        logs.mkdir()
        packages = {}
        for stem in ('tf3001', 'f3001', self.run):
            path = self.root / 'code' / stem
            path.mkdir(parents=True)
            (path / 'source').write_text(stem)
            packages[stem] = sha(encode(files(path)))
        package = packages.pop(self.run)
        lock = dict(run=self.run, stage='L3.3 corpus', package=package, cpu=[3], pid=9,
                    code=files(self.root / 'code' / self.run), parent_packages=packages, start=2.)
        pin = save(self.base / 'lock.json', lock)
        change = patch.dict(LOCKS, {self.run: pin})
        change.start()
        self.addCleanup(change.stop)
        result = dict(**IDENTITY, peak_cuda=1)
        self.pin = save(self.base / 'receipt.json', dict(
            **lock, tests=8, peak_kib=10, cpu_seconds=1., elapsed=1., result=result))
        save(self.base / 'done.json', dict(sha256=self.pin))
        head = dict(run=self.run, cpu=3, start=1., package=package, cause=None)
        self.log = logs / 'te3301.log'
        self.log.write_bytes(encode(head) + f'\nDone {self.run} {self.pin}\nExit 0\n'.encode())
        self.status = dict(**head, code=0, pid=9, end=4., log_sha256=sha(self.log.read_bytes()))
        self.exit = self.log.with_suffix('.exit.json')
        self.exit_pin = save(self.exit, self.status)

    def read(self):
        return terminal(self.root, self.run, self.pin, self.exit_pin)

    def test_completion(self):
        self.assertEqual(self.read()['model'], IDENTITY['model'])
        self.exit_pin = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Terminal pin'):
            self.read()

    def test_failure_marker(self):
        (self.base / 'failure.json').touch()
        with self.assertRaisesRegex(ValueError, 'Stopped'):
            self.read()

    def test_wrong_process(self):
        for change in (dict(cpu=7), dict(pid=99), dict(code=1), dict(cause='timeout'),
                       dict(end=1.e6)):
            raw = encode(dict(self.status, **change))
            self.exit.write_bytes(raw)
            self.exit_pin = sha(raw)
            with self.assertRaises(ValueError):
                self.read()

    def test_package_changed(self):
        (self.root / 'code/tf3001/source').write_text('different')
        with self.assertRaisesRegex(ValueError, 'ancestry'):
            self.read()

    def test_bad_log(self):
        self.log.write_bytes(self.log.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            self.read()

    def test_lock_changed(self):
        (self.base / 'lock.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Terminal pin'):
            self.read()

    def test_incomplete_supervision(self):
        self.exit.rename(self.exit.with_suffix('.partial'))
        with self.assertRaisesRegex(ValueError, 'File path'):
            self.read()


class Documents(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for name in ('td3301', 'te3301'):
            base = self.root / name
            base.mkdir()
            for path in ('lock.json', 'done.json', 'receipt.json'):
                (base / path).touch()
        n = BLOCK * 8 + 17
        self.tokens = [payload([i], 'document') for i in range(n)]
        total, marks = 0, []
        for start in range(0, n, BLOCK):
            count = min(BLOCK, n - start)
            part = self.tokens[start:start + count]
            path = self.root / ('te3301' if start else 'td3301') / f'rows-{start:07d}.npz'
            ptr = np.arange(count + 1, dtype='<i4')
            keys = np.arange(count, dtype='<u2')
            weights = np.full(count, .5, dtype='<f2')
            np.savez(path, ptr=ptr, keys=keys, weights=weights)
            size = path.stat().st_size
            total += size
            info = dict(start=start, count=count, postings=count, sha256=sha(path.read_bytes()),
                        bytes=size, fresh=count, reused=0, tokens=bind(part))
            marks.append(save(path.with_suffix('.json'), info))
            if start == 0:
                self.pilot = dict(shard=info)
        self.census = dict(records=n, duplicates=0, raw_tokens=0, truncated=0, lost_tokens=0)
        self.meta = dict(pilot=PILOT, manifests=marks, stream=sha(encode(marks)), docs=n,
                         encoded=n, postings=n, bytes=total, reused=0, restored=0, order='0' * 64)

    def read(self, tokens=None):
        return assemble(self.root, self.pilot, self.meta,
                        iter(self.tokens) if tokens is None else tokens,
                        Replay({}), self.census, lambda: None)

    def test_round_trip(self):
        doc = self.read()
        self.assertEqual(doc['tiles']['tiles'], 2)
        self.assertEqual(doc['tiles']['nnz'], self.meta['docs'])
        self.assertFalse(doc['replay']['needs_review'])

    def test_tail_and_chain(self):
        def broken():
            yield from self.tokens
            raise ValueError('Late mismatch')

        with self.assertRaisesRegex(ValueError, 'Late mismatch'):
            self.read(broken())
        with self.assertRaisesRegex(ValueError, 'Stream completion'):
            self.read(iter(self.tokens + [b'extra']))
        with self.assertRaisesRegex(ValueError, 'Row population'):
            self.read(iter(self.tokens[:-1]))

    def test_reordered(self):
        with self.assertRaisesRegex(ValueError, 'Replay identity'):
            self.read(reversed(self.tokens))
        marks = self.meta['manifests']
        marks[1], marks[2] = marks[2], marks[1]
        self.meta['stream'] = sha(encode(marks))
        with self.assertRaisesRegex(ValueError, 'Manifest'):
            self.read()

    def test_mutation(self):
        path = self.root / 'te3301/rows-0002048.npz'
        payload = path.read_bytes()
        path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.read()

    def test_phantom_first(self):
        (self.root / 'te3301/rows-0000000.json').touch()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.read()

    def test_missing(self):
        p = self.root / 'td3301/rows-0000000.npz'
        p.rename(p.with_suffix('.partial'))
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.read()

    def test_other_pilot(self):
        self.pilot['shard']['fresh'] -= 1
        with self.assertRaisesRegex(ValueError, 'ownership'):
            self.read()


class Prior(unittest.TestCase):
    def test_projection(self):
        tokens = sorted(payload([i], 'document') for i in range(1280))
        args = dict(parent=IDENTITY['parent'], ptr=np.arange(1281, dtype='<i4') * 4,
                    ids=np.frombuffer(b''.join(tokens), dtype='<u4'),
                    keys=np.tile(np.arange(192, dtype='<i4'), (1280, 1)),
                    weights=np.ones((1280, 192), dtype='<f4'))
        f = BytesIO()
        np.savez(f, **args)
        blob = f.getvalue()
        self.assertEqual(len(projection(blob, sha(blob))), 1280)
        with self.assertRaisesRegex(ValueError, 'pin'):
            projection(blob, 'wrong')
        for changed in (dict(extra=np.arange(2)), dict(parent='untrusted'),
                        dict(ids=np.frombuffer(b''.join(reversed(tokens)), dtype='<u4'))):
            f = BytesIO()
            np.savez(f, **{**args, **changed})
            with self.assertRaises(ValueError):
                projection(f.getvalue(), sha(f.getvalue()))
