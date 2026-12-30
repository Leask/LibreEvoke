"""Reject invalid attempts before an incomplete producer could be consumed."""

import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from l3_dense_admit import PARENTS, TESTS, package, terminal
from l3_dense_job import check_run, retained
from l3_supply_run import encode, save, sha


def envelope(root, name, pin, inventory, result, *, cause=None, code=0, pid=100):
    out = root / 'results' / name
    header = dict(run=name, package=pin, cpu=2, supervisor=80, start=1.)
    lock = dict(header, pid=100, start=1.1, offline=True, parents=PARENTS, inventory=inventory)
    locked = save(out / 'lock.json', lock)
    receipt = save(out / 'receipt.json', dict(
        lock, tests=TESTS, lock=locked, result=result, peak_kib=1024,
        peak_cuda=100 if inventory else 0, elapsed=3., cpu_seconds=2.))
    save(out / 'done.json', dict(sha256=receipt))
    log = encode(header) + f'\nDone {name} {receipt}\nExit {code}\n'.encode()
    (root / 'logs' / (name + '.log')).write_bytes(log)
    status = dict(header, cause=cause, pid=pid, code=code, log_sha256=sha(log), end=5.)
    final = save(root / 'logs' / (name + '.exit.json'), status)
    return name, receipt, final


class Custody(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.name = 'tg3501'
        (self.root / 'logs').mkdir()
        self.out = self.root / 'results' / self.name
        self.out.mkdir(parents=True)
        (self.out / 'mapping.npz').touch()
        self.code = self.root / 'code' / self.name
        self.code.mkdir(parents=True)
        self.pin = package(self.code)

    def make(self, **edits):
        _, record, end = envelope(self.root, self.name, self.pin, [], {}, **edits)
        return self.root, self.name, self.pin, record, end

    def test_external_pins(self):
        args = self.make()
        self.assertEqual(terminal(*args)['run'], self.name)
        for i in (2, 3, 4):
            with self.assertRaises(ValueError):
                terminal(*args[:i], '0' * 64, *args[i + 1:])
        (self.code / 'extra.py').touch()
        with self.assertRaisesRegex(ValueError, 'Provenance'):
            terminal(*args)

    def test_failure_and_stop(self):
        args = self.make()
        for path in (self.out / 'failure.json', self.root / 'logs/tg3501.stop'):
            path.touch()
            with self.assertRaisesRegex(ValueError, 'Stopped'):
                terminal(*args)
            path.unlink()
        (self.out / 'orphan').touch()
        with self.assertRaisesRegex(ValueError, 'Result set'):
            terminal(*args)

    def test_missing_exit(self):
        args = self.make()
        (self.root / 'logs/tg3501.exit.json').unlink()
        with self.assertRaises(ValueError):
            terminal(*args)

    def test_log(self):
        args = self.make()
        with (self.root / 'logs/tg3501.log').open('ab') as stream:
            stream.write(b'Exit 0\n')
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            terminal(*args)

    def test_unobserved_worker(self):
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            terminal(*self.make(pid=101))

    def test_early_exit(self):
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            terminal(*self.make(code=-15))

    def test_forced_stop(self):
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            terminal(*self.make(cause='Timeout'))

    def test_guard_names(self):
        good = [self.name, '0' * 64, '1' * 64]
        check_run('th3501', good)
        check_run(self.name, [])
        for role, parent in [(self.name, good), ('th3501', good[:2]), ('te3301', []),
                             ('th3501', ['th3502', *good[1:]])]:
            with self.assertRaises(ValueError):
                check_run(role, parent)

    def test_both_locks(self):
        first, other = self.root / 'a', self.root / 'b'
        with patch('l3_dense_job.LOCKS', (first, other)), first.open('xb') as a, \
                other.open('xb') as b:
            for invalid in [(a.fileno(),), (b.fileno(), a.fileno())]:
                with self.assertRaises(ValueError):
                    retained(invalid)
            retained((a.fileno(), b.fileno()))
            for p in (first, other):
                with p.open('rb') as handle, self.assertRaises(BlockingIOError):
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
