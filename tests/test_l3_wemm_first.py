"""Real lock/worker/exit path on synthetic documents. No hardware or model access."""

from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import l3_dense_admit as admit
import l3_dense_job as pilot
from l3_dense_inventory import Source
from l3_dense_teacher import Teacher
from l3_supply_run import save
from l3_train_guard import GIB, digest
import l3_wemm_first as first
import l3_wemm_job as job
from l3_wemm_cost import _account, first_observation, review
from l3_wemm_stream import observe
from test_l3_wemm_cost import separate
from test_l3_wemm_stream import N, base, forward, oracle


def child():
    """Invoked only by this test in a fresh process."""
    root = Path.cwd()
    run, pin, fault, mode, *args = sys.argv[1:]
    assert root.name.startswith('synthetic-') and run == 'ti3501'
    job.ROOT = root
    pilot.LOCKS = (root / 'gpu0.lock', root / 'supply.lock')
    job.idle = job.offline = lambda: None
    job.available = lambda doc: (64 * GIB, 40 * GIB)
    job.gpu = lambda q: ''
    job.sources = admit.sources = lambda path: None
    first.PILOT = admit.package(root / 'code/th3501')
    os.sched_getaffinity = lambda pid: {2}
    doc = first.plan(root, run, pin)
    if mode == 'start':
        import l3_train_guard

        l3_train_guard.ROOT = root
        spawn = subprocess.Popen

        def launch(cmd, **kwargs):
            assert cmd[4:7] == ['work', run, pin]
            assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '0'
            kwargs.pop('preexec_fn')
            kwargs['env']['PYTHONPATH'] = os.environ['PYTHONPATH']
            return spawn([sys.executable, '-B', '-u', '-c', CHILD, run, pin, fault,
                          'work', *cmd[7:]], **kwargs)

        with (pilot.LOCKS[0].open('rb') as a, pilot.LOCKS[1].open('rb') as b,
              patch('subprocess.Popen', launch)):
            locks = a.fileno(), b.fileno()
            job.retained(locks)
            job.supervise(doc, pin, locks)
        return

    assert mode == 'work'
    owner, a, b = map(int, args)
    resource.setrlimit(resource.RLIMIT_CPU, (job.LIMIT, job.LIMIT + 1))
    os.nice = lambda n: 15
    folder = root / 'results'
    mapping = json.loads((folder / 'tg3501/receipt.json').read_bytes())['result']
    meta = json.loads((folder / 'th3501/receipt.json').read_bytes())['result']['teacher']
    admit.contract = lambda *a: Source(**mapping['source'])
    meta['probe']['seconds'] = 1.e-9
    cuda = SimpleNamespace(is_initialized=lambda: True,
                           mem_get_info=lambda: (3 * GIB, 24 * GIB),
                           max_memory_allocated=lambda: 20 * GIB,
                           max_memory_reserved=lambda: 21 * GIB)
    seen = []

    def encode(texts, role):
        if fault == 'interrupt' and len(seen) >= 32:
            raise OSError('injected interruption after first window')
        seen.extend(map(int, texts))
        return forward(texts, role)

    def load(model):
        sys.modules['torch'] = SimpleNamespace(cuda=cuda)
        return Teacher(encode, lambda: None, None, None), meta

    with (patch('l3_dense_teacher.load', load),
          patch('l3_wemm_cost.shutil.disk_usage', return_value=SimpleNamespace(free=64 * GIB))):
        job.worker(doc, pin, owner, (a, b))
    # 32 complete blocks; pilot used the odd blocks, plus an uncovered short tail.
    assert sorted(seen) == [i for i in range(16384) if i // 512 % 2 == 0]


CHILD = 'from test_l3_wemm_first import child; child()'


class Timing(unittest.TestCase):
    def test_preliminary_checks(self):
        pilot_result = dict(teacher=dict(probe=dict(seconds=.04)), pilot=dict(wall_seconds=.7))
        doc = dict(start=1.87, elapsed=1.76, peak_kib=12, peak_cuda=100, cpu_seconds=.9,
                   inventory=['parent'], result=pilot_result)
        record = b'{"start":1.0,"end":3.02}'
        result = _account(doc, record)
        self.assertLess(result['post_lock_s'], result['worker_s'])
        with self.assertRaisesRegex(ValueError, 'Post-lock'):
            _account(dict(doc, start=2.4), record)
        for changes in (dict(start=3.02), dict(start=.98), dict(elapsed=2.03)):
            with self.assertRaisesRegex(ValueError, 'Worker interval'):
                _account(dict(doc, **changes), record)

    def test_source_comparison(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'logs').mkdir()
            old, new = root / 'code/th3501', root / 'code/ti3501'
            for folder, value in ((old, b'character'), (new, b'other')):
                folder.mkdir(parents=True)
                (folder / 'l3_dense_batches.py').write_bytes(value)
            pin = '6' * 64
            args = dict(run='ti3501', package=admit.package(new), cpu=2,
                        inventory=['tg3501', pin, pin], pilot=['th3501', pin, pin],
                        waits=[pin, pin], review=pin)
            mark = save(root / 'logs/ti3501.plan.json', args)
            with patch.object(first, 'PILOT', admit.package(old)):
                with self.assertRaisesRegex(ValueError, 'Shared pilot'):
                    first.plan(root, 'ti3501', mark)


class RunFixture:
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory(prefix='synthetic-'))).resolve()
        cls.root = root
        cls.texts = [str(i).zfill(6 + i % 7) for i in range(N)]
        records = list(cls.texts)
        records.insert(17, records[0])
        records.append(records[1])
        with patch('test_l3_wemm_stream.envelope', separate):
            cls.ref, args, _ = base(root, records)
        for file in ('gpu0.lock', 'supply.lock'):
            (root / file).touch()
        (root / 'tmp').mkdir()
        cls.run_id = 'ti3501'
        code = root / 'code' / cls.run_id
        code.mkdir()
        stack.enter_context(patch('l3_dense_admit.contract', return_value=cls.ref.spec))
        stack.enter_context(patch('l3_dense_admit.sources'))
        stack.enter_context(patch.object(first, 'PILOT', args[1]))
        stack.enter_context(patch('l3_wemm_cost.shutil.disk_usage',
                                  return_value=SimpleNamespace(free=64 * GIB)))
        cls.report = review(*args)
        cls.doc = dict(run=cls.run_id, cpu=2, package=admit.package(code), inventory=args[2],
                       pilot=args[3], waits=args[4], review=first.fixed(cls.report))
        cls.logs = root / 'logs'
        cls.pin = save(cls.logs / 'ti3501.plan.json', cls.doc)
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (scripts, scripts.parent / 'tests'))))
        cmd = [sys.executable, '-B', '-u', '-c', CHILD, cls.run_id, cls.pin, cls.fault, 'start']
        with subprocess.Popen(cmd, cwd=root, env=env, stderr=subprocess.PIPE) as proc:
            try:
                wait = observe(root, cls.run_id, proc)
            except ValueError as exc:
                trace = proc.stderr.read().decode()
                log = cls.logs / 'ti3501.log'
                if log.exists():
                    trace += log.read_text()
                if cls.fault == 'none' or 'injected interruption' not in trace:
                    raise AssertionError(trace[-2400:]) from exc
                return
        cls.out = root / 'results' / cls.run_id
        cls.witnesses = (digest(cls.out / 'receipt.json'),
                         digest(cls.logs / 'ti3501.exit.json'), wait)


class Custody(RunFixture, unittest.TestCase):
    fault = 'none'

    def audit(self):
        return first.audit(self.root, self.run_id, self.pin, self.witnesses, lambda: None)

    def test_accept(self):
        part, info = self.audit()
        self.assertFalse(info['authorized'])
        self.assertEqual(len(info['window_residuals_s']), 18)
        self.assertEqual(part.record['rows'], 8192)
        evidence = sha256()
        for a, b in part.record['ranges']:
            data = np.load(part.folder / f'document-{a:07d}.npy', allow_pickle=False)
            self.assertEqual(data.tobytes(), oracle(self.texts[a:b]).tobytes())
            evidence.update(data)
        self.assertEqual(sum(b - a for a, b in part.record['ranges']), 8192)
        print('First segment', evidence.hexdigest(), 'over screen', info['over_screen'])

    def test_vector_bit(self):
        part, _ = self.audit()
        path = part.folder / 'document-0000000.npy'
        raw = path.read_bytes()
        try:
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 128]))
            # A checksummed timing table is not an independent acceptance.
            first_observation(self.ref, self.report, part, 60.)
            with self.assertRaisesRegex(ValueError, 'Continuation checksum'):
                self.audit()
        finally:
            path.write_bytes(raw)

    def test_repeat_or_drift(self):
        other = self.root / 'results' / 'ti3502'
        other.mkdir()
        bogus = Teacher(None, None, None, None)
        args = self.root, other, self.pin, self.ref, self.report, bogus
        with self.assertRaisesRegex(ValueError, 'prerequisites'):
            first.produce(*args, dict(self.ref.teacher, warmup='e' * 64), lambda: None)
        with self.assertRaises(FileExistsError):
            first.produce(*args, self.ref.teacher, lambda: None)
        self.assertFalse((other / 'vectors').exists())
        self.assertEqual(first.claim_path(self.root, self.ref),
                         first.claim_path(self.root, self.ref._replace(anchor='9' * 64)))

    def test_baseline(self):
        changed = deepcopy(self.report)
        changed['compute']['reference_s'] *= 2
        with self.assertRaisesRegex(ValueError, 'Pilot review'):
            first.parents(self.root, dict(self.doc, review=first.fixed(changed)))
        self.assertEqual(first.fixed(self.report), first.fixed(dict(self.report, free_bytes=1)))
        with self.assertRaisesRegex(ValueError, 'Supervisor exit witness'):
            first.parents(self.root, dict(self.doc, waits=['0' * 64, '1' * 64]))

    def test_terminal(self):
        for path in (self.logs / 'ti3501.wait.json', self.logs / 'ti3501.exit.json',
                     self.out / 'receipt.json', self.out / 'lock.json'):
            raw = path.read_bytes()
            try:
                path.unlink()
                with self.assertRaises(ValueError):
                    self.audit()
            finally:
                path.write_bytes(raw)

    def test_windows(self):
        path = self.out / 'vectors/document-0000000.json'
        raw = path.read_bytes()
        try:
            path.write_bytes(raw + b' ')
            with self.assertRaises(ValueError):
                self.audit()
        finally:
            path.write_bytes(raw)

    def test_accounting(self):
        data, status = first.terminal(self.root, self.doc, self.pin, self.witnesses)
        for bad in (dict(reserved=1), dict(peak_cuda=23 * GIB), dict(initial_ram=30 * GIB),
                    dict(free_cuda=0), dict(min_ram=7 * GIB), dict(samples=True),
                    dict(min_disk=15 * GIB), dict(load_s=float('nan')), dict(elapsed=.0001)):
            with self.assertRaises(ValueError):
                first.resources(dict(data, **bad), status, self.report)
        with self.assertRaises(ValueError):
            first.resources(data, dict(status, start=0.), self.report)


class Interrupted(RunFixture, unittest.TestCase):
    fault = 'interrupt'

    def test_failed_worker(self):
        log = self.root / 'logs'
        out = self.root / 'results' / self.run_id
        wait = json.loads((log / 'ti3501.wait.json').read_bytes())
        status = json.loads((log / 'ti3501.exit.json').read_bytes())
        self.assertNotEqual(wait['returncode'], 0)
        self.assertNotEqual(status['code'], 0)
        self.assertTrue(first.claim_path(self.root, self.ref).is_file())
        self.assertTrue((out / 'failure.json').is_file())
        self.assertFalse((out / 'done.json').exists())
        self.assertEqual(len(list((out / 'vectors').glob('*.npy'))), 1)
        with self.assertRaises(ValueError):
            first.terminal(self.root, self.doc, self.pin, ('a', 'b', 'c'))
