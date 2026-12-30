"""Actual two-process successor; only synthetic documents, teacher and hardware."""

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import l3_dense_admit as admit
from l3_dense_batches import paired
from l3_dense_inventory import Source
import l3_dense_job as pilot
from l3_dense_teacher import Teacher
from l3_supply_run import encode, save, sha
from l3_train_guard import GIB, digest
import l3_wemm_first as first
import l3_wemm_follow as job
import l3_wemm_successor as successor
from l3_wemm_stream import seal
from test_l3_wemm_first import RunFixture
from test_l3_wemm_stream import capture, forward, oracle


# An additional full window after the first extension makes a shorter
# retry a genuinely valid (but overlapping) range, not an empty one.
N = 33 * 512 + 369


def timings(i, *args):
    # The old fixture intentionally exceeds its screen. Use timed fake
    # pilot arms here, not a bypass of the measured first comparison.
    clock = iter((0., .4, 1., 1.6) if i % 2 else (0., .6, 1., 1.4))
    return paired(i, *args, clock=lambda: next(clock))


def synthetic_capture(*args):
    return dict(capture(*args), wall_seconds=30.)


@contextmanager
def locks(root):
    with (root / 'gpu0.lock').open('rb') as gpu, (root / 'supply.lock').open('rb') as work:
        pair = gpu.fileno(), work.fileno()
        pilot.retained(pair)
        yield pair


def child():
    root = Path.cwd()
    run, pin, fault, mode, *args = sys.argv[1:]
    assert root.name.startswith('synthetic-') and run.startswith('tj35')
    job.ROOT = root
    pilot.LOCKS = (root / 'gpu0.lock', root / 'supply.lock')
    job.idle = job.offline = lambda: None
    job.available = lambda doc: (64 * GIB, 40 * GIB)
    job.gpu = lambda q: ''
    job.sources = admit.sources = lambda path: None
    first.PILOT = admit.package(root / 'code/th3501')
    successor.FIRST = admit.package(root / 'code/ti3501')
    os.sched_getaffinity = lambda pid: {2}
    doc = successor.plan(root, run, pin)
    if mode == 'start':
        import l3_train_guard
        l3_train_guard.ROOT = root
        spawn = subprocess.Popen

        def launch(cmd, **kwargs):
            assert cmd[4:7] == ['work', run, pin]
            assert kwargs['env']['CUDA_VISIBLE_DEVICES'] == '0'
            assert kwargs['env']['HF_HUB_OFFLINE'] == '1'
            kwargs.pop('preexec_fn')
            kwargs['env']['PYTHONPATH'] = os.environ['PYTHONPATH']
            return spawn([sys.executable, '-B', '-u', '-c', CHILD, run, pin, fault,
                          'work', *cmd[7:]], **kwargs)

        monitor = job.monitor

        def after_exit(*args):
            monitor(*args)
            if fault == 'late':
                raise OSError('late supervisor failure')

        with locks(root) as pair, patch('subprocess.Popen', launch), patch.object(
                job, 'monitor', after_exit):
            job.supervise(doc, pin, pair)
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

    def visit(texts, role):
        seen.extend(map(int, texts))
        return forward(texts, role)

    def load(model):
        assert fault != 'duplicate', 'Teacher loaded twice'
        sys.modules['torch'] = SimpleNamespace(cuda=cuda)
        return Teacher(visit, lambda: None, None, None), meta

    with (patch('l3_dense_teacher.load', load),
          patch('l3_wemm_cost.shutil.disk_usage', return_value=SimpleNamespace(free=64 * GIB))):
        job.worker(doc, pin, owner, (a, b))
    assert sorted(seen) == list(range(16384, N))


CHILD = 'from test_l3_wemm_successor import child; child()'


class Fixture(RunFixture, unittest.TestCase):
    fault = 'none'
    next_run = 'tj3501'

    @classmethod
    def setUpClass(cls):
        with (patch('test_l3_wemm_first.N', N),
              patch('test_l3_wemm_stream.faster', timings),
              patch('test_l3_wemm_stream.capture', synthetic_capture)):
            super().setUpClass()
        root = cls.root
        cls.enterClassContext(patch.object(successor, 'FIRST', cls.doc['package']))
        cls.enterClassContext(patch.object(pilot, 'LOCKS', (root / 'gpu0.lock',
                                                            root / 'supply.lock')))
        prior = [cls.run_id, cls.pin, *cls.witnesses]
        with locks(root) as pair:
            cls.proposed = successor.proposal(root, prior, lambda: pilot.retained(pair))

    @classmethod
    def launch(cls, run, fault):
        root, logs = cls.root, cls.logs
        code = root / 'code' / run
        code.mkdir()
        doc = dict(cls.proposed, run=run, package=admit.package(code), cpu=2)
        pin = save(logs / (run + '.plan.json'), doc)
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (scripts, scripts.parent / 'tests'))))
        cmd = [sys.executable, '-B', '-u', '-c', CHILD, run, pin, fault, 'start']
        with subprocess.Popen(cmd, cwd=root, env=env, stderr=subprocess.PIPE) as proc:
            try:
                wait = successor.observe(root, run, proc)
            except ValueError as exc:
                trace = proc.stderr.read().decode()
                log = logs / (run + '.log')
                if log.exists():
                    trace += log.read_text()
                if fault == 'none':
                    raise AssertionError(trace[-1600:]) from exc
                wait = digest(logs / (run + '.wait.json'))
                if fault == 'duplicate':
                    assert 'FileExistsError' in trace and '.claim.json' in trace, trace[-900:]
                    return None
            else:
                assert fault == 'none'
        witnesses = digest(root / 'results' / run / 'receipt.json'), digest(
            logs / (run + '.exit.json')), wait
        return doc, pin, witnesses

    def audit(self, witnesses=None):
        _, pin, original = self.follow
        with locks(self.root) as pair:
            return successor.audit(self.root, self.next_run, pin, witnesses or original,
                                   lambda: pilot.retained(pair))


class Closed(Fixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.follow = cls.launch(cls.next_run, 'none')

    def test_signed_tail(self):
        parts, info = self.audit()
        self.assertFalse(info['authorized'])
        self.assertEqual(info['rows'], 881)
        self.assertEqual(parts[1].record['ranges'], [[16384, 16896], [16896, N]])
        sealed = seal(self.ref, parts, lambda: None)
        # A logical block is not a batching instruction. The first three
        # independently sorted physical windows must retain their neighbors.
        head = np.concatenate([oracle(self.texts[a:b]) for a, b in
                               ((0, 32), (32, 256), (256, 512))])
        self.assertNotEqual(sha(head), sha(oracle(self.texts[:512])))
        expected = [sha(head)] + [
            sha(oracle(self.texts[a:a + 512])) for a in range(512, N, 512)]
        self.assertEqual(sealed['vectors'], expected)
        self.assertEqual(sealed['rows'], N + 2)
        self.assertLess(sum(x.stat().st_size for x in self.root.rglob('*.npy')), 400 * 2**20)

    def test_changed_witness(self):
        doc, pin, marks = self.follow
        for i in range(3):
            changed = list(marks)
            changed[i] = '4' * 64
            with self.assertRaisesRegex(ValueError, 'Independent pins'):
                self.audit(changed)
        wait = self.logs / 'ti3501.wait.json'
        tmp = wait.with_suffix('.missing')
        wait.rename(tmp)
        try:
            with self.assertRaisesRegex(ValueError, 'File'):
                successor.plan(self.root, doc['run'], pin)
        finally:
            tmp.rename(wait)

    def test_coverage_and_provenance(self):
        doc, pin, _ = self.follow
        stop = self.logs / 'ti3501.stop'
        stop.touch()
        try:
            with self.assertRaisesRegex(ValueError, 'Output set'):
                successor.plan(self.root, doc['run'], pin)
        finally:
            stop.unlink()
        with locks(self.root) as pair:
            with self.assertRaises(BlockingIOError), locks(self.root):
                self.fail('Acquired competing writer')
            for key in ('request', 'floor', 'window_residuals_s'):
                bad = deepcopy(doc)
                if key == 'request':
                    bad['budget']['request'][0] = 'a' * 64
                elif key == 'floor':
                    bad['budget']['floor'] -= 1
                else:
                    bad['audit'][key][0] += .01
                with self.assertRaisesRegex(ValueError, 'Request drift|Review drift'):
                    successor.reopen(self.root, bad, lambda: pilot.retained(pair))

    def test_altered_bytes(self):
        for run, start in (('ti3501', 0), ('tj3501', 16384)):
            path = self.root / 'results' / run / 'vectors' / f'document-{start:07d}.npy'
            raw = path.read_bytes()
            try:
                path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 128]))
                with self.assertRaisesRegex(ValueError, 'Continuation checksum'):
                    self.audit()
            finally:
                path.write_bytes(raw)

    def test_budget(self):
        _, actual, status = successor.previous(self.root, self.proposed['prior'])
        audit = self.proposed['audit']
        pick = successor.choose(2301297, actual, status, audit)
        self.assertEqual(pick['request'][1:], [18, 34])
        self.assertEqual(pick['rows'], 8192)
        self.assertEqual(pick['outstanding'], 2284913)
        self.assertEqual(pick['floor'], 16 * GIB + 2284913 * 16384)
        # Keep the clipping test independent of machine load.
        actual = dict(actual, cpu_s=.125, admit_s=.125)
        audit = dict(audit, audit_s=.125, window_residuals_s=[.01] * 18)
        status = dict(status, end=status['start'] + sum(actual['output']['windows_s']) + .125)
        for key in ('cpu_s', 'admit_s'):
            tiny = dict(actual, **{key: 7198.})
            short = successor.choose(2301297, tiny, status, audit)
            self.assertLess(short['rows'], 8192)
            self.assertEqual(short['rows'] % 512, 0)
            with self.assertRaisesRegex(ValueError, 'No feasible'):
                successor.choose(2301297, dict(actual, **{key: 7199.99}), status, audit)
        with self.assertRaisesRegex(ValueError, 'First over'):
            successor.choose(N, actual, status, dict(audit, over_screen=True))
        with self.assertRaisesRegex(ValueError, 'Window residuals'):
            successor.choose(N, actual, status, dict(audit, window_residuals_s=[-1.] * 18))

    def test_review_window(self):
        doc, _, _ = self.follow
        _, _, status = successor.previous(self.root, doc['prior'])
        run = 'tj3503'
        (self.root / 'code' / run).mkdir()
        bad = dict(doc, run=run, reviewed=status['end'])
        pin = save(self.logs / (run + '.plan.json'), bad)
        with self.assertRaisesRegex(ValueError, 'Review chronology'):
            successor.plan(self.root, run, pin)

    def test_preload_guard(self):
        doc, _, _ = self.follow
        stop = self.logs / 'ti3501.stop'
        with (patch.object(job, 'ROOT', self.root), locks(self.root) as pair,
              patch.object(job, 'available', return_value=(64 * GIB, 40 * GIB)),
              patch('l3_dense_teacher.load') as load):
            for fault in ('stop', 'owner', 'deadline'):
                state = dict(owner=os.getppid(), deadline=time.monotonic() + 300)

                def interrupt():
                    if fault == 'stop':
                        stop.touch()
                    else:
                        state[fault] = -1

                def guard():
                    return job.live(doc, pair, **state)[0]

                try:
                    guard()
                    why = 'First stopped' if fault == 'stop' else 'Supervision'
                    with patch.object(job, 'idle', interrupt), self.assertRaisesRegex(
                            ValueError, why):
                        job.load_checked(doc, guard)
                    load.assert_not_called()
                finally:
                    stop.unlink(missing_ok=True)

    def test_bounds(self):
        doc, pin, _ = self.follow
        with (patch.object(job, 'ROOT', self.root), patch.object(job, 'sources'),
              patch.object(os, 'sched_getaffinity', return_value={2}, create=True),
              patch.object(job, 'available', return_value=(doc['budget']['floor'] - 1, 40 * GIB)),
              locks(self.root) as pair):
            with self.assertRaisesRegex(ValueError, 'payload'):
                job.supervise(doc, pin, pair)
            proc = SimpleNamespace(pid=90, poll=lambda: None,
                                   wait=lambda **_: (_ for _ in ()).throw(
                                       subprocess.TimeoutExpired('child', 5)))
            for start, why in ((time.monotonic() - 7201, 'Deadline'), (time.monotonic(), 'Contention')):
                with patch.object(job, 'gpu', return_value='99'), self.assertRaisesRegex(
                        ValueError, why):
                    job.monitor(proc, doc, pin, pair, start)
            polls = iter((None, 0))
            proc = SimpleNamespace(pid=90, poll=lambda: next(polls), wait=lambda **_: 0)
            with patch.object(job, 'gpu', return_value='99'), self.assertRaisesRegex(
                    ValueError, 'Final contention'):
                job.monitor(proc, doc, pin, pair, time.monotonic())


class Failure(Fixture):
    def test_late_failure(self):
        self.follow = self.launch(self.next_run, 'late')
        doc, pin, marks = self.follow
        out = self.root / 'results' / doc['run']
        self.assertTrue((out / 'done.json').is_file())
        status = json.loads((self.logs / 'tj3501.exit.json').read_bytes())
        self.assertEqual((status['code'], status['cause']), (0, 'OSError'))
        with self.assertRaisesRegex(ValueError, 'First exit'):
            self.audit()
        mark = successor.stamp(self.root, self.ref, 18)
        self.assertEqual(mark, successor.stamp(self.root, self.ref._replace(anchor='a' * 64), 18))
        self.assertEqual(json.loads(mark.read_bytes())['plan'], pin)
        self.assertIsNone(self.launch('tj3502', 'duplicate'))
        self.assertFalse((self.root / 'results/tj3502/vectors').exists())
        shorter = deepcopy(doc)
        shorter['budget']['request'][2] -= 1
        shorter['budget']['rows'] = 512
        self.assertEqual(shorter['budget']['request'][1:], [18, 19])
        shortened = sha(encode(shorter))
        part = SimpleNamespace(pin=shorter['budget']['request'][0], record={'end': 18})
        with self.assertRaises(FileExistsError):
            successor.produce(self.root, shorter, shortened, self.ref, part,
                              lambda: self.fail('Duplicate forward'), lambda: None)
