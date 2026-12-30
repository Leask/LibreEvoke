"""Exercise real subprocesses, inherited locks and synthetic terminals only."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import l3_accept_job as job
import l3_accept_verify as evidence
from l3_supply_run import encode, sha
from l3_train_guard import digest
from test_l3_accept_handoff import build, synthetic


CHILD = """
import os
from pathlib import Path
import resource
import sys

import l3_accept_job as job
import l3_dense_job as inherited
import l3_train_replay as replay
from test_l3_accept_handoff import synthetic

mode, run, pin, core, owner, first, second, *pins = sys.argv[1:]
root = Path.cwd()
assert mode == 'work' and os.getppid() == int(owner)
job.ROOT = root
job.package = lambda: pin
job.health = lambda *a: None
job.offline = lambda: None
inherited.LOCKS = (root / 'gpu0.lock', root / 'supply.lock')
os.sched_getaffinity = lambda pid: {int(core)}
os.nice = lambda n: 15
cap = job.evidence.limits(run)[0]
resource.setrlimit(resource.RLIMIT_CPU, (cap, cap + 1))
original = job.run_stage

def stage(*args):
    with synthetic(root):
        if run == 'ty3602':
            finish = replay.Replay.finish
            def drift(*args):
                return dict(finish(*args), support_drift=1, needs_review=True)
            replay.Replay.finish = drift
        return original(*args)

job.run_stage = stage
job.worker(run, pin, int(core), int(owner), (int(first), int(second)), pins)
"""


class Process(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.root = root
        self.pins, self.blob = build(root)
        stack.enter_context(synthetic(root))
        (root / 'tmp').mkdir()
        self.pin = sha(encode({}))
        self.paths = (root / 'gpu0.lock', root / 'supply.lock')
        self.locks = tuple(stack.enter_context(p.open('xb')).fileno() for p in self.paths)
        tests = Path(__file__).resolve().parent
        spawn = subprocess.Popen

        def launch(cmd, **kwargs):
            self.assertEqual(kwargs['pass_fds'], self.locks)
            env = kwargs['env']
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '-1')
            self.assertEqual(env['HF_MODULES_CACHE'], env['TMPDIR'])
            env['PYTHONPATH'] = os.pathsep.join([str(tests.parent / 'scripts'), str(tests)])
            argv = [sys.executable, '-B', '-u', '-c', CHILD, *cmd[4:]]
            return spawn(argv, **kwargs)

        for target, value in [
                ('l3_accept_job.ROOT', root), ('l3_train_guard.ROOT', root),
                ('l3_dense_job.LOCKS', self.paths), ('l3_accept_job.package', lambda: self.pin),
                ('l3_accept_job.health', lambda *a, **k: None),
                ('l3_accept_job.offline', lambda: None),
                ('os.sched_getaffinity', lambda pid: {2}), ('subprocess.Popen', launch)]:
            stack.enter_context(patch(target, value, create=True))

    def invoke(self, run, pins):
        (self.root / 'code' / run).mkdir()
        log = self.root / 'logs' / (run + '.log')
        try:
            job.supervise(run, self.pin, 2, self.locks, pins)
        except ValueError as exc:
            self.fail(f'{exc}: {log.read_text()[-1200:]}')
        status = log.with_suffix('.exit.json')
        end = json.loads(status.read_bytes())
        self.assertNotEqual(end['pid'], os.getpid())
        self.assertEqual(end['log_sha256'], digest(log))
        out = self.root / 'results' / run
        return [digest(out / 'receipt.json'), digest(status)]

    def test_two_process_handoff(self):
        tx = self.invoke('tx3601', self.pins)
        pins = [*self.pins, 'tx3601', *tx, sha(self.blob)]
        prior = self.root / 'results/tx3601/prior.npz'
        self.assertEqual(prior.read_bytes(), self.blob)
        for run in ('ta3103', 'tb3101'):
            path = self.root / 'results' / run
            path.rename(path.with_suffix('.unavailable'))
        ty = self.invoke('ty3601', pins)
        args = self.root, 'ty3601', self.pin, pins, *ty
        self.assertEqual(evidence.verified(*args)['replay']['positions'], 3329)
        drift = self.invoke('ty3602', pins)
        result = evidence.terminal(self.root, 'ty3602', self.pin, pins, *drift)
        self.assertEqual(result['decision'], 'review_drift')
        with self.assertRaisesRegex(ValueError, 'Review drift'):
            evidence.verified(self.root, 'ty3602', self.pin, pins, *drift)
        with self.assertRaisesRegex(ValueError, 'Existing job'):
            job.supervise('ty3601', self.pin, 2, self.locks, pins)
        for i in (3, 4, 5):
            wrong = list(pins)
            wrong[i] = 'b' * 64
            with self.assertRaises(ValueError):
                evidence.bridge(self.root, self.pin, wrong)
        prior.write_bytes(self.blob[:-1])
        with self.assertRaisesRegex(ValueError, 'Projection pin'):
            evidence.verified(*args)
        prior.write_bytes(self.blob)
        log = self.root / 'logs/tx3601.log'
        original = log.read_bytes()
        log.write_bytes(original + b'x')
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            evidence.verified(*args)
        log.write_bytes(original)
        (self.root / 'code/ty3601/extra').touch()
        with self.assertRaisesRegex(ValueError, 'Receipt'):
            evidence.verified(*args)
        (self.root / 'logs/tx3601.exit.json').rename(self.root / 'interrupted')
        with self.assertRaisesRegex(ValueError, 'File path'):
            evidence.bridge(self.root, self.pin, pins)

    def test_failed_input_preserved(self):
        with self.assertRaisesRegex(ValueError, 'Job failure'):
            job.supervise('tx3601', self.pin, 2, self.locks, [self.pins[0], 'f' * 64])
        out = self.root / 'results/tx3601'
        self.assertEqual({p.name for p in out.iterdir()}, {'lock.json', 'failure.json'})
        log = self.root / 'logs/tx3601.log'
        self.assertIn('Terminal pin', log.read_text())
        end = json.loads(log.with_suffix('.exit.json').read_bytes())
        self.assertNotEqual(end['code'], 0)
        self.assertEqual(end['log_sha256'], digest(log))

    def test_contention(self):
        job.retained(self.locks)
        with self.paths[1].open('rb') as other:
            with self.assertRaises(BlockingIOError):
                job.supervise('tx3601', self.pin, 2, (self.locks[0], other.fileno()), self.pins)
        self.assertFalse((self.root / 'tmp/tx3601').exists())
        self.assertFalse((self.root / 'logs/tx3601.log').exists())
