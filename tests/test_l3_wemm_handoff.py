"""Serial tx -> ty -> tg -> th -> ti rehearsal; no GPU, model or real inputs."""

from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import l3_dense_admit as dense
from l3_dense_inventory import Source
import l3_dense_job as job
import l3_dense_teacher as teacher
import l3_stage_pilot as pilot
import l3_stage_wait as stage
import l3_train_guard as guard
import l3_wemm_first as first
import l3_wemm_handoff as gate
import l3_wemm_job as producer
import test_l3_stage_wait as fixture
from test_l3_stage_pilot import replaced
from test_l3_wemm_rechecks import meter
from test_l3_wemm_stream import forward, oracle


MODULE = 'test_l3_wemm_handoff'
CHILD = 'from ' + MODULE + ' import simulate; simulate()'
GIB = 2 ** 30


def source(root):
    doc = json.loads((root / 'results/tg3501/receipt.json').read_bytes())
    return Source(**doc['result']['source'])


def simulate():
    """Keep the th supervisor, inherited descriptors, worker, tests and capture."""
    mode, name, pin, core, *args = sys.argv[1:]
    root = Path.cwd()
    assert root.name == 'synthetic-l3' and name == 'th3501' and core == '2'
    job.ROOT = guard.ROOT = root
    job.LOCKS = root / 'gpu0.lock', root / 'supply.lock'
    job.health = lambda *a, **k: None
    job.offline = lambda: None
    job.package = lambda: pin
    job.gpu = lambda q: {'gpu=name': '3090', 'gpu=memory.free': '23000'}.get(q, '')
    dense.sources = lambda path: None
    os.sched_getaffinity = lambda pid: {2}
    if mode == 'start':
        spawn = subprocess.Popen

        def worker(cmd, **kwargs):
            assert cmd[4:8] == ['work', name, pin, core]
            kwargs.pop('preexec_fn')
            kwargs['env']['PYTHONPATH'] = os.environ['PYTHONPATH']
            return spawn([sys.executable, '-B', '-u', '-c', CHILD, *cmd[4:]], **kwargs)

        with (job.LOCKS[0].open('rb') as a, job.LOCKS[1].open('rb') as b,
              patch('subprocess.Popen', worker)):
            job.supervise(name, pin, 2, (a.fileno(), b.fileno()), args)
        return

    assert mode == 'work'
    owner, a, b = map(int, args[:3])
    resource.setrlimit(resource.RLIMIT_CPU, (7200, 7201))
    os.nice = lambda n: 15
    job.HERE = Path(__file__).resolve().parent
    spec = source(root)
    dense.contract = lambda *a: spec

    def load(model):
        cuda = SimpleNamespace(is_initialized=lambda: True,
                               max_memory_allocated=lambda: 20 * GIB)
        sys.modules['torch'] = SimpleNamespace(cuda=cuda)
        info = dict(sources=teacher.PINS, versions=teacher.VERSIONS,
                    revision=teacher.REVISION, seed=27001, tf32=False, batch=4,
                    role='document', tokenizer=teacher.TOKENIZER,
                    warmup=hashlib.sha256(b'fixture').hexdigest(),
                    probe=dict(cos_min=1., examples=4, dim=4096, seconds=.001, peak_mib=100))

        def lengths(texts):
            return list(map(len, texts))

        return teacher.Teacher(forward, lambda: None, lengths, lengths), info

    teacher.load = load
    job.worker(name, pin, 2, owner, (a, b), args[3:])


@contextmanager
def counted():
    with meter() as totals:
        yield
    assert totals['attempts'] == totals['passes'] == 1
    assert totals['rows'] == 16500 and totals['mapping_loads'] == 2
    assert totals['th3501'] == 16 and totals['th3501_bytes'] == 8192 * 4096 * 4 + 128 * 16


# Instrument the fresh process without changing the production modules.
FIRST = """
import test_l3_wemm_first as test
test.CHILD = '''from test_l3_wemm_handoff import counted
from test_l3_wemm_first import child
with counted():
    child()
'''
test.child()
"""


class Handoff(unittest.TestCase):
    def test_helpers(self):
        waiter, guardian = gate.helpers()
        self.assertEqual(waiter.DENSE, stage.DENSE)
        self.assertEqual(guardian.WAITER, pilot.WAITER)
        with patch.object(gate, 'PARENT', '0' * 64):
            with self.assertRaisesRegex(ValueError, 'Pilot helper'):
                gate.helpers()


class Continuation(unittest.TestCase):
    def spawn(self, cmd, *, cwd, env, stdin):
        run = cmd[7]
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(cmd[1:5], ['-B', '-s', '-P', '-u'])
        self.assertEqual(cmd[6], 'start')
        self.assertEqual(Path(env['PYTHONPATH'].split(os.pathsep)[0]), cwd / 'code' / run)
        with stage.review(cwd):
            self.assertTrue((cwd / 'logs' / (run + '.launch.json')).is_file())
        if run == 'th3501':
            args = [CHILD, *cmd[6:]]
        else:
            self.assertEqual(run, 'ti3501')
            self.assertEqual(cmd[5], str(cwd / 'code/ti3501/l3_wemm_job.py'))
            self.assertEqual(len(cmd), 9)
            args = [FIRST, run, cmd[8], 'none', 'start']
        tests = Path(__file__).resolve().parent
        env.update(PYTHONPATH=os.pathsep.join([str(tests.parent / 'scripts'), str(tests)]),
                   TMPDIR=str(cwd / 'tmp'))
        proc = self.case.spawn([sys.executable, '-B', '-u', '-c', *args],
                               cwd=cwd, env=env, stdin=stdin)
        self.started[run] = proc.pid
        return proc

    def setUp(self):
        case = self.case = fixture.Custody()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.started = {}
        _, approved = case.replay('ty3601')
        tg, evidence = case.invoke('tg3501', approved)
        self.root = root = case.root.rename(case.root.with_name('synthetic-l3'))
        self.logs = root / 'logs'
        mapping = [*tg, evidence['wait_sha256'], evidence['launch_sha256']]
        with patch.object(stage, 'idle'), patch('subprocess.Popen', self.spawn):
            row = pilot.launch(stage, root, 'th3501', 2, mapping)
        self.assertEqual(row['supervisor'], self.started['th3501'])
        digest = stage.digest(root / 'results/th3501/receipt.json')
        self.proof = [*mapping, 'th3501', digest, row['exit_sha256'],
                      row['wait_sha256'], row['launch_sha256']]
        self.run_id = 'ti3501'
        (root / 'reader').mkdir()
        stack = ExitStack()
        self.addCleanup(stack.close)
        for obj, name, value in (
            (gate, 'HERE', root), (gate, 'READER', case.pin), (gate, 'FIRST', case.pin),
            (first, 'PILOT', case.pin), (dense, 'contract', lambda *a: source(root)),
            (dense, 'sources', lambda path: None), (producer, 'offline', lambda: None),
            (producer, 'idle', lambda: None),
            (producer, 'available', lambda d: (64 * GIB, 40 * GIB)),
        ):
            stack.enter_context(patch.object(obj, name, value))
        stack.enter_context(patch('l3_wemm_cost.shutil.disk_usage',
                                  return_value=SimpleNamespace(free=64 * GIB)))

    def call(self, approved=None, proof=None):
        return gate.execute(stage, pilot, self.root, self.run_id, 2,
                            self.proof if proof is None else proof, approved)

    def test_transfer(self):
        root, logs = self.root, self.logs
        paths = sys.path[:]

        def refuse(reason, approval=None, proof=None, error=ValueError):
            with patch('subprocess.Popen') as spawn, self.assertRaisesRegex(error, reason):
                try:
                    self.call(approval, proof)
                finally:
                    spawn.assert_not_called()
            self.assertFalse(any(logs.glob('ti3501.*')))
            self.assertEqual(paths, sys.path)

        refuse('Decision pin', 'yes')
        refuse('Parent witnesses', proof=self.proof[:-1])
        for index in (3, 4, 8, 9):
            edited = self.proof.copy()
            edited[index] = '0' * 64
            reason = 'Pilot launch' if index < 5 else 'Changed evidence'
            refuse(reason, proof=edited)
        with stage.review(root):
            refuse('.*', error=BlockingIOError)
        stop = logs / 'ty3601.stop'
        stop.touch()
        refuse('Stopped ancestor')
        stop.unlink()
        mark = logs / 'th3501.launch.json'
        changed = json.loads(mark.read_bytes())
        changed['helper'] = pilot.WAITER
        with replaced(mark, stage.encode(changed) + b'\n'):
            refuse('Pilot launch', proof=[*self.proof[:-1], stage.digest(mark)])

        before = set(logs.iterdir())
        with patch('subprocess.Popen') as spawn, patch.object(stage, 'idle') as idle, counted():
            review = self.call()
            idle.assert_not_called()
            spawn.assert_not_called()
        self.assertFalse(review['cost']['authorized'])
        self.assertEqual(before, set(logs.iterdir()))
        self.assertFalse((root / 'code/ti3501').exists())
        decision = review['decision']
        self.assertIsNotNone(decision)
        folder = root / 'code/ti3501'
        folder.mkdir()
        extra = folder / 'extra'
        extra.touch()
        refuse('Bundle', decision)
        extra.unlink()
        refuse('Unapproved', '0' * 64)
        stop = logs / 'tx3601.stop'
        stop.touch()
        refuse('Stopped ancestor', decision)
        stop.unlink()
        with patch('l3_wemm_cost.shutil.disk_usage', return_value=SimpleNamespace(free=16 * GIB)):
            self.assertIsNone(self.call()['decision'])
            refuse('Unapproved', decision)
        with patch.object(producer, 'offline', side_effect=ValueError('Online tracking')):
            refuse('Online tracking', decision)
        with patch.object(producer, 'available', return_value=(64 * GIB, 31 * GIB)):
            refuse('First resources', decision)
        with patch.object(producer, 'available', return_value=(16 * GIB, 40 * GIB)):
            refuse('First resources', decision)
        with patch.object(stage, 'idle', side_effect=ValueError('GPU busy')):
            refuse('GPU busy', decision)

        with (patch.object(stage, 'idle'), patch('subprocess.Popen', self.spawn), counted(),
              patch('l3_wemm_cost.shutil.disk_usage', return_value=SimpleNamespace(free=63 * GIB))):
            row = self.call(decision)
        self.assertEqual(row['supervisor'], self.started[self.run_id])
        self.assertEqual(paths, sys.path)
        self.assertEqual(row['launch_sha256'], stage.digest(logs / 'ti3501.launch.json'))
        pin = row['plan_sha256']
        out = root / 'results' / self.run_id
        witnesses = [stage.digest(out / 'receipt.json'), row['exit_sha256'], row['wait_sha256']]
        with stage.review(root), counted():
            self.assertEqual(first.plan(root, self.run_id, pin), review['binding']['plan'])
            part, info = first.audit(root, self.run_id, pin, witnesses, lambda: None)
        self.assertFalse(info['authorized'])
        self.assertEqual(len(info['window_residuals_s']), 18)
        self.assertEqual(part.record['rows'], 8192)
        checksum = hashlib.sha256()
        for a, b in part.record['ranges']:
            x = np.load(part.folder / f'document-{a:07d}.npy', allow_pickle=False)
            self.assertEqual(x.tobytes(), oracle(list(map(str, range(a, b)))).tobytes())
            checksum.update(x)
        print('First payload', checksum.hexdigest(), 'pilot opens per accepted route', 4)
        with self.assertRaisesRegex(ValueError, 'Prior attempt'):
            self.call(decision)
        self.run_id = 'ti3502'
        self.assertIsNone(self.call()['decision'])
        self.assertFalse(any(logs.glob('ti3502.*')))
