"""Run real local wait, supervisor and worker processes on synthetic data."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import l3_query_corpus as consumer
import l3_stage_wait as stage
from l3_supply_run import encode, sha
from l3_wemm_stream import outer_exit
from test_l3_accept_handoff import build, synthetic


# Host/device setup is simulated. The two actual supervisors still launch and
# wait on their own worker, passing both descriptors and writing all records.
SUPERVISOR = """
from pathlib import Path
import os
import subprocess
import sys
from unittest.mock import patch

import l3_accept_job as accept
import l3_dense_job as dense
import l3_dense_admit as admit
import l3_train_guard as guard
import test_l3_accept_process as projection
import test_l3_pilot_process as mapping
from test_l3_accept_handoff import synthetic

mode, run, pin, core, *args = sys.argv[1:]
root = Path.cwd()
assert mode == 'start' and os.getppid() == int(os.environ['TEST_PARENT'])
job = dense if run.startswith('tg') else accept
dense.LOCKS = root.parent / 'L2/gpu0.lock', root / 'supply.lock'
job.ROOT = guard.ROOT = root
job.health = lambda *a, **kw: None
job.offline = lambda: None
admit.sources = lambda path: None
job.package = lambda: pin
os.sched_getaffinity = lambda pid: {int(core)}
spawn = subprocess.Popen

def child(cmd, **kwargs):
    env = kwargs['env']
    assert env['CUDA_VISIBLE_DEVICES'] == '-1'
    env['PYTHONPATH'] = os.environ['PYTHONPATH']
    env['SYNTHETIC_TESTS'] = str(Path(mapping.__file__).parent)
    main, extra = projection.CHILD, []
    if job is dense:
        main, extra = mapping.CHILD, ['0']
        kwargs.pop('preexec_fn')
    argv = [sys.executable, '-B', '-u', '-c', main, *cmd[4:], *extra]
    return spawn(argv, **kwargs)

with dense.LOCKS[0].open('rb') as a, dense.LOCKS[1].open('rb') as b:
    with synthetic(root), patch('subprocess.Popen', child):
        job.supervise(run, pin, int(core), (a.fileno(), b.fileno()), args)
"""


class Custody(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(TemporaryDirectory())).resolve()
        root = self.root = base / 'L3'
        root.mkdir()
        self.te, self.blob = build(root)
        stack.enter_context(synthetic(root))
        for name in ('L2/code/d8803', 'L1/text-v1/pkg', 'L3/tmp'):
            (base / name).mkdir(parents=True)
        (base / 'L2/gpu0.lock').touch()
        # The existing synthetic worker refers to the same inode inside its cwd.
        os.link(base / 'L2/gpu0.lock', root / 'gpu0.lock')
        (root / 'supply.lock').touch()
        for name in ('tx3601', 'ty3601', 'ty3602', 'tg3501', 'th3501'):
            (root / 'code' / name).mkdir()
        for name in ('u3001', 'e3001'):
            path = root / 'results' / name
            path.mkdir()
            (path / 'receipt.json').write_bytes(b'{}')
        self.pin = sha(encode({}))
        for key in ('ACCEPT', 'DENSE', 'CENSUS', 'LEXICAL', 'REFERENCE'):
            stack.enter_context(patch.object(stage, key, self.pin))
        stack.enter_context(patch.object(consumer, 'PACKAGE', self.pin))
        stack.enter_context(patch('os.sched_getaffinity', return_value={2}, create=True))
        self.spawn = subprocess.Popen
        self.started = []

    def supervise(self, cmd, *, cwd, env, stdin):
        run = cmd[7]
        self.assertEqual(cmd[6:10], ['start', run, self.pin, '2'])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(env['PYTHONPATH'].split(os.pathsep), stage.layout(cwd, run))
        self.assertFalse((cwd / 'tmp' / run).exists())
        tests = Path(__file__).resolve().parent
        env.update(PYTHONPATH=os.pathsep.join((str(tests.parent / 'scripts'), str(tests))),
                   TEST_PARENT=str(os.getpid()), TMPDIR=str(cwd / 'tmp'))
        argv = [sys.executable, '-B', '-u', '-c', SUPERVISOR, *cmd[6:]]
        proc = self.spawn(argv, cwd=cwd, env=env, stdin=stdin)
        self.started.append(proc.pid)
        return proc

    def invoke(self, name, args):
        with patch('subprocess.Popen', self.supervise):
            try:
                row = stage.launch(self.root, name, 2, args)
            except ValueError as exc:
                log = self.root / 'logs' / (name + '.log')
                self.fail(f'{exc}: {log.read_text()[-900:] if log.is_file() else name}')
        self.assertEqual(row['supervisor'], self.started[-1])
        self.assertNotEqual(row['supervisor'], os.getpid())
        doc = self.root / 'results' / name / 'receipt.json'
        self.assertNotEqual(json.loads(doc.read_bytes())['pid'], row['supervisor'])
        return [name, stage.digest(doc), row['exit_sha256']], row

    def replay(self, run):
        tx, first = self.invoke('tx3601', self.te)
        pins = [*self.te, *tx, sha(self.blob)]
        ty, second = self.invoke(run, [*pins, first['wait_sha256']])
        data = (self.root / 'results' / run / 'receipt.json').read_bytes()
        audit = sha(encode(json.loads(data)['result']['audit']))
        waits = first['wait_sha256'], second['wait_sha256']
        return pins, [*ty, *waits, audit]

    def test_three_actual_supervisors_and_both_readers(self):
        pins, args = self.replay('ty3601')
        name, receipt, exit_pin, *proof = args
        with stage.review(self.root):
            record = consumer.Proof(name, pins, receipt, exit_pin, *proof)
            self.assertFalse(consumer.accepted(self.root, record)['scored'])
        for i in (3, 4, 5):
            bad = args.copy()
            bad[i] = '0' * 64
            with self.assertRaises(ValueError):
                stage.launch(self.root, 'tg3501', 2, bad)
        tg, witness = self.invoke('tg3501', args)
        pilot = [*tg, witness['wait_sha256'], witness['launch_sha256']]
        with stage.review(self.root):
            doc = outer_exit(self.root, self.pin, tg, witness['wait_sha256'])
            self.assertEqual(doc['result']['source']['rows'], 16500)
            self.assertEqual(stage.admit(self.root, 'th3501', pilot), tg)
        with patch.object(stage, 'idle', side_effect=ValueError('GPU busy')):
            with self.assertRaisesRegex(ValueError, 'GPU busy'):
                stage.launch(self.root, 'th3501', 2, pilot)
        with patch.object(stage, 'idle'), patch('subprocess.Popen') as start:
            with patch.object(stage, 'observe', return_value={}):
                stage.launch(self.root, 'th3501', 2, pilot)
            self.assertEqual(start.call_args.args[0][10:], tg)
        self.assertEqual(len(self.started), 3)

    def test_exit_zero_drift_blocks_inventory(self):
        _, args = self.replay('ty3602')
        with self.assertRaisesRegex(ValueError, 'Review drift'):
            stage.launch(self.root, 'tg3501', 2, args)
        self.assertFalse((self.root / 'logs/tg3501.launch.json').exists())

    def test_preflight_does_not_spawn(self):
        def refuse(reason, args):
            with patch('subprocess.Popen') as start:
                with self.assertRaisesRegex((ValueError, FileExistsError), reason):
                    stage.launch(self.root, 'tx3601', 2, args)
                start.assert_not_called()

        refuse('Approval count', [])
        refuse('Approval format', ['../', self.te[1]])
        refuse('Terminal pin', ['0' * 64, self.te[1]])
        with stage.review(self.root), self.assertRaises(BlockingIOError):
            stage.launch(self.root, 'tx3601', 2, self.te)
        claim = self.root / 'logs/tx3601.launch.json'
        self.assertFalse(claim.exists())
        claim.touch()
        refuse('exists', self.te)
        (self.root / 'logs/tx3601.wait.json').touch()
        refuse('Prior attempt', self.te)
        (self.root / 'code/tf3001/changed').touch()
        refuse('Package', self.te)
        (self.root / 'logs/te3301.stop').touch()
        refuse('Stop', self.te)

    def test_nonzero_or_missing_exit_is_recorded_once(self):
        for run, code in [('tx3601', 0), ('ty3601', 7)]:
            p = self.spawn([sys.executable, '-I', '-B', '-c', f'raise SystemExit({code})'])
            with self.assertRaisesRegex(ValueError, 'did not finish'):
                stage.observe(self.root, run, p)
            path = self.root / 'logs' / (run + '.wait.json')
            row = dict(run=run, supervisor=p.pid, returncode=code, exit_sha256=None)
            self.assertEqual(path.read_bytes(), encode(row) + b'\n')
            with self.assertRaises(FileExistsError):
                stage.observe(self.root, run, p)

    def test_foreign_exit_refused_even_with_matching_file_hash(self):
        path = self.root / 'logs/tx3601.exit.json'
        stage.save(path, dict(run='tx3601', cause=None, supervisor=-1, code=0))
        proc = self.spawn([sys.executable, '-I', '-B', '-c', 'pass'])
        with self.assertRaisesRegex(ValueError, 'Wait evidence'):
            stage.observe(self.root, 'tx3601', proc)

    def test_strict_gpu_admission(self):
        for stats, users in [('256,0,23000', ''), ('0,6,23000', ''), ('0,0,21504', ''),
                             ('0,0,23000', '77')]:
            with patch('subprocess.check_output', side_effect=[stats, users]):
                with self.assertRaisesRegex(ValueError, 'GPU busy'):
                    stage.idle()
        with patch('subprocess.check_output', side_effect=['255,5,21505', '']):
            stage.idle()
