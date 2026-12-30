"""Exercise both inherited file descriptors and the actual supervisor log path."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import l3_dense_job as job
from l3_dense_admit import package, terminal
from l3_train_guard import digest


CHILD = """
import os
from pathlib import Path
import resource
import sys

import l3_dense_admit as admit
import l3_dense_inventory as inv
import l3_dense_job as job
from test_l3_dense_inventory import fixture

mode, name, pin, cpu, owner, first, second, error = sys.argv[1:]
root = Path.cwd()
assert mode == 'work' and os.getppid() == int(owner)
job.ROOT = root
job.LOCKS = (root / 'gpu0.lock', root / 'supply.lock')
job.HERE = Path(os.environ['SYNTHETIC_TESTS'])
job.health = lambda *a: None
job.offline = lambda: None
job.package = lambda: pin
admit.sources = lambda path: None
os.sched_getaffinity = lambda pid: {int(cpu)}
os.nice = lambda n: 15
resource.setrlimit(resource.RLIMIT_CPU, (900, 901))
real = inv.prepare

def injected(folder, out):
    if folder != root:
        return real(folder, out)
    if error == '1':
        raise ValueError('Synthetic source failure')
    raw, spec, _ = fixture(list(map(str, range(16500))))
    (root / 'cache/t2' / spec.digest).write_bytes(raw)
    inv.contract = lambda *args: spec
    return real(folder, out)

inv.prepare = injected
job.worker(name, pin, int(cpu), int(owner), (int(first), int(second)), [])
"""


class Process(unittest.TestCase):
    def run_worker(self, fail):
        with ExitStack() as stack:
            def swap(target, value):
                stack.enter_context(patch(target, value, create=True))

            root = Path(stack.enter_context(TemporaryDirectory())).resolve()
            run = 'tg3501'
            for name in ('logs', 'tmp', 'cache/t2', 'code/' + run):
                (root / name).mkdir(parents=True)
            for name in ('u3001', 'e3001'):
                out = root / 'results' / name
                out.mkdir(parents=True)
                (out / 'receipt.json').write_bytes(b'{}')
            paths = (root / 'gpu0.lock', root / 'supply.lock')
            locks = tuple(stack.enter_context(p.open('xb')).fileno() for p in paths)
            pin = package(root / 'code' / run)
            tests = Path(__file__).resolve().parent
            spawn = subprocess.Popen

            def launch(cmd, **kwargs):
                self.assertEqual(kwargs['pass_fds'], locks)
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '-1')
                kwargs.pop('preexec_fn')
                env = kwargs['env']
                env.update(SYNTHETIC_TESTS=str(tests), PYTHONDONTWRITEBYTECODE='1',
                           PYTHONPATH=os.pathsep.join([str(tests.parent / 'scripts'), str(tests)]))
                argv = [sys.executable, '-B', '-u', '-c', CHILD, *cmd[4:], str(int(fail))]
                return spawn(argv, **kwargs)

            swap('l3_dense_job.ROOT', root)
            swap('l3_dense_job.LOCKS', paths)
            swap('l3_train_guard.ROOT', root)
            swap('l3_dense_job.package', lambda: pin)
            swap('l3_dense_admit.sources', lambda path: None)
            swap('l3_dense_job.health', lambda *a, **k: None)
            swap('l3_dense_job.offline', lambda: None)
            swap('os.sched_getaffinity', lambda pid: {2})
            swap('subprocess.Popen', launch)
            log = root / 'logs' / (run + '.log')
            try:
                job.supervise(run, pin, 2, locks, [])
            except ValueError as exc:
                trace = log.read_text()[-1400:]
                if not fail or 'Synthetic source failure' not in trace:
                    self.fail(f'{exc}: {trace}')
                self.assertEqual(str(exc), 'Producer failure')
            else:
                self.assertFalse(fail)
            status = root / 'logs' / (run + '.exit.json')
            doc = json.loads(status.read_bytes())
            self.assertEqual(doc['log_sha256'], digest(log))
            self.assertNotEqual(doc['pid'], os.getpid())
            out = root / 'results' / run
            if fail:
                self.assertNotEqual(doc['code'], 0)
                self.assertTrue((out / 'failure.json').is_file())
                self.assertFalse((out / 'done.json').exists())
                with self.assertRaisesRegex(ValueError, 'Stopped'):
                    terminal(root, run, pin, '', digest(status))
            else:
                receipt = digest(out / 'receipt.json')
                result = terminal(root, run, pin, receipt, digest(status))['result']
                self.assertEqual(result['source']['rows'], 16500)
                self.assertEqual(result['file'], digest(out / 'mapping.npz'))

    def test_rss_units(self):
        from types import SimpleNamespace

        sample = SimpleNamespace(ru_maxrss=1025)
        with patch.object(sys, 'platform', 'darwin'):
            self.assertEqual(job.peak_kib(sample), 2)
        with patch.object(sys, 'platform', 'linux'):
            self.assertEqual(job.peak_kib(sample), 1025)

    def test_child(self):
        self.run_worker(False)

    def test_failed_child(self):
        self.run_worker(True)
