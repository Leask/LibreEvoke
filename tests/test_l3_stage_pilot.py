"""Regression for a revoked ty after tg has already produced its mapping."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import l3_stage_pilot as pilot
import l3_stage_wait as stage
import test_l3_stage_wait as fixture


CHILD = """
import json
import os
from pathlib import Path
import sys

run, parent = sys.argv[1:]
assert os.getppid() == int(parent)
end = dict(run=run, supervisor=os.getpid(), code=0, cause=None)
with (Path('logs') / (run + '.exit.json')).open('x') as f:
    json.dump(end, f)
"""


@contextmanager
def replaced(path, data):
    previous = path.read_bytes()
    try:
        path.write_bytes(data)
        yield
    finally:
        path.write_bytes(previous)


class Pilot(unittest.TestCase):
    def test_waiter_pin(self):
        module = pilot.load(Path(stage.__file__))
        self.assertEqual(module.DENSE, stage.DENSE)
        with self.assertRaisesRegex(ValueError, 'Waiter identity'):
            pilot.load(Path(__file__).resolve())

    def test_revoke_after_mapping(self):
        case = fixture.Custody()
        self.addCleanup(case.doCleanups)
        case.setUp()
        root, logs = case.root, case.root / 'logs'
        _, approved = case.replay('ty3601')
        tg, witness = case.invoke('tg3501', approved)
        proof = [*tg, witness['wait_sha256'], witness['launch_sha256']]
        run = 'th3501'
        claim = logs / (run + '.launch.json')
        original = sys.path[:]

        def refuse(reason, error=ValueError, args=proof):
            with patch('subprocess.Popen') as spawn, self.assertRaisesRegex(error, reason):
                try:
                    pilot.launch(stage, root, run, 2, args)
                finally:
                    spawn.assert_not_called()
            self.assertFalse(claim.exists())
            self.assertEqual(sys.path, original)

        with patch.object(stage, 'idle') as idle:
            stop = logs / 'supply.stop'
            stop.touch()
            with patch.object(stage, 'layout') as layout:
                refuse('Stopped')
                layout.assert_not_called()
            stop.unlink()
            for name in ('ty3601', 'tx3601', 'tg3501'):
                stop = logs / (name + '.stop')
                stop.touch()
                if name == 'ty3601':
                    with stage.review(root):
                        self.assertEqual(stage.admit(root, run, proof), tg)
                refuse('Stopped')
                stop.unlink()
            for name in ('tx3601', 'ty3601', 'tg3501'):
                with replaced(logs / (name + '.wait.json'), b'{}'):
                    refuse('Changed evidence')
            prior = root / 'results/tx3601/prior.npz'
            with replaced(prior, b'bad'):
                refuse('Projection')
            changed = root / 'code/ty3601/unexpected'
            changed.touch()
            refuse('Package')
            changed.unlink()
            launch = logs / 'tg3501.launch.json'
            valid = json.loads(launch.read_bytes())
            for change, why in [({'cpu': 3}, 'Mapping launch'),
                                ({'helper': '0' * 64}, 'Mapping launch'),
                                ({'approvals': [*approved[:-1], '0' * 64]}, 'Unapproved audit')]:
                with replaced(launch, stage.encode({**valid, **change}) + b'\n'):
                    refuse(why, args=[*proof[:-1], stage.digest(launch)])
            with stage.review(root):
                refuse('.*', BlockingIOError)

            real = stage.waited

            def later(base, name, *pins):
                end = real(base, name, *pins)
                if name == 'ty3601':
                    end['end'] += 10000
                return end

            with patch.object(stage, 'waited', later):
                refuse('Mapping overlap')
            idle.assert_not_called()
            idle.side_effect = ValueError('GPU busy')
            refuse('GPU busy')
            stop = logs / 'ty3601.stop'
            idle.side_effect = stop.touch
            refuse('Stop')
            stop.unlink()

        def supervisor(cmd, *, cwd, env, stdin):
            self.assertEqual(cmd[1:5], ['-B', '-s', '-P', '-u'])
            self.assertEqual(cmd[5], str(root / 'code' / run / 'l3_dense_job.py'))
            self.assertEqual(cmd[6:], ['start', run, stage.DENSE, '2', *tg])
            self.assertEqual(env, stage.environment(stage.layout(root, run)))
            self.assertEqual(cwd, root)
            self.assertEqual(stdin, subprocess.DEVNULL)
            with stage.review(root):
                self.assertTrue(claim.exists())
            argv = [sys.executable, '-B', '-I', '-c', CHILD, run, str(os.getpid())]
            return case.spawn(argv, cwd=root, env=env, stdin=stdin)

        with patch.object(stage, 'idle'), patch('subprocess.Popen', supervisor):
            row = pilot.launch(stage, root, run, 2, proof)
            with self.assertRaisesRegex(ValueError, 'Prior attempt'):
                pilot.launch(stage, root, run, 2, proof)
        self.assertEqual(sys.path, original)
        self.assertEqual(row['launch_sha256'], stage.digest(claim))
        self.assertEqual(json.loads(claim.read_bytes()), dict(
            run=run, cpu=2, package=stage.DENSE, approvals=proof, owner=os.getpid(),
            helper=stage.digest(Path(pilot.__file__).resolve())))
        end = stage.waited(root, run, row['exit_sha256'], row['wait_sha256'])
        self.assertEqual(end['supervisor'], row['supervisor'])
        self.assertNotEqual(row['supervisor'], os.getpid())
