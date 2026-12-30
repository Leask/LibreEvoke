"""Serial, offline tx-to-tj replay with synthetic documents and devices."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import l3_stage_pilot as pilot
import l3_stage_wait as stage
import l3_wemm_handoff as gate
import l3_wemm_job as job
import l3_wemm_successor as successor
import l3_wemm_transfer as transfer
import test_l3_wemm_handoff as first
from test_l3_stage_pilot import replaced
from test_l3_wemm_rechecks import meter
from test_l3_wemm_stream import oracle


# Artificial probe latency keeps the synthetic pilot slower than the first
# segment. Do not depend on the ratio of two submillisecond CPU batch times.
PILOT = """
import time
import test_l3_wemm_handoff as test
def slowed(texts, role):
    time.sleep(.00015)
    return base(texts, role)
base = test.forward
if __import__('sys').argv[1] == 'work':
    test.forward = slowed
else:
    from test_l3_wemm_transfer import PILOT
    test.CHILD = PILOT
test.simulate()
"""

CHILD = """
import test_l3_wemm_successor as test
from test_l3_wemm_transfer import CHILD
test.CHILD = CHILD
test.N = 16500
test.child()
"""


def wire(ticket):
    return stage.encode(ticket) + b'\n'


class Source(unittest.TestCase):
    def test_sources(self):
        mod = transfer.module('l3_wemm_handoff', transfer.HANDOFF)
        mod.helpers()
        second = transfer.module('l3_wemm_successor', transfer.VALIDATOR)
        self.assertEqual(second.FIRST, mod.FIRST)
        with self.assertRaisesRegex(ValueError, 'Helper identity'):
            transfer.module('l3_wemm_handoff', transfer.VALIDATOR)
        folder = Path(__file__).resolve().parents[1]
        data = (folder / 'docs/research-sae/reports/l3-5-successor.json').read_bytes()
        prepared = json.loads(data)['prepared']
        files = {Path(s).name: stage.digest(folder / s) for s in prepared['files']}
        self.assertEqual(len(files), 39)
        self.assertEqual(files, prepared['pins'])
        self.assertEqual(transfer.sha(stage.encode(files)), transfer.SUCCESSOR)


class Second(unittest.TestCase):
    def spawn(self, cmd, *, cwd, env, stdin):
        self.assertEqual(cmd[1:5], ['-B', '-s', '-P', '-u'])
        self.assertEqual(cmd[5], str(cwd / 'code/tj3501/l3_wemm_follow.py'))
        self.assertEqual(cmd[6:8], ['start', 'tj3501'])
        self.assertEqual(len(cmd), 9)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(Path(env['PYTHONPATH'].split(os.pathsep)[0]), cwd / 'code/tj3501')
        with stage.review(cwd):
            self.assertTrue((cwd / 'logs/tj3501.launch.json').is_file())
        tests = Path(__file__).resolve().parent
        env.update(PYTHONPATH=os.pathsep.join([str(tests.parent / 'scripts'), str(tests)]),
                   TMPDIR=str(cwd / 'tmp'))
        cmd = [sys.executable, '-B', '-u', '-c', CHILD, cmd[7], cmd[8], 'none', 'start']
        proc = self.case.case.spawn(cmd, cwd=cwd, env=env, stdin=stdin)
        self.supervisor = proc.pid
        return proc

    def run_mode(self, mode, args, raw=None):
        return transfer.execute(gate, stage, pilot, self.case.root, 2, mode, args, raw)

    def test_chain(self):
        case = self.case = first.Continuation('test_transfer')
        self.addCleanup(case.doCleanups)
        with patch.object(first, 'CHILD', PILOT):
            case.setUp()
        root, logs = case.root, case.logs
        blank = case.case.pin
        with patch.object(stage, 'idle'), patch('subprocess.Popen', case.spawn):
            review = case.call()
            (root / 'code/ti3501').mkdir()
            launched = case.call(review['decision'])
        receipt = stage.digest(root / 'results/ti3501/receipt.json')
        prior = ['ti3501', launched['plan_sha256'], receipt, launched['exit_sha256'],
                 launched['wait_sha256'], launched['launch_sha256']]
        args = ['tj3501', *prior]
        self.enterContext(patch.object(transfer, 'SUCCESSOR', blank))
        self.enterContext(patch.object(successor, 'FIRST', blank))
        # Preserve the actual proposal function but use the empty fixture bundle.
        checked = transfer.module('l3_wemm_successor', transfer.VALIDATOR)
        checked.FIRST = blank
        self.enterContext(patch.object(transfer, 'module', return_value=checked))
        states = {}
        files = set(logs.iterdir())
        original = sys.path[:]
        with (patch('subprocess.Popen') as spawn, meter() as states['review'],
              patch.object(stage, 'idle') as idle):
            ticket = self.run_mode('review', args)
            spawn.assert_not_called()
            idle.assert_not_called()
        self.assertEqual(set(logs.iterdir()), files)
        self.assertEqual(original, sys.path)
        code = root / 'code/tj3501'
        self.assertFalse(code.exists())
        self.assertEqual(ticket['plan']['budget']['rows'], 116)
        self.assertEqual(ticket['plan']['budget']['request'][1:], [18, 19])
        raw = wire(ticket)
        pin = transfer.sha(raw)
        alternate = self.run_mode('review', args)
        self.assertNotEqual(alternate['plan']['reviewed'], ticket['plan']['reviewed'])
        self.assertEqual(alternate['plan']['budget']['rows'], 116)

        def veto(reason, payload=raw, expected=pin, error=ValueError):
            with patch('subprocess.Popen') as start, self.assertRaisesRegex(error, reason):
                try:
                    self.run_mode('start', [expected], payload)
                finally:
                    start.assert_not_called()
            self.assertFalse(any(logs.glob('tj3501.*')))
            self.assertEqual(original, sys.path)

        veto('Review pin', wire(alternate))
        veto('Review pin', raw[:-1])
        veto('Code folder')
        code.mkdir()
        stop = logs / 'ty3601.stop'
        stop.touch()
        veto('Stopped')
        stop.unlink()
        with stage.review(root):
            veto('.*', error=BlockingIOError)
        altered = deepcopy(ticket)
        altered['plan']['budget']['rows'] = 117
        bad = wire(altered)
        veto('Request drift', bad, transfer.sha(bad))
        for edit, reason in ((dict(reviewed=1.e15), 'Review time'),
                             (dict(inventory=['tg3599', 'x', 'y']), 'Parent fields'),
                             (dict(extra=1), 'Parent fields')):
            modified = wire(dict(ticket, plan=dict(ticket['plan'], **edit)))
            veto(reason, modified, transfer.sha(modified))
        parent = logs / 'ti3501.launch.json'
        changed = json.loads(parent.read_bytes())
        changed['decision'] = '0' * 64
        with replaced(parent, wire(changed)):
            veto('Changed evidence')
            changed_ticket = wire(dict(ticket, launch=stage.digest(parent)))
            veto('First launch', changed_ticket, transfer.sha(changed_ticket))
        with replaced(logs / 'ti3501.wait.json', b'{}\n'):
            veto('Changed evidence')
        with patch.object(job, 'offline', side_effect=ValueError('Online tracking')):
            veto('Online tracking')
        with patch.object(job, 'available', return_value=(16 * first.GIB, 40 * first.GIB)):
            veto('First resources')
        with patch.object(job, 'idle', side_effect=ValueError('Device busy')):
            veto('Device busy')

        with (patch.object(stage, 'idle'), patch('subprocess.Popen', self.spawn),
              meter() as states['start']):
            row = self.run_mode('start', [pin], raw)
        self.assertEqual(self.supervisor, row['supervisor'])
        self.assertEqual((logs / 'tj3501.plan.json').read_bytes(), wire(ticket['plan']))
        out = root / 'results/tj3501'
        witnesses = [row['plan_sha256'], stage.digest(out / 'receipt.json'), row['exit_sha256'],
                     row['wait_sha256'], row['launch_sha256']]
        with meter() as states['audit'], patch('subprocess.Popen') as spawn:
            result = self.run_mode('audit', [pin, *witnesses], raw)
            spawn.assert_not_called()
        self.assertFalse(result['audit']['authorized'])
        self.assertEqual(result['audit']['rows'], 116)
        self.assertEqual(result['approval'], pin)
        for summary in states.values():
            self.assertEqual(summary['passes'], 1)
            self.assertEqual(summary['th3501'], 16)
            self.assertEqual(summary['ti3501'], 18)
        self.assertEqual(states['audit']['tj3501'], 1)
        array, = (out / 'vectors').glob('*.npy')
        tail = np.load(array, allow_pickle=False)
        expected = oracle(list(map(str, range(16384, 16500))))
        self.assertEqual(tail.tobytes(), expected.tobytes())
        print('Verified', json.dumps(dict(rows=len(tail), digest=transfer.sha(tail),
                                          validation=states), sort_keys=True))
        with self.assertRaisesRegex(ValueError, 'Prior attempt'):
            self.run_mode('start', [pin], raw)
        with self.assertRaisesRegex(ValueError, 'Prior claim'):
            self.run_mode('review', ['tj3502', *prior])
        with self.assertRaisesRegex(ValueError, 'Changed evidence'):
            self.run_mode('audit', [pin, *witnesses[:-1], '0' * 64], raw)
        with replaced(array, b''):
            with self.assertRaises(ValueError):
                self.run_mode('audit', [pin, *witnesses], raw)
        self.assertEqual(original, sys.path)
