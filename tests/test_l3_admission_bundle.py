"""Exercise the supplemental reader without producer or benchmark data."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from l3_admission_bundle import JOINT, REFERENCE, STAGE, SUMMARY, bundle, ledger


PARENT = 'a' * 64


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def envelope(root, *, examples=True, change=None):
    def put(name, data):
        raw = json.dumps(data, sort_keys=True, allow_nan=False).encode()
        (root / name).write_bytes(raw)
        return digest(raw)

    if examples:
        rows = [{'positives': [1] if i < 101 else [1, 2]} for i in range(531)]
        (root / 'topics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        put('stats.json', {'synthetic': True})
    lock = dict(run='j3002', stage=STAGE, parent=PARENT, package=JOINT,
                reference=REFERENCE, numpy=np.__version__, scipy='test')
    files = {k: digest((root / k).read_bytes()) for k in ('topics.jsonl', 'stats.json')}
    data = dict(lock, lock=put('lock.json', lock), summary=SUMMARY, files=files)
    if change:
        data.update(change)
    pin = put('receipt.json', data)
    put('done.json', {'receipt': pin})
    return pin


class Envelope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve() / 'j3002'
        self.folder.mkdir()

    def test_success_and_unfinished(self):
        pin = envelope(self.folder)
        rows, stats = ledger(self.folder, PARENT, pin)
        self.assertEqual(len(rows), 531)
        self.assertEqual(stats, {'synthetic': True})
        (self.folder / 'failure.json').touch()
        with self.assertRaises(ValueError):
            ledger(self.folder, PARENT, pin)

    def test_invalid_parent_and_files(self):
        pin = envelope(self.folder)
        with self.assertRaises(ValueError):
            ledger(self.folder, 'b' * 64, pin)
        for name in ('topics.jsonl', 'receipt.json', 'stats.json', 'lock.json', 'done.json'):
            pin = envelope(self.folder)
            (self.folder / name).write_bytes(b'{}')
            with self.assertRaises(ValueError):
                ledger(self.folder, PARENT, pin)
        for mutation in ({'files': {'../wrong': PARENT}}, {'lock': None}, {'package': PARENT},
                         {'summary': dict(SUMMARY, trained=True)}):
            pin = envelope(self.folder, change=mutation)
            with self.assertRaises(ValueError):
                ledger(self.folder, PARENT, pin)

    def test_alias_and_draws(self):
        pin = envelope(self.folder)
        p = self.folder / 'topics.jsonl'
        other = self.folder.parent / 'other'
        p.rename(other)
        p.symlink_to(other)
        with self.assertRaises(ValueError):
            ledger(self.folder, PARENT, pin)
        records = [{'positives': [1] * (1 + int(i >= 101))} for i in range(531)]
        wrong = np.zeros((4096, 243), dtype=int)
        with self.assertRaises(AssertionError):
            bundle((np.arange(531) % 243, wrong), records, {})


@unittest.skipUnless(os.environ.get('L3_HANDOFF') == '1', 'Opt-in Linux frozen packages')
class Integration(unittest.TestCase):
    def test_signed_roundtrip(self):
        from scipy.optimize import linprog, OptimizeWarning
        from l2_answer_metrics import reference
        from l2_projection_budget import budget
        from l2_reference_input import gold
        from l2_reference_score import calibrate, evaluate
        from l3_joint_run import analyze
        from test_l3_handoff import M, matrices, population, synthetic_teacher

        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(len(os.sched_getaffinity(0)), 1)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
            self.assertTrue(linprog([1.], method='highs-ds', options={'threads': 1}).success)
        group, data = population()
        truth = gold(data)
        rng = np.random.default_rng(88043002)
        queries, post, _, slots = matrices(rng)
        _, _, dense = synthetic_teacher(rng, truth, slots)
        scale = calibrate(dense, slots, queries['Lexical'], post)['scale']
        expected = {}
        for arm, q in queries.items():
            matrix = (q @ post).toarray()
            expected[arm] = np.stack([reference(x, *g)[[0, 1, 2, 5]]
                                      for x, g in zip(matrix, truth, strict=True)])
        tables = evaluate(dense, slots, queries, post, truth, scale, expected)
        visits, _ = budget(queries['Hybrid'], post.T)
        draws = np.random.default_rng(28201).integers(243, size=(4096, 243))
        prepared = (queries['Hybrid'], queries['Token'], post, truth, dense, slots,
                    np.arange(M) % 7 == 0, np.bincount(slots) > 1, tables, visits, scale, group, draws)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
            folder = Path(tmp).resolve() / 'j3002'
            folder.mkdir()
            with patch('l3_joint_run.prepare', return_value=prepared):
                info = analyze(folder, PARENT)
            self.assertEqual(info['files']['topics.jsonl'],
                             '00e8751bdcfa1307dbc168732a02b414d7d055b14a9c2d58a4769bbd8f13b0e1')
            pin = envelope(folder, examples=False)
            records, stats = ledger(folder, PARENT, pin)
        result = bundle(prepared, records, stats)
        self.assertEqual(len(result['credit']), 8)
        self.assertEqual(len(result['admission']), 2)
        for part in result['admission'].values():
            self.assertEqual(part['draws'] + part['excluded'], 4096)
            self.assertEqual(part['categories']['absent']['damage_mean'], 0.)
            self.assertEqual(part['categories']['below']['damage_mean'], 0.)
        print('Synthetic bundle', digest(json.dumps(result, sort_keys=True).encode()), flush=True)
