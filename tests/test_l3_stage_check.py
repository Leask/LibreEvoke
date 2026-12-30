"""The original producer needs a read-only check, not a replacement wait."""

from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import l3_accept_verify as evidence
import l3_dense_job as dense
import l3_stage_check as review
import l3_stage_wait as stage
from l3_supply_run import encode, sha
from test_l3_accept_handoff import build, synthetic


class CrossCheck(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.root = base / 'L3'
        self.pins, _ = build(self.root)
        stack.enter_context(synthetic(self.root))
        for key in ('L2', 'L1/text-v1/pkg', 'L3/code/tx3601'):
            (base / key).mkdir(parents=True)
        (base / 'L2/gpu0.lock').touch()
        (self.root / 'supply.lock').touch()
        empty = sha(encode({}))
        stack.enter_context(patch.multiple(stage, ACCEPT=empty, CENSUS=empty, LEXICAL=empty))
        stack.enter_context(patch.object(dense, 'health'))
        self.gone = stack.enter_context(patch.object(review, 'finished'))
        folder = self.root / 'results/te3301'
        self.tail = folder / 'rows-0002048.npz'
        self.full = json.loads((folder / 'receipt.json').read_bytes())['result']
        self.mark = sha(encode([sha(self.tail.with_suffix('.json').read_bytes())]))
        stack.enter_context(patch.multiple(review, EXTENSION={1: self.mark}, PRODUCERS=(49, 50)))

    def run_check(self):
        before = sys.path[:]
        try:
            return review.observe(stage, self.root, 'tx3601', self.pins)
        finally:
            self.assertEqual(before, sys.path)

    def test_no_writer(self):
        before = set(self.root.rglob('*'))
        record = self.run_check()
        self.assertEqual((record['rows'], record['shards'], record['local_aliases']),
                         (3329, 2, 0))
        self.assertEqual(record['status'], 'review_only')
        self.assertEqual(record['cross_shard_reencodes'], 0)
        self.assertEqual(record['receipt_sha256'], self.pins[0])
        self.assertEqual(set(self.root.rglob('*')), before)
        self.assertEqual(self.gone.call_count, 2)

    def test_wrong_prefix_domain(self):
        for value in (self.full['stream'], sha(encode(self.full['manifests'][:1]))):
            with (patch.object(review, 'EXTENSION', {1: value}),
                  self.assertRaisesRegex(ValueError, 'Historical extension')):
                self.run_check()
        with (patch.object(review, 'EXTENSION', {2: self.mark}),
              self.assertRaisesRegex(ValueError, 'Historical extension')):
            self.run_check()

    def test_late_corruption(self):
        data = self.tail.read_bytes()
        self.tail.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'Payload'):
            self.run_check()

    def test_rollup(self):
        for key in ('postings', 'encoded', 'reused', 'bytes'):
            full = dict(self.full)
            full[key] += 1
            with self.assertRaisesRegex(ValueError, 'Totals'):
                review.reconcile(stage, self.root, full, 2048, lambda: None)

    def test_busy_and_stop(self):
        with stage.review(self.root), self.assertRaises(BlockingIOError):
            self.run_check()
        self.gone.side_effect = ValueError('Producer still present')
        with self.assertRaisesRegex(ValueError, 'Producer still present'):
            self.run_check()
        self.gone.side_effect = None
        (self.root / 'logs/te3301.stop').touch()
        with self.assertRaisesRegex(ValueError, 'Stopped ancestor'):
            self.run_check()

    def test_pins(self):
        original = self.pins[:]
        for i in (0, 1):
            self.pins = original[:]
            self.pins[i] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'Terminal pin|Changed evidence'):
                self.run_check()
        self.pins = original
        with (patch.object(review, 'PRODUCERS', (49, 51)),
              self.assertRaisesRegex(ValueError, 'Producer identity')):
            self.run_check()

    def test_duplicate_scope(self):
        with patch.object(evidence, 'DUPLICATES', 0):
            with self.assertRaisesRegex(ValueError, 'Duplicate accounting'):
                self.run_check()

    def test_helper(self):
        code = Path(stage.__file__).resolve()
        review.verify_source(code, review.WAITER)
        with self.assertRaisesRegex(ValueError, 'Review digest'):
            review.verify_source(code, '0' * 64)


class Evidence(unittest.TestCase):
    def test_pid_visibility(self):
        with (patch.object(Path, 'resolve', return_value=Path('/proc/75')),
              patch('os.getpid', return_value=75),
              patch.object(Path, 'stat', side_effect=[FileNotFoundError(), object()])):
            with self.assertRaisesRegex(ValueError, 'Producer still present'):
                review.finished()
        with patch.object(Path, 'resolve', return_value=Path('/')):
            with self.assertRaisesRegex(ValueError, 'Process visibility'):
                review.finished()

    def test_support_intervals(self):
        for pair in product(range(1, 193), repeat=2):
            low, high, changed, removed = review.bounds(2, sum(pair))
            saturated = pair.count(192)
            self.assertTrue(low <= saturated <= high)
            self.assertLessEqual(changed, sum(x > 96 for x in pair))
            self.assertLessEqual(removed, sum(max(0, x - 96) for x in pair))
        self.assertEqual(review.bounds(3, 576), (3, 3, 3, 288))
        self.assertEqual(review.bounds(3, 3), (0, 0, 0, 0))
        for count in (2, 577):
            with self.assertRaises(ValueError):
                review.bounds(3, count)
