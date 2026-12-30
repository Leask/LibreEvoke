"""A resumed stream must be identical without any prefix model calls."""

import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import l3_train_extend as base
import l3_train_lineage as chain
import l3_train_restart as restart
import l3_train_resume as resume
from l3_supply_run import encode, sha
from l3_train_replay import Replay
from test_l3_train_corpus import example


class Resume(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / chain.RUN
        for name in (chain.FIRST, chain.OLD, chain.RUN, 'straight'):
            folder = self.root / name
            folder.mkdir()
            (folder / 'lock.json').touch()
        self.enterContext(patch.multiple(chain, BLOCK=4, TOTAL=13,
                                         CUT=2, STARTS=range(0, 13, 4)))
        self.enterContext(patch.multiple(base, BLOCK=4, TOTAL=13))
        self.enterContext(patch.object(base, 'marked', lambda tok, rows, *args: rows))
        self.enterContext(patch('builtins.print'))
        self.rows = list(base.blocks(enumerate(bytes([x]) for x in b'aabcdeffgxdhi')))
        self.calls = []
        prior = example(1)
        k, v = prior['keys'][0], prior['weights'][0] * 2
        self.cache = {b'd': (k, v)}
        self.replay = Replay({b'd': (k[:2].astype('<u2').tobytes(),
                                     v[:2].astype('<f2').tobytes())})
        self.control = []
        for i, (start, rows) in enumerate(self.rows):
            args = start, rows, self.cache, self.predict
            part = base.produce(self.root / 'straight', *args)
            self.control.append(sha(encode(part) + b'\n'))
            if i < 2:
                base.produce(self.root / chain.owner(i), *args)
        self.calls.clear()
        self.marks = self.control[:2]
        self.seen = dict(stats=dict(count=8, postings=16, fresh=5, reused=1))

    def predict(self, tokens):
        self.calls.extend(tokens)
        result = example(len(tokens))
        for token, keys in zip(tokens, result['keys'], strict=True):
            keys += token[0]
        return result

    def prefix(self):
        return resume.replay_prefix(self.root, iter(self.rows), self.cache,
                                    self.replay, None, self.seen, self.marks, lambda: None)

    def run_tail(self, rows=None):
        parts = self.prefix()
        resume.suffix(self.out, self.rows[2:] if rows is None else rows, self.cache,
                      self.replay, parts, self.marks, lambda: (None, self.predict),
                      lambda: 1048576)

    def test_exact_and_no_duplicate_inference(self):
        self.run_tail()
        self.assertEqual(self.control, self.marks)
        self.assertEqual(self.calls, [b'g', b'x', b'h', b'i'])
        self.assertEqual(self.replay.stats['rows'], 13)
        self.assertEqual(self.replay.stats['reused'], 2)
        self.assertEqual(self.replay.stats['local'], 2)
        self.assertEqual(self.replay.stats['support_drift'], 0)

    def test_changed_prefix_token(self):
        self.rows[1][1][1] = b'z'
        with self.assertRaisesRegex(ValueError, 'Replay identity'):
            self.run_tail()
        self.assertFalse(self.calls)

    def test_bad_prior(self):
        self.replay.cache[b'd'] = (b'', b'')
        with self.assertRaisesRegex(ValueError, 'Prior code'):
            self.run_tail()
        self.assertFalse(self.calls)

    def test_wrong_prefix_bytes(self):
        path = self.root / chain.OLD / 'rows-0000004.npz'
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.run_tail()
        self.assertFalse(self.calls)

    def test_alias_drift(self):
        # Bind the altered alias to a valid but independently encoded position.
        self.rows[1][1][-1] = b'e'
        with self.assertRaisesRegex(ValueError, 'alias drift'):
            self.run_tail()
        self.assertFalse(self.calls)

    def test_omitted_or_out_of_order(self):
        for index in (-1, 4, True):
            with self.assertRaises(ValueError):
                chain.owner(index)
        self.marks.reverse()
        with self.assertRaisesRegex(ValueError, 'Manifest'):
            self.run_tail()

    def test_late_change(self):
        parts = self.prefix()
        path = self.root / chain.OLD / 'rows-0000004.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaises(ValueError):
            resume.reconcile(self.root, parts, self.marks)

    def test_overlap_and_gap(self):
        for wrong in (4, 12):
            self.replay = Replay(self.replay.cache)
            with self.assertRaisesRegex(ValueError, 'Suffix position'):
                self.run_tail([(wrong, self.rows[2][1])])
            self.assertFalse(self.calls)

    def test_missing_tail(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete coverage'):
            self.run_tail(self.rows[2:3])

    def test_unauthorized_terminal_or_extra_shard(self):
        folder = self.root / chain.OLD
        chain.inventory(folder, [4])
        for name in ('done.json', 'receipt.json', 'rows-0000008.json', 'failure.json'):
            with self.subTest(name=name):
                p = folder / name
                p.touch()
                with self.assertRaises(ValueError):
                    chain.inventory(folder, [4])
                p.unlink()

    def test_prior_counter_mismatch(self):
        self.seen['stats']['fresh'] += 1
        with self.assertRaisesRegex(ValueError, 'reconciliation'):
            self.run_tail()
        self.assertFalse(self.calls)

    def test_refuse_retry(self):
        self.out.joinpath('partial').touch()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.run_tail()
        self.assertFalse(self.calls)

class Isolation(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.paths = (self.root / 'gpu0.lock', self.root / 'supply.lock')
        for path in self.paths:
            path.touch()
        self.enterContext(patch.object(restart, 'LOCKS', self.paths))
        self.fds = tuple(self.enterContext(path.open('rb')).fileno() for path in self.paths)

    def test_orphaned_or_expired(self):
        with patch.object(restart.time, 'monotonic', return_value=100), \
                patch.object(restart.os, 'getppid', return_value=11):
            self.assertEqual(restart.remaining(11, 111), 11)
            for owner, deadline in ((1, 111), (11, 100), (11, 101 + restart.CAP)):
                with self.assertRaises(ValueError):
                    restart.remaining(owner, deadline)

    def test_parent_death_arm_required(self):
        with patch('ctypes.CDLL') as library:
            library.return_value.prctl.return_value = -1
            with self.assertRaises(ValueError):
                restart.parent_guard(restart.os.getppid())
            library.return_value.prctl.return_value = 0
            with self.assertRaises(ValueError):
                restart.parent_guard(-1)
            restart.parent_guard(restart.os.getppid())

    def test_hold_both(self):
        restart.held(self.fds)
        for path in self.paths:
            with path.open('rb') as other, self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with self.assertRaises(ValueError):
            restart.held(self.fds[:1])
        with self.assertRaises(ValueError):
            restart.held(self.fds[::-1])

    def test_replaced_lock(self):
        restart.held(self.fds)
        self.paths[1].unlink()
        self.paths[1].touch()
        with self.assertRaisesRegex(ValueError, 'Lock identity'):
            restart.held(self.fds)

    def test_stop_or_wait_forbids_relaunch(self):
        self.enterContext(patch.object(restart, 'LOG', self.root / chain.RUN))
        self.enterContext(patch.object(restart, 'ROOT', self.root))
        self.enterContext(patch.object(restart, 'OUT', self.root / 'results' / chain.RUN))
        restart.paths_clear()
        for suffix in ('.stop', '.wait.json', '.exit.json', '.log'):
            path = restart.LOG.with_suffix(suffix)
            path.touch()
            with self.assertRaisesRegex(ValueError, 'Run exists'):
                restart.paths_clear()
            path.unlink()

    def test_tracking_veto(self):
        with patch.object(restart.socket, 'create_connection') as call:
            with self.assertRaisesRegex(ValueError, 'ClearML'):
                restart.offline()
            call.side_effect = TimeoutError()
            restart.offline()
