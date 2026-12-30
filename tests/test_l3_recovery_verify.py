"""Small private fixtures for the three-owner reader; no live corpus."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import l3_recovery_verify as consumer
from l3_supply_run import encode, save, sha
import l3_train_lineage as chain
from l3_train_replay import Replay
import l3_train_terminal as corpus
import test_l3_train_terminal as legacy


class Split(TestCase):
    def setUp(self):
        old = legacy.Documents('test_round_trip')
        old.setUp()
        self.addCleanup(old.doCleanups)
        self.old = old
        self.control = old.read()
        self.results = old.root / 'results'
        self.results.mkdir()
        for run in (chain.FIRST, chain.OLD):
            (old.root / run).rename(self.results / run)
        old.root = self.results
        self.prior = self.results / chain.OLD
        self.new = self.results / chain.RUN
        self.new.mkdir()
        full = deepcopy(old.meta)
        keys = range(0, full['docs'], chain.BLOCK)
        self.enterContext(patch.multiple(chain, CUT=4, STARTS=keys, TOTAL=full['docs']))
        for name in consumer.TERMINALS:
            (self.prior / name).rename(self.new / name)
        (self.new / 'lock.json').touch()
        for start in keys[chain.CUT:]:
            for path in self.prior.glob(f'rows-{start:07d}.*'):
                path.rename(self.new / path.name)
        self.prefix = full['manifests'][:chain.CUT]
        first = keys[chain.CUT]
        self.seen = dict(all=sha(encode(self.prefix)), stats=dict(fresh=first, reused=0))
        remaining = chain.TOTAL - first
        full.update(recovery=dict(prefix=self.seen['all'], evidence=chain.EVIDENCE,
                                  first=first, cap=chain.LIMIT, charged=chain.CHARGED,
                                  suffix_rows=remaining, suffix_shards=len(keys) - chain.CUT,
                                  prior=consumer.PRIOR, suffix_encoded=remaining,
                                  suffix_reused=0, support_drift=0, amplitude_drift=0))
        self.full = full
        mark = sha(encode(self.prefix[1:3]))
        self.enterContext(patch.object(consumer, 'EXTENSION', {2: mark}))
        first_two = [json.loads((self.prior / f'rows-{s:07d}.json').read_bytes())
                     for s in keys[1:3]]
        self.enterContext(patch.object(consumer, 'PREFIXES', {2: sha(encode(first_two))}))

    def read(self):
        consumer.validate(self.full, self.seen, self.prefix)
        stats = consumer.payload(self.results, self.full, lambda: None)
        self.assertEqual(stats['rows'], chain.TOTAL)
        return consumer.assemble(self.results, self.full, iter(self.old.tokens),
                                 Replay({}), self.old.census, lambda: None)

    def test_round_trip_and_legacy_refusal(self):
        self.assertEqual(self.control, self.read())
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.old.read()

    def test_crossed_boundary(self):
        for delta in (-1, 1):
            with patch.object(chain, 'CUT', chain.CUT + delta), self.assertRaises(ValueError):
                self.read()

    def test_zero_padded_or_suffix_only_counts(self):
        for key in ('docs', 'bytes', 'encoded', 'postings', 'reused'):
            with self.subTest(key=key), patch.dict(self.full, {key: self.full[key] + 1}):
                with self.assertRaises(ValueError):
                    self.read()
        for key in ('first', 'suffix_rows', 'suffix_encoded', 'suffix_shards', 'cap'):
            with self.subTest(key=key), patch.dict(self.full['recovery'], {key: 0}):
                with self.assertRaises(ValueError):
                    self.read()

    def test_swapped_history_domains(self):
        for target, wrong in [('PREFIXES', consumer.EXTENSION), ('EXTENSION', consumer.PREFIXES)]:
            with patch.object(consumer, target, wrong), self.assertRaisesRegex(ValueError,
                                                                             'Historical'):
                self.read()

    def test_moved_payload_or_fake_success(self):
        path = self.prior / 'receipt.json'
        path.touch()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.read()
        path.unlink()
        extra = next(self.new.glob('*.npz'))
        extra.rename(self.prior / extra.name)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.read()

    def test_truncated_bytes(self):
        path = next(self.new.glob('*.npz'))
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'Payload'):
            self.read()

    def test_independent_drift_counts(self):
        for key in ('support_drift', 'amplitude_drift'):
            with patch.dict(self.full['recovery'], {key: 1}), self.assertRaisesRegex(
                    ValueError, 'drift counts'):
                self.read()

    def test_after_replay_mutation(self):
        baseline = self.full, dict(bytes=self.full['bytes'])
        changed = deepcopy(baseline)
        changed[1]['bytes'] += 1
        with patch.object(consumer, 'read', side_effect=[baseline, changed]), \
                self.assertRaisesRegex(ValueError, 'Late mutation'):
            consumer.audit(self.results.parent, 'a', 'b', iter(self.old.tokens),
                           Replay({}), self.old.census, lambda: None)


class Completion(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        logs = self.root / 'logs'
        self.out = self.root / 'results' / chain.RUN
        self.out.mkdir(parents=True)
        logs.mkdir()
        parents = {}
        for run in ('f3001', 'tf3001', chain.RUN):
            src = self.root / 'code' / run
            src.mkdir(parents=True)
            (src / 'code').write_bytes(run.encode())
            parents[run] = sha(encode(corpus.files(src)))
        package = parents.pop(chain.RUN)
        start = 1798588227.
        _, supervisor, worker = consumer.PIDS
        lock = dict(stage='L3.3 recovery', cpu=[3], run=chain.RUN,
                    supervisor=supervisor, pid=worker, start=start + 1,
                    offline=True, clearml_tcp=False, cap=chain.LIMIT,
                    charged=chain.CHARGED, evidence=chain.EVIDENCE, package=package,
                    parent_packages=parents, code=corpus.files(src))
        locked = save(self.out / 'lock.json', lock)
        self.enterContext(patch.multiple(consumer, LOCK=locked, PIN=package))
        self.summary = dict(**corpus.IDENTITY, pilot=corpus.PILOT, restored=1280,
                            peak_cuda=10, recovery=dict(prefix_seconds=1.))
        info = dict(**lock, elapsed=45., cpu_seconds=38., peak_kib=20,
                    tests=26, result=self.summary)
        self.receipt = save(self.out / 'receipt.json', info)
        save(self.out / 'done.json', dict(sha256=self.receipt))
        self.log = logs / (chain.RUN + '.log')
        self.wait = logs / (chain.RUN + '.wait.json')
        self.exit = logs / (chain.RUN + '.exit.json')
        header = dict(run=chain.RUN, supervisor=supervisor, start=start,
                      package=package, cpu=3, cause=None)
        trailer = f'\nDone {chain.RUN} {self.receipt}\nExit 0\n'.encode()
        self.log.write_bytes(encode(header) + trailer)
        self.status = dict(header, pid=worker, end=start + 50,
                           code=0, log_sha256=sha(self.log.read_bytes()))
        self.finish()

    def finish(self, **changes):
        self.exit.unlink(missing_ok=True)
        self.wait.unlink(missing_ok=True)
        self.exit_pin = save(self.exit, dict(self.status, **changes))
        save(self.wait, dict(run=chain.RUN, supervisor=consumer.PIDS[1],
                             returncode=0, exit_sha256=self.exit_pin))

    def read(self):
        return consumer.terminal(self.root, self.receipt, self.exit_pin)

    def test_real_outer_wait_required(self):
        self.assertEqual(self.read(), self.summary)
        self.wait.write_bytes(b'{}\n')
        with self.assertRaisesRegex(ValueError, 'wait'):
            self.read()
        self.wait.unlink()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.read()

    def test_forged_exit_even_with_new_pin(self):
        for change in (dict(code=2), dict(cause='stop'), dict(supervisor=1),
                       dict(pid=4), dict(end=self.status['start'] + chain.LIMIT)):
            self.finish(**change)
            with self.assertRaises(ValueError):
                self.read()

    def test_late_ancestor_stop(self):
        (self.log.parent / 'te3301.stop').touch()
        with self.assertRaisesRegex(ValueError, 'Stopped'):
            self.read()

    def test_late_source_change(self):
        (self.root / 'code' / chain.RUN / 'changed').touch()
        with self.assertRaisesRegex(ValueError, 'Package'):
            self.read()

    def test_stale_pin_and_log(self):
        with self.assertRaisesRegex(ValueError, 'External'):
            consumer.terminal(self.root, '0' * 64, self.exit_pin)
        self.log.write_bytes(b'forged')
        with self.assertRaisesRegex(ValueError, 'Supervisor'):
            self.read()
