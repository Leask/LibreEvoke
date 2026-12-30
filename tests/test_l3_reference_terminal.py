"""Failure injection for the read-only reference handoff. Never launch a job."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from unittest import TestCase, mock

import l3_reference_terminal as audit


LINE = '12004|evoke-l2-d8803|%1|12006|1|0||1798533048'
PIN = '1' * 64


def trace_fixture():
    earlier = sorted([32, 256, 4096, *range(8192, 65537, 8192)])
    later = [69120, 72704, *range(73728, 278529, 8192), 279210]
    values = {str(k): i * 701.299 + 1 for i, k in enumerate(earlier + later)}
    for k in earlier:
        values[str(k)] = round(values[str(k)], 2)
    for k in later:
        values[str(k)] += 9900
    rec = dict(timings=values, seconds=30002.,
               recovery=dict(prior_seconds_upper=9900, prior_logged_peak=audit.PEAK,
                             cumulative_seconds_upper=39900., resumed_peak=audit.PEAK - 1),
               summary=dict(peak=audit.PEAK))

    def log(points):
        return [f'Budget verified {i} seconds {round(values[str(i)], 2)} peak {audit.PEAK}'
                for i in points]

    return log(earlier), log(later), rec


class Checkpoint(TestCase):
    def test_pane_is_not_evidence_of_a_clean_exit(self):
        stamp = audit.exit_time('d8803', LINE, 1798533050.)
        self.assertEqual(stamp, 1798533048)
        for field, value in enumerate(('999', 'evoke-l2-d8801', '%2', '12007',
                                       '0', '17', '9', '1798533051')):
            changed = LINE.split('|')
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.exit_time('d8803', '|'.join(changed), 1798533050.)
        with self.assertRaises(ValueError):
            audit.exit_time('d8803', LINE.replace('1|0||', '0|||'), 1798533050.)
        with self.assertRaises(ValueError):
            audit.exit_time('d8803', LINE.replace('1798533048', '1798521102'), 1798533050.)

    def test_no_result_access_while_capture_is_live(self):
        root = Path('/home/test/Working/LibEvoke/L2')
        live = '12004|evoke-l2-d8803|%1|12006|0|||'
        with (mock.patch.dict(audit.os.environ, CUDA_VISIBLE_DEVICES='-1'),
              mock.patch.object(audit.os, 'sched_getaffinity', return_value={3}, create=True),
              mock.patch.object(audit.pwd, 'getpwuid', return_value=mock.Mock(pw_dir='/home/test')),
              mock.patch.object(Path, 'resolve', lambda p: p),
              mock.patch.object(Path, 'read_text', return_value=audit.BOOT),
              mock.patch.object(audit.os, 'sysconf', return_value=100),
              mock.patch.object(audit.os.path, 'lexists', return_value=False),
              mock.patch.object(audit.subprocess, 'check_output', return_value=live),
              mock.patch.object(audit, 'regular') as access,
              mock.patch.object(audit, 'lineage') as inspect):
            with self.assertRaisesRegex(ValueError, 'unsuccessful exit: d8803'):
                audit.verify(root, PIN, PIN)
            access.assert_not_called()
            inspect.assert_not_called()

    def test_budget_includes_setup_and_conservatively_bounds_exit(self):
        launch = 645_630_000_000
        self.assertEqual(audit.elapsed(launch + 30_000_000_000_000, 29950.), 39901)
        with self.assertRaisesRegex(ValueError, 'Inconsistent'):
            audit.elapsed(launch + 30_000_000_000_000, 30002.)
        self.assertEqual(audit.elapsed(launch + 54_898_000_000_000, 35000.), 64799)
        with self.assertRaisesRegex(ValueError, 'cannot certify'):
            audit.elapsed(launch + 54_899_000_000_000, 35000.)

    def test_log_digest_and_summary(self):
        summary = {'ready': True, 'peak': 100}
        valid = PIN + ' ' + str(summary)
        audit.trace(['capturing', valid], PIN, summary)
        for lines in ([], [valid, valid], [valid, 'trailing error'], [valid[1:]],
                      [valid.replace('True', 'False')], [valid.replace(PIN, 'a' * 64)]):
            with self.assertRaises(ValueError):
                audit.trace(lines, PIN, summary)

    def test_rounded_log_not_equal_to_raw_timing(self):
        earlier, later, rec = trace_fixture()
        self.assertEqual(audit.budgets(earlier, later, rec), 40)
        for invalid in (later[:-1], later[::-1], later + later[-1:]):
            with self.assertRaises(ValueError):
                audit.budgets(earlier, invalid, rec)
        for k, v in [('69120', 9899.), ('279210', 99999.), ('72704', float('nan')),
                     ('32', 1.02), ('1', .01)]:
            changed = copy.deepcopy(rec)
            changed['timings'][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                audit.budgets(earlier, later, changed)

    def test_budget_provenance(self):
        old, current, rec = trace_fixture()
        for k, v in [('prior_seconds_upper', 9000), ('prior_logged_peak', 1),
                     ('resumed_peak', audit.PEAK + 1), ('cumulative_seconds_upper', 40000.)]:
            changed = copy.deepcopy(rec)
            changed['recovery'][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                audit.budgets(old, current, changed)
        rec['seconds'] = 54900.
        with self.assertRaises(ValueError):
            audit.budgets(old, current, rec)

    def test_both_score_side_outputs_are_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            job, run = 'd8804', root / 'results/d8804'
            code = root / 'code' / job
            code.mkdir(parents=True)
            run.mkdir(parents=True)
            (root / 'logs').mkdir()
            (code / 'code.py').write_bytes(b'abc')
            manifest = {'code.py': audit.digest(code / 'code.py')}
            package = hashlib.sha256(json.dumps(manifest, separators=(',', ':')).encode()).hexdigest()
            lock = dict(code=manifest, run=job)
            (run / 'lock.json').write_text(json.dumps(lock))
            files = {}
            for name in audit.SCORE_FILES:
                (run / name).write_bytes(b'xyz')
                files[name] = audit.digest(run / name)
            meta = dict(lock, lock=audit.digest(run / 'lock.json'), files=files,
                        inventory=audit.INVENTORY, seconds=10., summary={'ready': True})
            (run / 'receipt.json').write_text(json.dumps(meta))
            pin = audit.digest(run / 'receipt.json')
            (run / 'done.json').write_text(json.dumps(dict(receipt=pin)))
            (root / 'logs/d8804.log').write_text(pin + ' ' + str(meta['summary']) + '\n')
            with mock.patch.dict(audit.PACKAGES, {job: package}):
                args = root, job, pin, audit.SCORE_FILES
                self.assertEqual(audit.reviewed(*args)[0], meta)
                for name in audit.SCORE_FILES:
                    (run / name).write_bytes(b'xYz')
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Payload'):
                        audit.reviewed(*args)
                    (run / name).write_bytes(b'xyz')
                (run / 'failure.json').write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError, 'membership'):
                    audit.reviewed(*args)
