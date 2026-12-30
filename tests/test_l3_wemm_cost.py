"""Historical aggregate replay and synthetic WeMM resource-accounting checks."""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from l3_dense_admit import PARENTS, TESTS
from l3_dense_batches import paired
from l3_dense_inventory import WITNESSES
from l3_supply import require
from l3_supply_run import encode, save, sha
from l3_train_guard import GIB
from l3_wemm_cost import (
    BUFFER, ROWS, _account, first_observation, geometry, profile, review,
)
from l3_wemm_stream import POLICY
from test_l3_dense_handoff import envelope
from test_l3_wemm_stream import N, base


def backtest(stamps):
    """Do not interpolate across d8801/d8803, startup or partial windows."""
    indices = [32, 256, 4096, *range(ROWS, 68608, ROWS), 69120, 72704,
               *range(9 * ROWS, 279210, ROWS), 279210]
    require(set(stamps) == set(map(str, indices)), 'Checkpoint set')
    previous = 0.
    for index in indices:
        value = stamps[str(index)]
        require(type(value) in (float, int) and previous < value < 64800, 'Checkpoint')
        previous = value
    intervals = []
    forecasts = []
    for run, start, last in (('d8801', 1, 8), ('d8803', 9, 34)):
        elapsed = []
        for step in range(start, last):
            a = step * ROWS
            b = a + ROWS
            y = stamps[str(b)] - stamps[str(a)]
            if elapsed:
                forecasts.append(dict(run=run, end=b, actual=y, last=elapsed[-1],
                                      cumulative=statistics.fmean(elapsed)))
            elapsed.append(y)
        intervals.append(len(elapsed))

    def summarize(k):
        ratios = [r['actual'] / r[k] for r in forecasts]
        errors = [abs(r[k] - r['actual']) / r['actual'] for r in forecasts]
        misses = [r['end'] for r in forecasts if r['actual'] > BUFFER * r[k]]
        return dict(mape=statistics.fmean(errors), worst_ratio=max(ratios), exceeded=misses)

    return dict(intervals=intervals, predictions=len(forecasts),
                last=summarize('last'), cumulative=summarize('cumulative'))


def replay(record):
    reports = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
    historic = json.loads((reports / 'l2-88c-results.json').read_bytes())
    require(record['verified_sha256'] == historic['terminal']['capture']
            and len(record['seconds']) == historic['terminal']['checkpoints'],
            'Historical source')
    raw = (reports / 'l3-0-e3001.json').read_bytes()
    require(sha(raw) == WITNESSES[1], 'PID summary')
    doc = json.loads(raw)['roles']['document']
    sample = doc['sample']['8192']
    work = sample['work']['padded']['chars']
    x = work['shards']
    require(len(x) == 16 and sum(x) == work['positions'] and sample['mismatches'] == 0,
            'PID coverage')
    return dict(historical=backtest(record['seconds']),
                pid_padded=dict(minimum=min(x), maximum=max(x), total=sum(x),
                                mean=statistics.fmean(x), cv=statistics.pstdev(x) /
                                statistics.fmean(x)),
                geometry=geometry(doc['prefix']['unique']))


def separate(root, name, package, inventory, result):
    """Realistic synthetic time origins; keep the 24-file pilot tests unchanged."""
    if not inventory:
        return envelope(root, name, package, inventory, result)
    out = root / 'results' / name
    header = dict(run=name, package=package, cpu=2, supervisor=80, start=6.)
    lock = dict(header, pid=100, start=6.1, offline=True, parents=PARENTS, inventory=inventory)
    locked = save(out / 'lock.json', lock)
    receipt = save(out / 'receipt.json', dict(
        lock, tests=TESTS, lock=locked, result=result, peak_kib=1024,
        peak_cuda=100 * 2 ** 20, elapsed=60., cpu_seconds=2.))
    save(out / 'done.json', dict(sha256=receipt))
    log = encode(header) + f'\nDone {name} {receipt}\nExit 0\n'.encode()
    (root / 'logs' / (name + '.log')).write_bytes(log)
    status = dict(header, cause=None, pid=100, code=0, log_sha256=sha(log), end=67.)
    final = save(root / 'logs' / (name + '.exit.json'), status)
    return name, receipt, final


def veto(i, a, texts, actual, encode_batch, sync, predict):
    calls = 0

    def altered(inputs, role):
        nonlocal calls
        x = encode_batch(inputs, role)
        calls += 1
        if i == 0 and calls == 129:
            x[0, -1] = 0.  # Only change the sign bit of one trial zero.
        return x

    ticks = iter([0., .0002, .001, .0011])
    return paired(i, a, texts, actual, altered, sync, predict, clock=lambda: next(ticks))


class Accounting(unittest.TestCase):
    def test_overlapping_runs(self):
        with TemporaryDirectory() as tmp:
            ref, args, _ = base(Path(tmp).resolve(), [str(i) for i in range(N)])
            with (
                patch('l3_dense_admit.contract', return_value=ref.spec),
                patch('l3_dense_admit.sources'),
            ):
                with self.assertRaisesRegex(ValueError, 'Overlapping producers'):
                    review(*args)

    def count_writes(self, root, ref, review_data):
        # Count actual calls in the real writer and seal, not filesystem traffic.
        import os

        from l3_dense_teacher import Teacher
        from l3_wemm_stream import extend, seal
        from test_l3_wemm_stream import forward, guard, segment

        parts, raw_sizes = [], []
        unpatched = Path.read_bytes

        def read(path):
            data = unpatched(path)
            if path.suffix == '.npy':
                raw_sizes.append(len(data))
            return data

        teacher = Teacher(forward, guard, None, None)
        w = review_data['work']
        with patch.object(Path, 'read_bytes', read), patch('os.fsync', wraps=os.fsync) as sync:
            for j, end in enumerate((w['first_end'], w['windows'])):
                folder = root / f'part{j}'
                parent = parts[-1].pin if parts else ref.anchor
                request = (parent, w['first_end'] if j else 0, end)
                record = extend(ref, parts, request, folder, teacher, ref.teacher, guard)
                parts.append(segment(folder, record))
            self.assertEqual(sync.call_count, w['new_window_fsyncs'])
            written = sum(p.stat().st_size for s in parts for p in s.folder.glob('*.npy'))
            self.assertEqual(len(raw_sizes), 2 * w['windows'])
            self.assertEqual(sum(raw_sizes), 2 * written)
            self.assertEqual(written, w['write_bytes'] + 128 * w['windows'])
            raw_sizes.clear()
            seal(ref, parts, guard)
            self.assertEqual(len(raw_sizes), w['windows'] + 16)
            self.assertEqual(sum(raw_sizes), w['seal_bytes'] + 128 * len(raw_sizes))

        first = first_observation(ref, review_data, parts[0], 60.)
        self.assertFalse(first['authorized'])
        self.assertAlmostEqual(first['reference_s'] + first['residual_s'], 60.)
        self.assertEqual(first['over_screen'], first['ratio_to_pilot'] > 1.35)
        with self.assertRaises(ValueError):
            first_observation(ref, review_data, parts[0], 1.e-12)
        with self.assertRaises(ValueError):
            first_observation(ref, review_data, parts[1], 60.)

    def exercise(self, mismatch):
        with ExitStack() as ctx:
            root = Path(ctx.enter_context(TemporaryDirectory())).resolve()
            texts = [str(i).zfill(6 + i % 7) for i in range(N)]
            ctx.enter_context(patch('test_l3_wemm_stream.envelope', separate))
            if mismatch:
                ctx.enter_context(patch('test_l3_wemm_stream.faster', veto))
            ref, args, _ = base(root, texts)
            ctx.enter_context(patch('l3_dense_admit.contract', return_value=ref.spec))
            ctx.enter_context(patch('l3_dense_admit.sources'))
            space = ctx.enter_context(patch('l3_wemm_cost.shutil.disk_usage'))
            space.return_value.free = 16 * GIB if mismatch else 60 * GIB
            verdict = review(*args)
            t, w = verdict['compute'], verdict['work']
            self.assertFalse(verdict['authorized'])
            self.assertEqual(verdict['policy'], POLICY)
            self.assertEqual(verdict['payload_floor_met'], not mismatch)
            self.assertEqual(verdict['first_request'], [ref.anchor, 0, 18])
            self.assertEqual(t['veto'], mismatch)
            self.assertEqual(t['challenger_review'], not mismatch)
            self.assertEqual(t['paired'], 1 if mismatch else 16)
            self.assertAlmostEqual(t['reference_s'], .0002 * 16)
            self.assertAlmostEqual(t['paired_token_s'], .0001 * t['paired'])
            self.assertAlmostEqual(t['reference_s'] + t['paired_token_s'] +
                                   t['mixed_residual_s'] + t['outside_windows_s'], 60.)
            self.assertAlmostEqual(t['raw_compute_s'], .0002 * (N - 8192) / 512)
            self.assertAlmostEqual(t['first_review_compute_s'], .0002 * 16 * 1.35)
            self.assertEqual(w['write_bytes'], 8561 * 16384)
            self.assertEqual(w['seal_bytes'], N * 16384)
            self.assertEqual(w['pilot_read_per_open'], 128 * 2 ** 20)
            self.assertEqual(w['new_window_fsyncs'], 19 * 3)
            self.assertEqual(sum(b - a for a, b in w['first_ranges']), 8192)
            self.assertEqual(w['first_ranges'][-1], [15360, 15872])
            self.assertEqual(len(verdict['windows']), 16)
            if mismatch:
                self.count_writes(root, ref, verdict)
            bad = list(args)
            bad[-1] = [args[-1][0], 'f' * 64]
            with self.assertRaises(ValueError):
                review(*bad)
            return verdict

    def test_after_veto(self):
        self.exercise(True)

    def test_positive_screen(self):
        self.exercise(False)

    def test_real_shape(self):
        x = geometry(2301297)
        self.assertEqual(x['remaining'], 2293105)
        self.assertEqual(x['windows'], 4481)
        self.assertEqual(x['first_ranges'][:3], [[0, 32], [32, 256], [256, 512]])
        self.assertEqual(x['first_end'], 18)
        self.assertEqual(x['first_ranges'][-1], [7680, 8192])
        self.assertEqual(x['batches'], 573277)
        self.assertEqual(x['batch_remainders'], [1])
        self.assertEqual(x['logical_bytes'], (2293105 * 3 + 2301297) * 16384)
        self.assertEqual(x['new_window_fsyncs'], 13443)
        self.assertEqual(x['free_floor_plus_payload'], 16 * GIB + 37570232320)
        with self.assertRaises(ValueError):
            geometry(8192)

    def test_overhead(self):
        x = geometry(2301297)
        t = dict(buffered_compute_s=90.)
        for m in (1, 10):
            s = profile(x, t, m, 100., .25, 60.)
            self.assertEqual(s['projected_s'], 90. + 100. * m + 4481 / 4 + 60.)
            self.assertEqual(s['pilot_reread_bytes'], m * 128 * 2 ** 20)
        for a in (0, 4482, True, .01):
            with self.assertRaises(ValueError):
                profile(x, t, a, 0., 0., 0.)
        for a in (math.nan, math.inf, -1., True):
            with self.assertRaises(ValueError):
                profile(x, t, 1, 0., a, 0.)

    def test_clock(self):
        worker = dict(start=1.25, elapsed=2., peak_kib=10, peak_cuda=100, cpu_seconds=1.)
        with self.assertRaises(ValueError):
            _account(worker, encode(dict(start=1., end=3.)))

    def test_bad_series(self):
        for stamps in ({}, {'32': 2.}):
            with self.assertRaises(ValueError):
                backtest(stamps)


if __name__ == '__main__':
    if sys.argv[1:] == ['--replay']:
        print(json.dumps(replay(json.load(sys.stdin)), allow_nan=False))
    else:
        unittest.main()
