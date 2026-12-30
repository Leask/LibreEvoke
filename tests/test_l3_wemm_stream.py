"""Same-schedule continuation with real files, synthetic teacher and no GPU."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import l3_dense_admit as admit
import l3_wemm_stream as stream
from l3_dense_batches import paired, windows
from l3_dense_inventory import BLOCK, prepare, samples
from l3_dense_pilot import capture, schedule
from l3_dense_readout import Queries, dots
from l3_dense_teacher import PINS, REVISION, TOKENIZER, VERSIONS, Teacher
from l3_supply_run import encode, save, sha
from l3_train_guard import digest
from test_l3_dense_handoff import envelope
from test_l3_dense_inventory import fixture


N = 32 * BLOCK + 369


def guard():
    pass


def forward(texts, role):
    if role != 'document' or not 0 < len(texts) <= 4:
        raise AssertionError('Forward contract')
    ids = list(map(int, texts))
    x = np.zeros((len(ids), 4096), dtype='<f4')
    for j, i in enumerate(ids):
        other = ids[(j + 1) % len(ids)]
        x[j, 0] = .5 if i % 2 else -.5
        x[j, 1] = .5 if j < 2 else -.5
        x[j, 2 + i % 2000] = .5
        x[j, 2048 + other % 2000] = -.5
        x[j, -1] = -0.
    return x


def oracle(texts):
    """Explicit stable character ordering and scatter, without any scheduler."""
    order = sorted(range(len(texts)), key=lambda j: (len(texts[j]), j))
    x = np.empty((len(texts), 4096), dtype='<f4')
    for i in range(0, len(texts), 4):
        indices = order[i:i + 4]
        x[indices] = forward([texts[j] for j in indices], 'document')
    return x


def faster(i, *args):
    # Known synthetic positive screen; should still never switch the policy.
    ticks = iter([0., .0001, .001, .0012] if i % 2 else [0., .0002, .001, .0011])
    return paired(i, *args, clock=lambda: next(ticks))


def base(root, texts):
    tg, th = 'tg3501', 'th3501'
    for name in ('logs', 'code/' + tg, 'code/' + th, 'cache/t2'):
        (root / name).mkdir(parents=True)
    for run in (tg, th, 'u3001', 'e3001'):
        folder = root / 'results' / run
        folder.mkdir(parents=True)
        if run not in (tg, th):
            (folder / 'receipt.json').write_bytes(b'{}')
    raw, spec, _ = fixture(texts)
    (root / 'cache/t2' / spec.digest).write_bytes(raw)
    package = admit.package(root / 'code' / tg)
    out = root / 'results' / tg
    with patch('l3_dense_inventory.contract', return_value=spec):
        info = prepare(root, out)
    info['file'] = digest(out / 'mapping.npz')
    first = list(envelope(root, tg, package, [], info))
    with patch('l3_dense_admit.contract', return_value=spec):
        source, plan = admit.mapping(root, package, first)
    teacher = Teacher(forward, guard, lambda xs: list(map(len, xs)), lambda xs: list(map(len, xs)))
    folder = root / 'results' / th / 'vectors'
    # The envelope and both arms use synthetic seconds, not disk latency.
    with (redirect_stdout(StringIO()), patch('l3_dense_pilot.paired', faster),
          patch('l3_dense_pilot.time') as clock):
        clock.monotonic.side_effect = (0., 1.)
        result = capture(folder, source, plan, teacher, guard)
    meta = dict(sources=PINS, versions=VERSIONS, revision=REVISION, seed=27001,
                role='document', tf32=False, batch=4, tokenizer=TOKENIZER,
                probe=dict(cos_min=1., examples=4, dim=4096, seconds=.01, peak_mib=100),
                warmup=sha(b'fixture'))

    def realistic(path, data):
        if path.name == 'receipt.json':
            data = dict(data, peak_cuda=100 * 2 ** 20)
        return save(path, data)

    with patch('test_l3_dense_handoff.save', realistic):
        second = list(envelope(root, th, package, first, dict(teacher=meta, pilot=result)))
    exits = [save(root / 'logs' / (name + '.wait.json'),
                  dict(run=name, exit_sha256=pin, supervisor=80, returncode=0))
             for name, _, pin in (first, second)]
    args = root, package, first, second, exits
    with patch('l3_dense_admit.contract', return_value=spec), patch('l3_dense_admit.sources'):
        ref = stream.open_reference(*args)
    return ref, args, result


def segment(folder, record):
    return stream.Segment(folder, record, sha(encode(record)))


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = cls.root = Path(tmp.name).resolve()
        cls.texts = [str(i).zfill(6 + i % 7) for i in range(N)]
        rows = list(cls.texts)
        rows.insert(BLOCK + 2, rows[0])
        rows.append(rows[1])
        cls.ref, cls.args, cls.pilot = base(root, rows)
        cls.visits = []

        def track(xs, role):
            cls.visits.extend(map(int, xs))
            return forward(xs, role)

        def forbidden(_):
            raise AssertionError('Challenger called')

        teacher = cls.teacher = Teacher(track, guard, forbidden, forbidden)
        ref = cls.ref
        cls.meta = dict(ref.teacher, probe=dict(ref.teacher['probe'], seconds=.02))
        cls.parts = []
        rest = schedule(N, samples(N))
        for i, end in enumerate((2, 10, len(rest))):
            out = root / f'part-{i}'
            parent = cls.parts[-1].pin if i else ref.anchor
            request = parent, (0, 2, 10)[i], end
            result = stream.extend(ref, cls.parts, request, out, teacher, cls.meta, guard)
            cls.parts.append(segment(out, result))
        cls.summary = stream.seal(ref, cls.parts, guard)
        cls.pin = sha(encode(cls.summary))

    def test_coverage(self):
        self.assertTrue(self.pilot['screen']['review'])
        excluded = {i for a in samples(N) for i in range(a, a + BLOCK)}
        self.assertEqual(sorted(self.visits), sorted(set(range(N)) - excluded))
        self.assertEqual(sum(s.record['rows'] for s in self.parts), N - 8192)
        self.assertEqual(len(self.summary['vectors']), 33)
        size = sum(p.stat().st_size for p in self.root.rglob('*.npy'))
        self.assertLess(size, 400 * 2 ** 20)
        print('Continuation', N, len(self.visits), len(self.parts), size)

    def test_uninterrupted_and_signed(self):
        query = np.zeros((3, 4096), '<f4')
        query[np.arange(3), [0, 1, 2049]] = 1.
        queries = Queries(np.arange(3), query, sha(query), ((), (), ()))
        head = np.concatenate([oracle(self.texts[a:b]) for a, b in
                               ((0, 32), (32, 256), (256, 512))])
        self.assertNotEqual(sha(head), sha(oracle(self.texts[:512])))
        expected = np.empty((3, N))
        for i, pin in enumerate(self.summary['vectors']):
            a = i * BLOCK
            target = head if not a else oracle(self.texts[a:a + BLOCK])
            self.assertEqual(pin, sha(target))
            expected[:, a:a + len(target)] = target[:, [0, 1, 2049]].T
        slots = list(range(N))
        slots.insert(BLOCK + 2, 0)
        slots.append(1)
        corpus, source = stream.reader(self.ref, self.parts, self.summary, self.pin, guard)
        actual = np.concatenate([tile for _, _, tile in dots(corpus, source, queries)], axis=1)
        np.testing.assert_array_equal(actual, expected[:, slots])
        print('Signed scores', actual.shape, 'logical hashes', len(self.summary['vectors']))

    def test_incomplete_and_disordered(self):
        x, y, z = self.parts
        for parts in ([], [x, y], [x, z], [y, x, z], [x, x, y, z]):
            with self.assertRaisesRegex(ValueError, 'Incomplete coverage|chain'):
                next(stream.blocks(self.ref, parts, guard))
        for edit in (dict(begin=3), dict(ranges=y.record['ranges'][::-1]),
                     dict(end=11), dict(marks=y.record['marks'][:-1])):
            bad = segment(y.folder, dict(y.record, **edit))
            with self.assertRaisesRegex(ValueError, 'Continuation range'):
                stream.layout(self.ref, [x, bad])
        wrong = segment(y.folder, dict(y.record, parent='f' * 64))
        with self.assertRaisesRegex(ValueError, 'Continuation chain'):
            stream.layout(self.ref, [x, wrong])
        with self.assertRaisesRegex(ValueError, 'Stream seal'):
            stream.reader(self.ref, self.parts, self.summary, '0' * 64, guard)

    def test_wrong_teacher_before_forward(self):
        out = self.root / 'wrong'
        for edit in (dict(role='query'), dict(warmup='a' * 64), dict(revision='a' * 40),
                     dict(seed=13), dict(batch=8), dict(tf32=True)):
            with self.assertRaisesRegex(ValueError, 'Teacher'):
                request = self.ref.anchor, 0, 1
                stream.extend(self.ref, [], request, out, self.teacher,
                              dict(self.meta, **edit), guard)
            self.assertFalse(out.exists())

    def test_failed_or_missing_supervisor(self):
        for ends in ([], self.args[-1][:1], [self.args[-1][0], 'a' * 64]):
            with self.assertRaisesRegex(ValueError, 'witness'):
                stream.open_reference(*self.args[:-1], ends)

    def test_stale_checkpoint(self):
        folder = self.root / 'stale'
        request = self.parts[0].pin, 2, 10
        for parts in ([], self.parts[:2]):
            with self.assertRaisesRegex(ValueError, 'Unexpected continuation'):
                stream.extend(self.ref, parts, request, folder, self.teacher, self.meta, guard)
        self.assertFalse(folder.exists())

    def test_inconsistent_peak_and_elapsed(self):
        root, package, _, pilot, _ = self.args
        doc = admit.terminal(root, pilot[0], package, *pilot[1:])
        args = self.ref.pilot, samples(N)
        with self.assertRaisesRegex(ValueError, 'CUDA accounting'):
            stream.resources(dict(doc, peak_cuda=100), *args)
        for wall in (None, 0., 1.e-9, 5.):
            bad = deepcopy(doc)
            result = bad['result']['pilot']
            if wall is None:
                del result['wall_seconds']
            else:
                result['wall_seconds'] = wall
            with self.assertRaisesRegex(ValueError, 'Pilot time'):
                stream.resources(bad, *args)

    def test_altered_files(self):
        out = self.parts[0].folder
        extra = out / 'extra'
        extra.touch()
        try:
            with self.assertRaisesRegex(ValueError, 'Window set'):
                next(stream.blocks(self.ref, self.parts, guard))
        finally:
            extra.unlink()
        for key in ('npy', 'json'):
            path = out / ('document-0000000.' + key)
            raw = path.read_bytes()
            try:
                path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, 'Continuation'):
                    next(stream.blocks(self.ref, self.parts, guard))
            finally:
                path.write_bytes(raw)

    def test_no_automatic_retry(self):
        out = self.root / 'partial'
        out.mkdir()
        (out / 'document-0000000.npy').touch()
        with self.assertRaises(FileExistsError):
            request = self.ref.anchor, 0, 1
            stream.extend(self.ref, [], request, out, self.teacher, self.meta, guard)


class Census(unittest.TestCase):
    def test_after_exit_file(self):
        script = """
from pathlib import Path
import os
import sys
sys.path.insert(0, sys.argv[3])
from l3_supply_run import save

run = sys.argv[2]
save(Path(sys.argv[1]) / (run + '.exit.json'), dict(code=0, supervisor=os.getpid()))
if run == 'tg3502':
    raise OSError('injected directory sync failure')
"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            logs = root / 'logs'
            logs.mkdir()
            for run in ('tg3501', 'tg3502'):
                scripts = Path(__file__).resolve().parents[1] / 'scripts'
                cmd = [sys.executable, '-B', '-c', script, str(logs), run, scripts]
                with subprocess.Popen(cmd, stderr=subprocess.DEVNULL) as child:
                    if run == 'tg3501':
                        pin = stream.observe(root, run, child)
                        self.assertEqual(pin, digest(logs / (run + '.wait.json')))
                    else:
                        with self.assertRaisesRegex(ValueError, 'did not finish'):
                            stream.observe(root, run, child)
                    self.assertNotEqual(child.pid, 0)
                    self.assertEqual(child.returncode == 0, run == 'tg3501')
                    path = logs / (run + '.exit.json')
                    self.assertEqual(path.read_bytes(), encode(dict(code=0,
                                     supervisor=child.pid)) + b'\n')
                    waited = dict(run=run, supervisor=child.pid, returncode=child.returncode,
                                  exit_sha256=digest(path))
                    self.assertEqual((logs / (run + '.wait.json')).read_bytes(),
                                     encode(waited) + b'\n')

    def test_target_geometry(self):
        n = 2301297
        pilot = samples(n)
        steps = schedule(n, pilot)
        self.assertEqual(len(steps), 4481)
        self.assertEqual(steps[:3], [(0, 32), (32, 256), (256, 512)])
        self.assertEqual(steps[-1], (n - 369, n))
        combined = sorted(steps + [(a, a + 512) for a in pilot])
        self.assertEqual(combined, list(windows(n)))
        self.assertEqual(sum(b - a for a, b in steps), n - 8192)
        self.assertTrue(all(x[1] == y[0] for x, y in zip(combined, combined[1:])))
