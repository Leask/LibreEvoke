"""Synthetic role handoff and order regressions. No GPU or real questions."""

from contextlib import ExitStack
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import l3_query_capture as capture
import l3_query_coefficient as fit
from l3_query_frame import calibration_panel, fingerprint
from l3_query_frozen import encoder_key
from l3_query_vectors import MEDIA, dense, join, pin
from l3_supply import require
from l3_supply_run import encode, sha
from l3_wemm_stream import teacher_key
import test_l3_query_coefficient as coeff
import test_l3_query_vectors as sample


MARK = sha(encode(sorted(MEDIA)))
META = dict(role='query', prompt='processor(text=text)', markers=MARK,
            upstream_warmup=dict(role='document', tf32=False, batch=4,
                                 warmup=sha(b'synthetic'),
                                 probe=dict(examples=4, dim=4096, seconds=.2,
                                            cos_min=1., peak_mib=10)))


def authority(panel):
    role = panel.role
    doc = teacher_key(META['upstream_warmup'])
    if role == 'fit':
        return capture.Scope(role, panel.pin, doc, None), None
    inputs, seal, order = ('1' * 64, '2' * 64, '3' * 64)
    raw = encode(dict(version='L3.4j', inputs=inputs, seal=seal, order=order,
                      topics=256, positions=1280, slots=1280, origin=panel.origin,
                      encoder=encoder_key(META),
                      primary=dict(beta=.5, dense_energy=1., bm25_energy=4.))) + b'\n'
    return capture.Scope(role, panel.pin, doc, sha(raw)), (raw, inputs, seal, order)


def pack(panel):
    scope, frozen = authority(panel)
    teacher = sample.Teacher()
    with (patch.object(capture, 'MARKERS', MARK),
          patch.object(capture, 'teacher_inputs', return_value=(teacher, MEDIA, META))):
        pair = capture.capture(scope, lambda: panel, None, sample.guard, frozen=frozen)
    return teacher, *pair


def restore(panel, record, data, expected):
    scope, frozen = authority(panel)
    with (patch.object(capture, 'MARKERS', MARK),
          patch.object(capture, 'teacher_inputs', side_effect=AssertionError('Load'))):
        return capture.verify(scope, panel, record, data, expected, sample.guard, frozen=frozen)


class QueryCalls(unittest.TestCase):
    def test_role_guard_before_read(self):
        fit_panel, depth, _ = sample.inputs()
        scope, frozen = authority(depth)
        read = Mock(side_effect=AssertionError('Opened role'))
        for request, proof in [(scope, None), (scope._replace(calibration='a' * 64), frozen),
                               (scope, (*frozen[:2], '4' * 64, frozen[3])),
                               (authority(fit_panel)[0], frozen)]:
            with self.assertRaises(ValueError):
                capture.capture(request, read, None, sample.guard, frozen=proof)
        read.assert_not_called()
        with patch.object(capture, 'MARKERS', MARK):
            with self.assertRaisesRegex(ValueError, 'Calibration teacher'):
                capture.capture(scope._replace(document='a' * 64), read, None, sample.guard,
                                frozen=frozen)
            read.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Teacher panel'):
                capture.capture(scope, lambda: fit_panel, None, sample.guard, frozen=frozen)

    def test_singleton_and_cpu_verifier(self):
        panel = sample.inputs()[1]
        teacher, record, data = pack(panel)
        self.assertEqual((len(teacher.calls), len(teacher.calls[-1])), (315, 1))
        self.assertEqual(len(data), 1251 * 4096 * 4)
        child = """
import sys
sys.path[:0] = sys.argv[2:]
from test_l3_query_capture import restore, sample, pin
panel = sample.inputs()[1]
row = sys.stdin.buffer.readline()
v, _ = restore(panel, row, sys.stdin.buffer.read(), sys.argv[1])
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
print(pin(v))
"""
        tests = Path(__file__).resolve().parent
        p = subprocess.run([sys.executable, '-B', '-c', child, sha(record),
                            tests, tests.parent / 'scripts'],
                           input=record + data, capture_output=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertEqual(p.stdout.decode().strip(), json.loads(record)['query'])

    def test_wrong_scatter_before_hash(self):
        panel = sample.inputs()[1]
        student = sample.vectors(panel)
        control = dense(panel, sample.Teacher(), MEDIA, sample.guard)
        first = sorted(range(32), key=lambda i: len(panel.questions[i]))
        batch = [i for i in first[4:8] if i >= 2]
        for i, j in [(batch[0], batch[1]), (255, 512)]:
            def swap(*args):
                result = dense(*args)
                x = result.vectors.copy()
                x[[i, j]] = x[[j, i]]
                return result._replace(vectors=x)

            wrong = swap(panel, sample.Teacher(), MEDIA, sample.guard)
            self.assertNotEqual(pin(wrong), pin(control))
            # The old join checks transport, not what the teacher received.
            join(panel, student, wrong, sparse_pin=pin(student), dense_pin=pin(wrong))
            with patch.object(capture, 'dense', side_effect=swap):
                _, record, data = pack(panel)
            self.assertEqual(json.loads(record)['query'], pin(wrong))
            with self.assertRaisesRegex(ValueError, 'Teacher placement'):
                restore(panel, record, data, sha(record))

    def test_corruption(self):
        panel = sample.inputs()[0]
        _, record, data = pack(panel)
        with self.assertRaisesRegex(ValueError, 'Query receipt'):
            restore(panel, record, data, 'a' * 64)
        with self.assertRaisesRegex(ValueError, 'Query bytes'):
            restore(panel, record, data[:-1], sha(record))

        def reject(reason, body=data, **changes):
            values = dict(json.loads(record), **changes)
            values['body'] = sha(body)
            raw = encode(values) + b'\n'
            with self.assertRaisesRegex(ValueError, reason):
                restore(panel, raw, body, sha(raw))

        reject('Query permutation', schedule='0' * 64)
        reject('Teacher placement', lengths=[5] * 256)
        reject('Teacher placement', calls=65)
        reject('Teacher lineage', meta=dict(META, markers='a' * 64))
        bad = np.frombuffer(data, '<f4').copy()
        bad[0] = np.nan
        reject('Query vectors', bad.tobytes())
        # Flipping the sign of zero in the last solo row preserves its cosine.
        bad = np.frombuffer(data, '<f4').copy()
        self.assertEqual(bad[-1], 0.)
        bad[-1] = -0.
        reject('Teacher placement', bad.tobytes())

    def test_permuted_model_inputs(self):
        panel = sample.inputs()[0]
        control = pack(panel)[1]

        def misroute(source, teacher, markers, guard):
            # Alter the text order at the call boundary, but keep the
            # original Panel, output shapes, schedule and two solo probes.
            def forward(texts, role):
                if len(texts) == 4 and not set(texts).intersection(panel.questions[:2]):
                    texts = texts[::-1]
                return teacher.encode(texts, role)

            return dense(source, teacher._replace(encode=forward), markers, guard)

        with patch.object(capture, 'dense', side_effect=misroute):
            _, record, data = pack(panel)
        self.assertEqual(json.loads(control)['schedule'], json.loads(record)['schedule'])
        with self.assertRaisesRegex(ValueError, 'Teacher placement'):
            restore(panel, record, data, sha(record))

    def test_long_marker(self):
        panel = sample.inputs()[0]
        rows = ('x' * 780 + '<audio>', *panel.questions[1:])
        changed = panel._replace(questions=rows)
        changed = changed._replace(pin=fingerprint(*changed[:-1]))
        with self.assertRaisesRegex(ValueError, 'Unsafe query marker'):
            pack(changed)

    def test_same_calibration(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        archive = type('Synthetic', (coeff.archive.Reference,), {})
        stack.callback(archive.doClassCleanups)
        archive.setUpClass()
        args = coeff.setup(archive)
        pins, expected, ref, grid, q, meta, docs, guard = args
        raw, _, _, _ = coeff.envelope(archive)
        draw = json.loads(raw['ta3103', 'receipt.json'])['result']
        panel = calibration_panel(draw, SimpleNamespace(topics=grid.binding.topics),
                                  raw['source', 'qrels.train.tsv'],
                                  raw['source', 'queries.train.tsv'])
        lookup = dict(zip(panel.questions, q.vectors, strict=True))

        def predict(xs):
            return list(map(len, xs))

        def forward(xs, role):
            self.assertEqual(role, 'query')
            return np.stack([lookup[s] for s in xs])

        teacher = capture.Teacher(forward, guard, predict, predict)
        scope = capture.Scope('fit', panel.pin, teacher_key(ref.teacher), None)
        with (patch.object(capture, 'MARKERS', MARK),
              patch.object(capture, 'teacher_inputs', return_value=(teacher, MEDIA, meta))):
            rec, data = capture.capture(scope, lambda: panel, None, guard)
            restored, header = capture.verify(scope, panel, rec, data, sha(rec), guard)
        baseline = fit.receipt(*args)
        self.assertEqual(fit.verify(baseline, pins, expected, ref, grid,
                                    restored, header, docs, guard), sha(baseline))


def rehearsal():
    signal.alarm(120)
    start = time.monotonic()
    report = {}
    for panel in sample.inputs():
        n = len(panel.topics)
        teacher, record, data = pack(panel)
        result, meta = restore(panel, record, data, sha(record))
        sample.verify_order(panel, teacher, result)
        old = dense(panel, sample.Teacher(), MEDIA, sample.guard)
        require(pin(old) == pin(result) and meta == META and not result.vectors.flags.writeable,
                'Query parity')
        if panel.role != 'fit':
            student = sample.vectors(panel)
            joined = join(panel, student, result, sparse_pin=pin(student), dense_pin=pin(old))
            require(np.array_equal(joined.topics, panel.topics), 'Student join')
            del student, joined
        report[panel.role] = dict(rows=n, calls=len(teacher.calls), payload_bytes=len(data),
                                  receipt_bytes=len(record), tail=len(teacher.calls[-1]))
        del old, result, data
    return dict(synthetic=True, peak_bytes=sample.guard(), seconds=time.monotonic() - start,
                roles=report)


if __name__ == '__main__':
    print(json.dumps(rehearsal()))
