"""No real panels. Full role sizes, separate reader and poisoned excluded rows."""

from contextlib import contextmanager
from hashlib import sha1
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest import TestCase
from unittest.mock import Mock, patch

import l3_query_capture as teacher
import l3_query_source as source
import l3_query_student as student
from l3_query_frame import TOTAL, Panel, development, fingerprint, origin_pin, single
from l3_query_grading import COUNT
from l3_query_vectors import MEDIA
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_terminal import CENSUS, IDENTITY
import test_l3_query_capture as control
import test_l3_query_student as sparse
import test_l3_query_vectors as sample


ROOT = Path('/unused/L3')


def example(role, full=False):
    draw, roles, _, _ = sample.envelope()
    split = json.loads(roles.rsplit(b',"split":', 1)[1][:-2])
    topics = tuple(split[role])
    wanted = set(topics)
    n = TOTAL if full else 5346
    count = COUNT if full else n + 1
    qrels = b'qid\t-\tpid\trel\n' + b'id0\t\xff\n' * (count - n)
    qrels += b''.join(f'id{i}\t'.encode() + b'\xff\n' for i in range(n))
    queries = b'qid\ttext\n' + b''.join(
        f'id{i}\t '.encode() + (sample.example(i).encode() if i in wanted else b'\xff')
        + b' \r\n' for i in reversed(range(n)))
    draw['sources'] = {'queries.train.tsv': sha(queries), 'qrels.train.tsv': sha(qrels)}
    draw['order']['queries'] = sample.order_sha(f'id{i}' for i in range(n))
    draw['order']['documents'] = IDENTITY['order']
    questions = tuple(map(sample.example, topics))
    origin = origin_pin(draw)
    panel = Panel(role, topics, questions, origin, fingerprint(role, topics, questions, origin))
    scope, frozen = control.authority(panel)
    record, inputs, seal, _ = frozen
    record = encode(dict(json.loads(record), order=IDENTITY['order'])) + b'\n'
    scope = scope._replace(calibration=sha(record))
    return (draw, roles, qrels, queries), panel, scope, (record, inputs, seal, IDENTITY['order'])


@contextmanager
def custodian(inputs):
    draw, roles, qrels, queries = inputs
    oid = sha1(f'blob {len(queries)}\0'.encode() + queries, usedforsecurity=False).hexdigest()
    files = {'queries.train.tsv': (len(queries), oid),
             'qrels.train.tsv': (len(qrels), sha(qrels))}
    paths = {ROOT / 'results/ta3103/roles.json': roles,
             ROOT / 'cache/t2' / sha(qrels): qrels, ROOT / 'cache/t2' / oid: queries}
    with (patch.object(source, '_draw', return_value=draw),
          patch.object(teacher, 'MARKERS', control.MARK),
          patch.object(source, 'FILES', files),
          patch.object(source, 'raw', side_effect=paths.__getitem__)):
        yield paths


def issue(scope, frozen, guard=sample.guard):
    return source.issue(ROOT, scope.role, scope.document, scope.calibration, frozen, guard)


class OneRole(TestCase):
    def test_both_projection_and_raw_exclusions(self):
        ordinary = sample.envelope()
        for panel in development(*ordinary):
            self.assertEqual(single(ordinary[0], panel.role, *ordinary[1:]), panel)
            inputs, expected, scope, frozen = example(panel.role)
            with self.assertRaises(UnicodeDecodeError):
                development(*inputs)
            with custodian(inputs):
                given, data = issue(scope, frozen)
                self.assertEqual(given, scope)
                self.assertEqual(source.read(scope, frozen, lambda: data), expected)
                self.assertEqual(expected.questions, panel.questions)
                self.assertEqual(expected.topics, panel.topics)

    def test_other_ordinals_opaque(self):
        draw, roles, qrels, queries = sample.envelope()
        # Non-JSON in every other split, including the assignments before depth.
        parts = roles.rsplit(b',"split":', 1)
        depth = encode(json.loads(parts[1][:-2])['depth'])
        invalid = b'[\xff]'
        raw = (parts[0] + b',"split":{"depth":' + depth + b',"fit":' + invalid
               + b',"general":' + invalid + b',"reserved":' + invalid + b'}}\n')
        combined = b'[' + b','.join((invalid, depth, invalid, invalid)) + b']'
        edited = dict(draw, files={'roles.json': sha(raw)}, roles=sha(combined))
        panel = single(edited, 'depth', raw, qrels, queries)
        self.assertEqual(panel.questions, tuple(map(sample.example, panel.topics)))

    def test_previously_accepted_aggregates(self):
        directory = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
        receipt = json.loads((directory / 'l3-1-first.json').read_bytes())['draw']['receipt']
        paths = {ROOT / 'results/ta3103/receipt.json': encode(receipt) + b'\n',
                 ROOT / 'results/f3001/receipt.json': (directory / 'l3-0-f3001.json').read_bytes(),
                 ROOT / 'results/f3001/done.json': encode(dict(sha256=CENSUS)) + b'\n'}
        with (patch.object(source, 'raw', side_effect=paths.__getitem__),
              patch.object(source, 'parent', return_value=receipt['result'])):
            self.assertEqual(source._draw(ROOT), receipt['result'])
            paths[ROOT / 'results/f3001/receipt.json'] += b' '
            with self.assertRaisesRegex(ValueError, 'Parent pins'):
                source._draw(ROOT)

    def test_gate_before_draw_and_receive(self):
        _, _, scope, frozen = example('depth')
        denied = Mock(side_effect=AssertionError('Read before authorization'))
        with (patch.object(source, '_draw', denied),
              patch.object(teacher, 'MARKERS', control.MARK)):
            for request, proof in [
                (scope._replace(role='fit'), frozen), (scope, None),
                (scope._replace(document='a' * 64), frozen),
                (scope._replace(calibration='b' * 64), frozen),
                (scope, (*frozen[:2], '9' * 64, frozen[-1])),
            ]:
                with self.assertRaises(ValueError):
                    issue(request, proof)
                with self.assertRaises(ValueError):
                    source.read(request, proof, denied)
            denied.assert_not_called()

    def test_origin_bytes_and_guard(self):
        inputs, _, scope, frozen = example('general')
        with custodian(inputs) as paths:
            _, data = issue(scope, frozen)
            for payload in (data + b'\n', b'\xff', data[:-1]):
                with self.assertRaisesRegex(ValueError, 'Panel bytes'):
                    source.read(scope, frozen, lambda: payload)
            with self.assertRaisesRegex(ValueError, 'Panel envelope'):
                source.read(scope._replace(role='depth'), frozen, lambda: data)
            with self.assertRaisesRegex(ValueError, 'stop'):
                issue(scope, frozen, Mock(side_effect=[None] * 4 + [ValueError('stop')]))
            for key, raw in paths.items():
                paths[key] = raw[:-1] + b'?'
                with self.assertRaises(ValueError):
                    issue(scope, frozen)
                paths[key] = raw
            inputs[0]['roles'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'FIT draw'):
                issue(scope, frozen)

    def test_encoder_consumers(self):
        inputs, panel, scope, frozen = example('depth')
        with custodian(inputs):
            _, data = issue(scope, frozen)

        def read():
            return source.read(scope, frozen, lambda: data)

        model = sample.Teacher()
        with (sparse.isolated(), patch.object(teacher, 'teacher_inputs', return_value=(
                model, MEDIA, control.META)), patch.object(student, 'student_inputs',
                                                         return_value=(None, sample.predict))):
            dense = sparse.packet(teacher.capture(scope, read, None, sample.guard, frozen=frozen))
            codes = sparse.packet(student.capture(ROOT, scope, frozen, read, sample.guard))
            got, _ = student.receive(ROOT, scope, frozen, read, codes, dense, sample.guard)
            self.assertEqual(got.topics, panel.topics)


def worker():
    args, header, data = sys.stdin.buffer.read().split(b'\n', 2)
    grant, inputs, seal, order = json.loads(args)
    scope = teacher.Scope(*grant)
    frozen = header + b'\n', inputs, seal, order
    with (patch.object(teacher, 'MARKERS', control.MARK),
          patch.object(source, 'raw', side_effect=AssertionError('source in worker'))):
        panel = source.read(scope, frozen, lambda: data)
    print(json.dumps([len(panel.topics), panel.pin, sample.guard()]))


def rehearsal():
    signal.alarm(120)
    start = time.monotonic()
    results = {}
    for role in ('depth', 'general'):
        inputs, expected, scope, frozen = example(role, True)
        with custodian(inputs):
            actual, data = issue(scope, frozen)
        require(actual == scope, 'External pin')
        raw, *pins = frozen
        wire = encode([scope, *pins]) + b'\n' + raw + data
        proc = subprocess.run([sys.executable, '-B', __file__, 'reader'], input=wire,
                              capture_output=True, check=True, timeout=60)
        count, digest, peak = json.loads(proc.stdout)
        require(count == len(expected.topics) and digest == expected.pin, 'Reader output')
        results[role] = dict(count=count, payload_bytes=len(data), reader_peak_bytes=peak)
    return dict(synthetic=True, qids=TOTAL, judgment_rows=COUNT, roles=results,
                elapsed=time.monotonic() - start, peak_bytes=sample.guard())


if __name__ == '__main__':
    if sys.argv[1:] == ['reader']:
        worker()
    else:
        print(json.dumps(rehearsal(), sort_keys=True))
