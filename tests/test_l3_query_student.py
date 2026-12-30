"""L3.4 development dispatch with fabricated text and no actual query forward."""

from contextlib import contextmanager
import json
from pathlib import Path
import signal
import sys
import time
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import l3_query_student as student
from l3_dense_readout import Judgments, score
from l3_query_frozen import plan
from l3_query_grading import Group, Study
from l3_query_ledgers import bind, head_pins
from l3_query_vectors import MEDIA, dense, pin
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_heads import ALPHA, SPARSE, Bank, score_one, validate
from l3_train_readout import project
from l3_train_spectrum import unpack
from l3_train_terminal import LEXICAL
import test_l3_query_capture as teacher
import test_l3_query_vectors as sample
from test_l3_lex_score import fixture
from test_l3_signed_readout import batches, mapping
from test_l3_stream import ORDER, stream
from test_l3_train_heads import source


ROOT = Path('/unused/L3')


@contextmanager
def isolated():
    with (patch.object(student.teacher, 'MARKERS', teacher.MARK),
          patch.object(student, 'lexical', return_value=sample.probe),
          patch.object(student, 'cpu_tokenizer', return_value=None),
          patch('l3_dense_binding.raw_inputs', sample.raw_tokens),
          patch('l3_dense_binding.witness', sample.verify_tokens)):
        yield


def packet(pair):
    return student.Packet(*pair, sha(pair[0]))


def prepare(panel):
    scope, frozen = teacher.authority(panel)
    calls = []

    def predict(codes):
        calls.append(len(codes))
        return sample.predict(codes)

    with (isolated(), patch.object(student, 'student_inputs',
                                   return_value=(None, predict)) as load):
        args = ROOT, scope, frozen, lambda: panel, sample.guard
        result = packet(student.capture(*args))
        load.assert_called_once_with(ROOT.parent)
    require(calls == [8] * (len(panel.topics) // 8) + ([1] if panel.role == 'depth' else []),
            'Student calls')
    return result, packet(teacher.pack(panel)[1:])


def compare(item, panel, model):
    """Compare all input coordinates, then both scorers at the schedule edges."""
    direct = sample.vectors(panel)
    baseline = dense(panel, sample.Teacher(), MEDIA, sample.guard)
    old = bind(panel, direct, baseline, sparse_pin=pin(direct), dense_pin=pin(baseline))
    require(old.digest() == item.digest() and direct.terms == item.student.terms, 'Identity')
    for field, _, _ in student.FIELDS:
        x, y = getattr(direct, field), getattr(item.student, field)
        require(not y.flags.writeable and x.tobytes() == y.tobytes(), 'Student coordinates')
    positions = [0, 7, 8, 31, 32, 255, 256, 511, 512, 1023, 1024, len(panel.topics) - 1]
    q = item.signed()[2]
    ids = q.topics[positions]
    docs = np.zeros((2, 4096), '<f4')
    docs[0, ids[0] % 4096] = docs[1, ids[-1] % 4096] = 1.
    ref = mapping(np.arange(2, dtype='<i4'), docs)
    lex = fixture(['z', 'a'])
    terms = tuple(tuple(sorted(set(sample.probe(sample.example(i))))) for i in ids)
    truth = Judgments(ORDER, ids, tuple(([0, 1], [3, 0]) for _ in ids))
    oracle = np.zeros((len(ids), 4096), '<f4')
    oracle[np.arange(len(ids)), ids % 4096] = 1.

    def signed(v, t):
        view = q._replace(topics=ids, terms=t, vectors=v, digest=sha(v))
        return score(ref, batches(docs), view, truth, lex, lexical_order=ORDER, beta=.5)

    require(signed(oracle, terms) == signed(q.vectors[positions],
            tuple(q.terms[j] for j in positions)), 'Signed comparison')
    index = stream(np.eye(2, dtype='f2'))
    for i, j in enumerate(positions):
        w = np.asarray([1., 1 + int(ids[i]) % 7])
        eye = np.eye(128)[:2]
        args = model, index, lex, ORDER
        oracle = score_one(*args, ([0, 1], w, eye, eye), terms[i], *truth.rows[i])
        row = item.student.row(j)
        results = score_one(*args, row, q.terms[j], *truth.rows[i])
        require(tuple(results) == SPARSE and results == oracle, 'Reader columns')
        # With two orthogonal states the learned mass shift has a closed form.
        offset = model.weights[:, 0, 0] - model.weights[:, 1, 1]
        transfer = offset * w.prod() / w.sum()
        expected = w + np.column_stack([transfer, -transfer])
        np.testing.assert_allclose(project(*row, model.weights).weights[1:],
                                   expected, atol=1e-14, rtol=0.)
    return dict(identity=item.digest(), boundaries=len(ids), topics=len(q.topics))


def coordinates(model):
    """Probe each W[atom, token] once. Compare against indexing, not matmul."""
    eye = np.eye(128)
    q = np.arange(1, 65, dtype=float)
    peak, swapped = 0., 0
    for row in range(0, 128, 64):
        ids = np.arange(row, row + 64)
        for col in range(128):
            h = np.repeat(eye[col:col + 1], 64, axis=0)
            expected = model.weights[:, ids, col]
            center = (expected * q).sum(axis=1, keepdims=True) / q.sum()
            reference = q + q * (expected - center)
            actual = project(ids, q, h, eye[ids], model.weights).weights[1:]
            peak = max(peak, float(np.max(np.abs(reference - actual))))
            reverse = project(ids, q, eye[ids], h, model.weights).weights[1:]
            swapped += int((np.max(np.abs(reference - reverse), axis=1) > 1e-12).sum())
    require(peak <= 1e-12, 'Wrong matrix orientation')
    return dict(coordinates=model.weights.size, maximum=peak,
                changed_swaps=swapped, swap_trials=256 * len(model.weights))


def schedule(frozen, scopes, roles, meta, model):
    raw, inputs, seal, order = frozen
    groups = [Group(x.role, x.origin, order, x.topics, (), ()) for x in roles]
    study = Study((), *groups)
    audit = dict(order=order, lexical_pin=LEXICAL, scored=False, tiles={'df': '9' * 64})
    result = plan(raw, accepted=scopes[0].calibration, inputs=inputs, seal=seal,
                  order=order, parents='8' * 64, sparse=audit, study=study,
                  roles=roles, encoders=meta, bank=model)
    require(result.beta == .5 and result.queries == tuple(x.digest() for x in roles)
            and result.heads == head_pins(model), 'Reader plan')
    return result.digest()


def rehearse(model):
    start = time.monotonic()
    panels = sample.inputs()[1:]
    scopes = tuple(teacher.authority(x)[0] for x in panels)
    frozen = teacher.authority(panels[0])[1]
    readers = tuple(lambda x=x: x for x in panels)
    students, teachers = zip(*(prepare(p) for p in panels), strict=True)
    with (isolated(), patch.object(student, 'trained', return_value=model) as bank,
          patch.object(student, 'student_inputs', side_effect=AssertionError('GPU'))):
        roles, meta, result = student.readers(ROOT, scopes, frozen, readers,
                                              students, teachers, sample.guard)
        bank.assert_called_once_with(ROOT)
    require(result is model and meta == (teacher.META, teacher.META), 'Reader handoff')
    summary = {}
    for item, panel, payload in zip(roles, panels, students, strict=True):
        row = compare(item, panel, model)
        row.update(bytes=len(payload.body), calls=json.loads(payload.record)['batches'])
        summary[item.role] = row
    request = schedule(frozen, scopes, roles, meta, model)
    check = coordinates(model)
    elapsed = time.monotonic() - start
    require(elapsed < 120., 'CPU rehearsal budget')
    return dict(synthetic_inputs=True, bank=sha(encode(head_pins(model))), roles=summary,
                plan=request, orientation=check, seconds=elapsed, rss_bytes=sample.guard())


class Students(TestCase):
    def test_original_readers(self):
        record, files = source()
        report = rehearse(validate(record, files.__getitem__))
        self.assertEqual([v['calls'] for v in report['roles'].values()], [157, 256])

    def test_asymmetry(self):
        w = np.zeros((1, 128, 128))
        w[0, 7, 119] = .125
        stats = coordinates(Bank(w, ALPHA))
        self.assertEqual(stats['changed_swaps'], 2)
        self.assertEqual(stats['maximum'], 0.)

    def test_before_projection(self):
        fit, depth, _ = sample.inputs()
        request, frozen = teacher.authority(depth)
        reader = Mock(side_effect=AssertionError('Opened projection'))
        with patch.object(student.teacher, 'MARKERS', teacher.MARK):
            for scope, proof in [(teacher.authority(fit)[0], None), (request, None),
                                 (request._replace(calibration='a' * 64), frozen),
                                 (request, (*frozen[:2], '9' * 64, frozen[3]))]:
                with self.assertRaises(ValueError):
                    student.capture(ROOT, scope, proof, reader, sample.guard)
            with self.assertRaisesRegex(ValueError, 'Role inventory'):
                student.readers(ROOT, (request, request), frozen, (reader,) * 2,
                                (None,) * 2, (None,) * 2, sample.guard)
        reader.assert_not_called()

    def test_input_swap(self):
        depth = sample.inputs()[1]
        scope, frozen = teacher.authority(depth)

        def reverse(panel, tok, probe, predict, guard):
            return original(panel, tok, probe, lambda x: predict(x[::-1]), guard)

        original = student.sparse
        with (isolated(), patch.object(student, 'sparse', reverse),
              patch.object(student, 'student_inputs', return_value=(None, sample.predict)),
              self.assertRaisesRegex(ValueError, 'Prediction order')):
            student.capture(ROOT, scope, frozen, lambda: depth, sample.guard)

    def test_output_swap_before_pinning(self):
        depth = sample.inputs()[1]
        scope, frozen = teacher.authority(depth)
        original = student.sparse

        def swap(*args):
            row = original(*args)
            return row._replace(weights=np.roll(row.weights, 8, axis=0))

        with (isolated(), patch.object(student, 'student_inputs', return_value=(None, sample.predict)),
              patch.object(student, 'sparse', swap)):
            sp = packet(student.capture(ROOT, scope, frozen, lambda: depth, sample.guard))
        with isolated(), self.assertRaisesRegex(ValueError, 'Student replay'):
            student.receive(ROOT, scope, frozen, lambda: depth, sp, None, sample.guard)

    def test_terminal_and_lexical_mismatch(self):
        depth, general = sample.inputs()[1:]
        scope, frozen = teacher.authority(depth)
        sp, dp = prepare(depth)

        def run(student_packet, dense_packet=dp):
            return student.receive(ROOT, scope, frozen, lambda: depth, student_packet,
                                   dense_packet, sample.guard)

        with isolated():
            for broken in [sp._replace(expected='1' * 64),
                           sp._replace(body=sp.body[:-student.ROW])]:
                with self.assertRaisesRegex(ValueError, 'Student envelope'):
                    run(broken)
            with self.assertRaisesRegex(ValueError, 'Query envelope'):
                run(sp, packet(teacher.pack(general)[1:]))
            with patch.object(student, 'lexical', return_value=lambda q: {'x'}):
                with self.assertRaisesRegex(ValueError, 'Student replay'):
                    run(sp)


if __name__ == '__main__':
    signal.alarm(120)
    data = sys.stdin.buffer.read(8 * 2 ** 20 + 1)
    require(len(data) <= 8 * 2 ** 20, 'Head transport')
    print(encode(rehearse(Bank(unpack(json.loads(data)), ALPHA))).decode())
