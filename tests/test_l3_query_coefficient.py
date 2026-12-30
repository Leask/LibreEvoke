"""One generated archive, no real text, judgments, GPU or persistent outputs."""

from contextlib import ExitStack
import json
import math
import signal
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import l3_query_coefficient as fit
import l3_query_frozen as frozen
import l3_query_slots as slots
from l3_blind_inputs import View
from l3_dense_batches import windows
from l3_dense_readout import calibration
from l3_dense_screen import peak
from l3_dense_teacher import Teacher
from l3_isolation import order_sha
from l3_query_vectors import MEDIA, dense, pin
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_reader import serialize
from test_l3_lex_score import fixture
from test_l3_query_ledgers import bank
from test_l3_signed_binding import fake_student
import test_l3_wemm_stream as archive


def envelope(a):
    ref = a.ref
    names = a.texts.copy()
    names.insert(514, names[0])
    names.append(names[1])
    topics = list(reversed(range(256)))
    questions = {t: f't:{t}' for t in topics}
    lex = fixture([('x', 'y', 'x x y', 'x y y', 'x y')[i % 5] for i in range(len(names))])
    offsets = lex.score(['x'], 1.).scores
    tokens = fake_student(None, questions, 'query')
    edges = [0, 1, 31, 32, 255, 256, 511, 512, 513, 514]
    chosen = edges + np.linspace(515, len(names) - 1, 1270, dtype=int).tolist()
    positions = np.asarray(chosen).reshape(256, 5)
    display = positions[:, [3, 1, 2, 0, 4]]
    inputs, shown = [], []
    for t, p, order in zip(topics, positions, display, strict=True):
        shown.append(p.tolist())
        docs = fake_student(None, {i: names[i] for i in order}, 'document')
        view = View(tokens[t], tuple(docs.values()), (0, 0))
        inputs.append(serialize(view, offsets[order].tolist()))
    mixed = encode(inputs)[:-1] + b',[[\xff]]]'
    rows = b','.join(b'[' + encode(row) + b',[\xff]]' for row in shown)
    roles = (b'{"endpoints":[' + rows + b',[[\xff],[\xff]]],"split":{"fit":'
             + encode(topics)[:-1] + b',\xff],"general":[\xff]}}')
    qrels = b'qid\t-\tpid\trel\n' + b''.join(
        f'q{i}\t'.encode() + b'\xff\n' for i in [0, *range(257)])
    queries = b'qid\ttext\nq256\t\xff\n' + b''.join(
        f'q{i}\t t:{i} \n'.encode() for i in topics)
    sources = {'collection.tsv': ref.spec.digest, 'qrels.train.tsv': sha(qrels),
               'queries.train.tsv': sha(queries)}
    order = dict(queries=order_sha([f'q{i}' for i in range(257)]), documents=ref.spec.order)
    census = encode(dict(run='f3001', order=order, input_sha256=sources))
    draw = dict(fit=2048, roles=sha(roles), order=order, sources=sources,
                parents=dict(census=sha(census), tf=fit.LEXICAL),
                files={'roles.json': sha(roles), 'inputs.json': sha(mixed)},
                prefixes={str(k): dict(inputs=sha(encode(inputs[:k]))) for k in (32, 256)})
    assignment = encode(dict(run='ta3103', result=draw))
    raw = {('ta3103', 'receipt.json'): assignment, ('f3001', 'receipt.json'): census,
           ('ta3103', 'roles.json'): roles, ('ta3103', 'inputs.json'): mixed,
           ('source', 'qrels.train.tsv'): qrels, ('source', 'queries.train.tsv'): queries}
    return raw, display, offsets[display], lex


def setup(a):
    raw, display, raw_scores, lex = envelope(a)
    with patch.multiple('l3_query_grading', CENSUS=sha(raw['f3001', 'receipt.json']),
                        PINS={'ta3103': sha(raw['ta3103', 'receipt.json'])}), \
            patch.object(fit, 'DOCUMENTS', a.ref.spec.rows), \
            patch('l3_dense_binding.student', fake_student):
        panel, grid, selection = fit.project(lambda *k: raw[k], a.ref, lex, None,
                                             lambda _: ['x'], peak)
    require(np.array_equal(grid.binding.positions, display) and
            np.array_equal(grid.binding.lexical, raw_scores), 'Shown document identity')
    require(len(selection.slots) == 1278 and grid.binding.slots[0, 3] == grid.binding.slots[1, 4]
            and raw_scores[0, 3] != raw_scores[1, 4], 'Independent lexical aliases')
    query = np.random.default_rng(34071).normal(size=(256, 4096)).astype('<f4')
    query /= np.linalg.norm(query, axis=1, keepdims=True)

    def forward(xs, role):
        require(role == 'query', 'Role')
        return query[[int(x.split(':')[1]) for x in xs]]

    def predict(xs):
        return list(map(len, xs))

    teacher = Teacher(forward, peak, predict, predict)
    q = dense(panel, teacher, MEDIA, peak)
    require(np.array_equal(q.vectors, query[::-1]), 'Teacher inverse order')
    meta = dict(role='query', prompt='processor(text=text)', upstream_warmup=a.meta,
                markers=sha(encode(sorted(MEDIA))))
    count = len(a.visits)
    with patch.object(slots, 'blocks', wraps=slots.blocks) as check:
        summary, docs, proof = slots.seal_selected(a.ref, a.parts, selection, selection.digest(), peak)
        require(check.call_count == 1 and summary == a.summary and len(a.visits) == count,
                'Extra pass or stream drift')
    # Independent slot-by-slot reference, including the short logical tail.
    wanted = np.asarray(selection.slots)
    control = np.empty_like(docs)
    for begin, end in windows(archive.N):
        lo, hi = wanted.searchsorted([begin, end])
        if hi > lo:
            control[lo:hi] = archive.oracle(a.texts[begin:end])[wanted[lo:hi] - begin]
    require(control.tobytes() == docs.tobytes() and np.signbit(docs[:, -1]).all(),
            'Selected signed bytes')
    pins = fit.Pins('4' * 64, grid.digest(), selection.digest(), a.pin, proof,
                    pin(q), frozen.encoder_key(meta))
    return pins, pins.digest(), a.ref, grid, q, meta, docs, peak


def make_plan(grid, meta, raw, inputs, seal, ref, accepted, *, order=None):
    origin = grid.origin
    groups = [SimpleNamespace(order=ref.spec.order, origin=origin, role=k, topics=(t,))
              for k, t in [('depth', 300), ('general', 500)]]
    roles = [SimpleNamespace(**vars(g), digest=lambda j=j: str(j) * 64)
             for j, g in enumerate(groups)]
    study = SimpleStudy(((), *groups))
    sparse = dict(order=ref.spec.order, scored=False, lexical_pin=fit.LEXICAL,
                  tiles=dict(df='2' * 64))
    return frozen.plan(raw, accepted=accepted, inputs=inputs, seal=seal,
                       order=order or ref.spec.order, parents='6' * 64, sparse=sparse,
                       study=study, roles=roles, encoders=[meta, meta], bank=bank())


class SimpleStudy(tuple):
    def digest(self):
        return 'a' * 64


class TestCoefficient(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = type('Synthetic', (archive.Reference,), {})
        cls.addClassCleanup(cls.archive.doClassCleanups)
        cls.archive.setUpClass()
        cls.args = setup(cls.archive)
        cls.raw = fit.receipt(*cls.args)

    def test_receipt_and_plan(self):
        pins, expected, ref, grid, q, meta, docs, _ = self.args
        accepted = fit.verify(self.raw, *self.args)
        a = make_plan(grid, meta, self.raw, expected, pins.seal, ref, accepted)
        primary = json.loads(self.raw)['primary']
        self.assertEqual(primary['beta'], a.beta)
        doc = docs[np.searchsorted(grid.selection(ref).slots, grid.binding.slots)]
        values = np.einsum('ij,ikj->ik', q.vectors, doc, dtype=np.float64)
        moved = calibration(np.roll(values, 1, axis=1), grid.binding.lexical)
        self.assertAlmostEqual(a.beta, moved['beta'])
        self.assertNotEqual(primary['dense_sha256'], moved['dense_sha256'])
        rotated = grid.binding._replace(
            positions=np.roll(grid.binding.positions, 1, axis=1),
            slots=np.roll(grid.binding.slots, 1, axis=1))
        with self.assertRaisesRegex(ValueError, 'FIT identity'):
            fit.receipt(*self.args[:3], grid._replace(binding=rotated), *self.args[4:])

    def test_projection_scope(self):
        a = self.archive
        chosen = self.args[3].selection(a.ref)
        with patch.object(slots, 'blocks', side_effect=AssertionError):
            for bad in [(), (0, 0), (1, 0), (True,), (archive.N,), tuple(range(1281))]:
                with self.assertRaises(ValueError):
                    slots.request(a.ref, bad)
            with self.assertRaisesRegex(ValueError, 'Slot request'):
                slots.seal_selected(a.ref, a.parts, chosen, '0' * 64, peak)
            mapping = dict(a.ref.mapping, slot='0' * 64)
            with self.assertRaisesRegex(ValueError, 'Slot request'):
                slots.seal_selected(a.ref._replace(mapping=mapping), a.parts,
                                    chosen, chosen.digest(), peak)

    def test_bad_eof_after_all_requested(self):
        a = self.archive
        chosen = slots.request(a.ref, [0, 1])
        template = self.args[6][:512]
        count = archive.N

        def blocks(ref, parts, guard):
            for start in range(0, count, 512):
                if start + 512 > count and attack == 'missing':
                    return
                yield start, template[:count - start]
            if attack == 'extra':
                yield count, template
            if attack == 'drift':
                raise ValueError('late drift')

        with patch.object(slots, 'blocks', blocks):
            for attack in ('missing', 'extra', 'drift'):
                with self.assertRaises(ValueError, msg=attack):
                    slots.seal_selected(a.ref, a.parts, chosen, chosen.digest(), peak)

    def test_altered_offsets_and_control(self):
        pins, expected, ref, grid, query, meta, docs, _ = self.args
        shifted = grid.binding._replace(lexical=np.roll(grid.binding.lexical, 1, axis=1))
        with self.assertRaisesRegex(ValueError, 'FIT identity'):
            fit.receipt(pins, expected, ref, grid._replace(binding=shifted),
                        query, meta, docs, peak)
        primary = json.loads(self.raw)['primary']
        with patch.object(fit, 'measure', return_value=dict(primary, beta=primary['beta'] * 2)):
            with self.assertRaisesRegex(ValueError, 'Independent coefficient'):
                fit.receipt(*self.args)

    def test_encoder_and_slot_change(self):
        pins, expected, ref, grid, q, meta, docs, _ = self.args
        broken = docs.copy()
        broken[0, 3] = np.nan
        for idx, item in [(4, q._replace(vectors=q.vectors[::-1].copy())),
                          (4, q._replace(source='0' * 64)), (5, dict(meta, role='document')),
                          (6, broken), (6, np.roll(docs, 1, axis=0))]:
            changed = list(self.args)
            changed[idx] = item
            with self.assertRaises(ValueError, msg=idx):
                fit.receipt(*changed)
        with self.assertRaises(ValueError):
            fit.receipt(pins._replace(query='5' * 64), expected, *self.args[2:])

    def test_stale_coefficient(self):
        pins, expected, ref, grid, q, meta, docs, _ = self.args
        accepted = sha(self.raw)
        bad = json.loads(self.raw)
        bad['primary']['beta'] = math.nextafter(bad['primary']['beta'], math.inf)
        changed = encode(bad) + b'\n'
        with self.assertRaisesRegex(ValueError, 'Calibration replay'):
            fit.verify(changed, *self.args)
        for reason, raw, inputs, seal, order, encoder in [
            ('Frozen receipt', changed, expected, pins.seal, None, meta),
            ('FIT scope', self.raw, expected, 'a' * 64, None, meta),
            ('FIT scope', self.raw, '0' * 64, pins.seal, None, meta),
            ('FIT scope', self.raw, expected, pins.seal, '1' * 64, meta),
            ('Scoring provenance', self.raw, expected, pins.seal, None,
             dict(meta, markers='b' * 64)),
        ]:
            with self.subTest(reason=reason, order=order):
                with self.assertRaisesRegex(ValueError, reason):
                    make_plan(grid, encoder, raw, inputs, seal, ref, accepted, order=order)
        with self.assertRaisesRegex(ValueError, 'Frozen scale'):
            make_plan(grid, meta, changed, expected, pins.seal, ref, sha(changed))


def rehearsal():
    signal.alarm(120)
    start = time.monotonic()
    with ExitStack() as stack:
        a = type('Synthetic', (archive.Reference,), {})
        stack.callback(a.doClassCleanups)
        a.setUpClass()
        args = setup(a)
        raw = fit.receipt(*args)
        accepted = fit.verify(raw, *args)
        pins, expected, ref, grid, _, meta, docs, _ = args
        plan = make_plan(grid, meta, raw, expected, pins.seal, ref, accepted)
        result = json.loads(raw)
        require(result['primary']['beta'] == plan.beta, 'Frozen replay')
        size = sum(p.stat().st_size for p in a.root.rglob('*.npy'))
        require(size < 400 * 2 ** 20, 'Vector budget')
        output = dict(synthetic=True, slots=archive.N, rows=ref.spec.rows, width=4096,
                      blocks=len(a.summary['vectors']), segments=len(a.parts), request=1280,
                      projected=len(docs), bytes=docs.nbytes, archive_bytes=size,
                      scale=plan.beta, audit=result['audit'], primary=result['primary'],
                      held_unchanged=accepted, summary_unchanged=a.pin)
    elapsed = time.monotonic() - start
    require(elapsed < 120, 'Wall budget')
    return dict(output, seconds=elapsed, peak_bytes=peak())
