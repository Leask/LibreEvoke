"""Synthetic end-to-end calibration, including separate CPU readback."""

from contextlib import contextmanager, ExitStack
from hashlib import sha1
import json
import multiprocessing
import signal
import sys
import time
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import l3_query_fit as bridge
import l3_query_grading as grading
import l3_query_slots as slots
from l3_dense_screen import peak
from l3_dense_teacher import Teacher
from l3_query_capture import capture, development_grant
from l3_query_vectors import MEDIA
from l3_supply import require
from l3_supply_run import encode, sha
import test_l3_query_capture as control
import test_l3_query_coefficient as sample
import test_l3_wemm_stream as archive


PROOF = bridge.sparse.Proof('ty3601', (), *[str(i) * 64 for i in range(5)])
VERSIONS = dict(transformers='simulated')


def vectors(ids, offset):
    rows = np.stack([np.random.default_rng(offset + i).normal(size=4096)
                     for i in ids]).astype('<f4')
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def documents(texts, role):
    require(role == 'document', 'Wrong role')
    return vectors(map(int, texts), 31000)


def questions(texts, role):
    require(role == 'query', 'Wrong role')
    return vectors([int(x.split(':')[1]) for x in texts], 41000)


def lengths(texts):
    return list(map(len, texts))


@contextmanager
def originals(a):
    data, display, scores, index = sample.envelope(a)
    census = data['f3001', 'receipt.json']
    record = json.loads(data['ta3103', 'receipt.json'])
    draw = record['result']
    draw['versions'] = VERSIONS
    data['ta3103', 'receipt.json'] = encode(record)
    paths, files = {}, {}
    for (run, name), blob in data.items():
        if run == 'source':
            oid = sha(blob)
            if name == 'queries.train.tsv':
                oid = sha1(f'blob {len(blob)}\0'.encode() + blob,
                           usedforsecurity=False).hexdigest()
            files[name] = (len(blob), oid)
            p = a.root / 'cache/t2' / oid
        else:
            p = a.root / 'results' / run / name
        paths[p] = blob
    pins = {'ta3103': sha(data['ta3103', 'receipt.json'])}
    paths[a.root / 'results/f3001/done.json'] = encode(dict(sha256=sha(census)))
    log = b'example'
    paths[a.root / 'logs/ta3103.log'] = log
    paths[a.root / 'logs/ta3103.exit.json'] = encode(dict(
        code=0, cause=None, log_sha256=sha(log)))
    paths[a.root / 'results/ta3103/done.json'] = encode(dict(sha256=pins['ta3103']))
    fake_id = dict(corpus=a.ref.spec.digest, order=a.ref.spec.order)
    audit = dict(scored=False, lexical_pin=bridge.fit.LEXICAL, order=a.ref.spec.order)

    with ExitStack() as stack:
        for module in (bridge, bridge.source):
            stack.enter_context(patch.object(module, 'raw', side_effect=paths.__getitem__))
        stack.enter_context(patch('l3_train_projection.raw', side_effect=paths.__getitem__))
        stack.enter_context(patch.multiple(bridge, ROOT=a.root, FILES=files))
        stack.enter_context(patch.multiple(bridge.source, CENSUS=sha(census),
                                          DRAW=pins['ta3103'], IDENTITY=fake_id))
        stack.enter_context(patch.multiple(grading, CENSUS=sha(census), PINS=pins))
        stack.enter_context(patch.object(bridge.fit, 'DOCUMENTS', a.ref.spec.rows))
        stack.enter_context(patch.object(bridge, 'tokenizer', return_value=(None, VERSIONS)))
        stack.enter_context(patch.object(bridge, 'lexical', return_value=lambda _: ['x']))
        stack.enter_context(patch.object(bridge.sparse, '_lexical', return_value=index))
        stack.enter_context(patch.object(bridge.sparse, 'accepted', return_value=audit))
        stack.enter_context(patch('l3_dense_binding.student', sample.fake_student))
        yield paths, display, scores


def issue(a, refpin=None):
    return bridge.issue(a.root, PROOF, a.ref, refpin or bridge.reference(a.ref), peak)


def worker(scope, text, meta, forward=questions):
    provider = Teacher(forward, peak, lengths, lengths)
    with patch.object(bridge.teacher, 'teacher_inputs', return_value=(provider, MEDIA, meta)):
        rec, body = capture(scope, lambda: bridge.read(scope, lambda: text), None, peak)
    return bridge.Packet(rec, body, sha(rec))


def prepare(a):
    with originals(a) as (_, display, scores):
        private = issue(a)
        require(np.array_equal(private.grid.binding.positions, display)
                and np.array_equal(private.grid.binding.lexical, scores), 'Original grid')
    proof = private.digest(PROOF)
    meta = dict(role='query', prompt='processor(text=text)',
                upstream_warmup=a.meta, markers=control.MARK)
    packet = worker(private.scope, private.questions, meta)
    with patch.object(slots, 'blocks', wraps=slots.blocks) as passes:
        selection = private.request
        summary, docs, subset = slots.seal_selected(
            a.ref, a.parts, selection, selection.digest(), peak)
        require(passes.call_count == 1 and summary == a.summary, 'Seal changed')
    approved = bridge.Approval(sha(b'synthetic parents'), bridge.reference(a.ref),
                               proof, a.pin, subset, packet.expected)
    return approved, approved.digest(), PROOF, a.ref, private, packet, docs, peak


def verifier(channel, supplied, raw):
    # Synthetic subprocess only. No real file access or untrusted IPC.
    with patch.object(bridge.teacher, 'MARKERS', control.MARK):
        args = bridge.inputs(*supplied)
        accepted = bridge.fit.verify(raw, *args)
        require('torch' not in sys.modules and 'transformers' not in sys.modules,
                'Verifier model import')
        channel.send((args[1], accepted, peak()))
    channel.close()


def independent(supplied, raw):
    ctx = multiprocessing.get_context('spawn')
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=verifier, args=(writer, supplied, raw))
    proc.start()
    writer.close()
    try:
        require(reader.poll(60), 'Readback timeout')
        result = reader.recv()
        proc.join(10)
        require(proc.exitcode == 0, 'Readback exit')
        return result
    finally:
        reader.close()
        if proc.is_alive():
            proc.kill()
            proc.join()


def example(stack):
    a = type('Synthetic', (archive.Reference,), {})
    stack.callback(a.doClassCleanups)
    stack.enter_context(patch.object(bridge.teacher, 'MARKERS', control.MARK))
    with patch.object(archive, 'forward', documents):
        a.setUpClass()
    return a


def inversion(supplied, args):
    """An internally consistent query packet that reverses all dense scores."""
    approval, expected, proof, ref, private, original, docs, guard = supplied
    _, _, _, grid, q, meta, _, _ = args
    packet = worker(private.scope, private.questions, meta,
                    lambda xs, role: -questions(xs, role))
    panel = bridge.read(private.scope, lambda: private.questions)
    opposite, _ = bridge.teacher.verify(private.scope, panel, *packet, guard)
    require(np.array_equal(opposite.vectors, -q.vectors)
            and original.expected != packet.expected, 'Inversion witness')
    ids = np.unique(grid.binding.slots)

    def measure(v):
        return bridge.fit.measure(grid.binding, grid.binding.topics, v, sha(v),
                                  ids, docs, sha(docs))

    before, after = measure(q.vectors), measure(opposite.vectors)
    require(before['dense_sha256'] != after['dense_sha256']
            and before['beta'] == after['beta'], 'Scale preserved')
    aligned = docs[np.searchsorted(ids, grid.binding.slots)]
    scores = np.einsum('ij,ikj->ik', q.vectors, aligned, dtype=np.float64, optimize=False)
    i, j = np.triu_indices(5, k=1)
    count = int((scores[:, i] != scores[:, j]).sum())
    try:
        bridge.inputs(approval, expected, proof, ref, private, packet, docs, guard)
    except ValueError as exc:
        require(str(exc) == 'FIT authorization', 'Wrong veto')
        return dict(same_scale=True, opposite_strict_pairs=count, rejected=True)
    raise AssertionError('Substituted teacher accepted')


class Calibration(TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.a = example(stack)
        cls.supplied = prepare(cls.a)

    def test_reference_before_source(self):
        with (patch.object(bridge, 'ROOT', self.a.root),
              patch.object(bridge.source, '_draw', side_effect=AssertionError)):
            with self.assertRaisesRegex(ValueError, 'Document reference'):
                issue(self.a, 'a' * 64)
            with patch.object(bridge.sparse, 'accepted', side_effect=ValueError('drift')):
                with self.assertRaisesRegex(ValueError, 'drift'):
                    issue(self.a)

    def test_runtime_and_source_pin(self):
        with originals(self.a) as (paths, _, _):
            with patch.object(bridge, 'tokenizer', return_value=(None, {})):
                with self.assertRaisesRegex(ValueError, 'FIT runtime'):
                    issue(self.a)
            for name, (_, oid) in bridge.FILES.items():
                path = self.a.root / 'cache/t2' / oid
                with patch.dict(paths, {path: paths[path][:-1] + b'!'}):
                    error = 'Git blob' if name == 'queries.train.tsv' else 'LFS'
                    with self.assertRaisesRegex(ValueError, error):
                        issue(self.a)

    def test_stop_during_issue(self):
        with originals(self.a):
            first = bridge.sparse.accepted.return_value
            bridge.sparse.accepted.side_effect = [first, dict(first, scored=True)]
            with self.assertRaisesRegex(ValueError, 'FIT parent drift'):
                issue(self.a)

    def test_scope_and_excluded_ordinal(self):
        task = self.supplied[4]
        recv = Mock(return_value=task.questions)
        with self.assertRaisesRegex(ValueError, 'FIT only'):
            bridge.read(task.scope._replace(role='depth'), recv)
        recv.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'FIT message'):
            bridge.read(task.scope, lambda: b'\xff')
        panel = bridge.read(task.scope, recv)
        self.assertEqual(panel.topics, tuple(range(255, -1, -1)))
        self.assertEqual(panel.questions, tuple('t:' + str(i) for i in panel.topics))

    def test_frozen_projection_and_missing_approval(self):
        approval, expected, proof, ref, private, packet, docs, guard = self.supplied
        for field in approval._fields:
            changed = approval._replace(**{field: 'f' * 64})
            with self.assertRaisesRegex(ValueError, 'FIT authorization'):
                bridge.inputs(changed, expected, *self.supplied[2:])
        with self.assertRaisesRegex(ValueError, 'Prior approvals'):
            bridge.inputs(approval._replace(parents=None), *self.supplied[1:])
        with self.assertRaisesRegex(ValueError, 'FIT authorization'):
            bridge.inputs(approval, expected, proof._replace(run='other'),
                          *self.supplied[3:])
        binding = private.grid.binding
        values = binding.slots.copy()
        values[1, 4] = values[1, 0]
        grid = private.grid._replace(binding=binding._replace(slots=values))
        with self.assertRaisesRegex(ValueError, 'FIT authorization'):
            bridge.inputs(approval, expected, proof, ref, private._replace(grid=grid),
                          packet, docs, guard)

    def test_crossed_grid_and_panel(self):
        approval, _, proof, ref, private, packet, docs, guard = self.supplied
        grid = private.grid
        swapped = grid.binding._replace(topics=grid.binding.topics[::-1])
        other = private._replace(grid=grid._replace(binding=swapped))
        updated = approval._replace(projection=other.digest(proof))
        with self.assertRaisesRegex(ValueError, 'FIT join'):
            bridge.inputs(updated, updated.digest(), proof, ref, other, packet, docs, guard)

    def test_misplaced_teacher_rows_and_docs(self):
        approval, expected, proof, ref, private, packet, docs, guard = self.supplied
        rows = np.frombuffer(packet.body, '<f4').reshape(258, 4096).copy()
        rows[[5, 6]] = rows[[6, 5]]
        changed = packet._replace(body=rows.tobytes())
        with self.assertRaisesRegex(ValueError, 'Query bytes'):
            bridge.inputs(approval, expected, proof, ref, private, changed, docs, guard)
        args = bridge.inputs(*self.supplied)
        with self.assertRaisesRegex(ValueError, 'FIT documents'):
            bridge.fit.receipt(*args[:6], docs[::-1].copy(), guard)

    def test_inverted_teacher(self):
        result = inversion(self.supplied, bridge.inputs(*self.supplied))
        self.assertEqual(result, dict(same_scale=True, opposite_strict_pairs=2560,
                                      rejected=True))


def rehearsal():
    signal.alarm(120)
    before = time.monotonic()
    with ExitStack() as stack:
        a = example(stack)
        supplied = prepare(a)
        args = bridge.inputs(*supplied)
        raw = bridge.fit.receipt(*args)
        negative = inversion(supplied, args)
        _, expected, ref, grid, q, _, docs, _ = args
        inputs, accepted, other_peak = independent(supplied, raw)
        require(inputs == expected and accepted == sha(raw), 'Independent replay')
        stored = json.loads(raw)
        for role in ('depth', 'general'):
            info = development_grant(role, bridge.teacher_key(ref.teacher), accepted,
                                     (raw, inputs, a.pin, ref.spec.order))
            require(stored == info, 'Authorization changed')
        primary = bridge.fit.measure(grid.binding, grid.binding.topics, q.vectors,
                                     sha(q.vectors), np.unique(grid.binding.slots),
                                     docs, sha(docs))
        require(primary == stored['primary'], 'Original measurement')
        require(np.array_equal(q.vectors, vectors(range(255, -1, -1), 41000))
                and np.array_equal(docs, vectors(supplied[4].request.slots, 31000)),
                'Direct row order')
        size = sum(p.stat().st_size for p in a.root.rglob('*.npy'))
        require(size < 400 * 2 ** 20, 'File budget')
        result = dict(synthetic=True, alias_excess=1280 - len(docs), examples=len(q.vectors),
                      slots=len(docs), payload_bytes=docs.nbytes, archive_bytes=size,
                      calls=json.loads(supplied[5].record)['calls'], primary=primary,
                      independent=stored['audit'], projection=sha(docs), query=sha(q.vectors),
                      replay_identical=True, parent_peak=peak(), child_peak=other_peak,
                      negative=negative)
    result['seconds'] = time.monotonic() - before
    require(result['seconds'] < 120, 'Time budget')
    signal.alarm(0)
    return result


if __name__ == '__main__':
    print(json.dumps(rehearsal(), sort_keys=True, allow_nan=False))
