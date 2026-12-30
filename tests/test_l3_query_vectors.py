"""Artificial T2 layout; no models, private examples or real retrieval topics."""

import json
import resource
import signal
import sys
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from l3_dense_binding import texts
from l3_dense_readout import Judgments, score
from l3_isolation import order_sha
from l3_query_frame import calibration_panel, check, development
from l3_query_vectors import MEDIA, dense, join, pin, query_inputs, sparse, windows
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_draw import Split
from l3_train_heads import score_one, validate
from l3_visibility import payload
from test_l3_lex_score import fixture
from test_l3_signed_readout import batches, mapping
from test_l3_stream import ORDER, stream
from test_l3_train_heads import source


def example(i):
    # Same length at several positions; deliberately non-normalized.
    stem = 'e\u0301  ' + '\u4e00' * (788 if i % 512 == 17 else i % 11 + 1)
    return f'{stem} {i:04d}'


def envelope():
    rng = np.random.default_rng(34061)
    split = Split(tuple(range(2048)), tuple(rng.permutation(np.arange(2048, 3297)).tolist()),
                  tuple(rng.permutation(np.arange(3297, 5345)).tolist()), (5, 6))
    n = 5346
    raw = encode(dict(endpoints=[], split=split._asdict())) + b'\n'
    raw = raw.replace(b'"endpoints":[]', b'"endpoints":[[\xff]]')
    # No usable PID, grade, held endpoint or unselected query.
    qrels = b'qid\t-\tpid\trel\n' + b''.join(
        f'id{i}\t'.encode() + b'\xff\n' for i in [0, 0, *range(1, n)])
    queries = b'qid\ttext\n' + b''.join(
        f'id{i}\t '.encode() + (example(i).encode() if i < 256 or 2048 <= i < 5345 else b'\xff')
        + b' \r\n' for i in reversed(range(n)))
    draw = dict(files={'roles.json': sha(raw)}, roles=sha(encode(split)),
                order=dict(queries=order_sha(f'id{i}' for i in range(n))),
                fit=2048, depth=1249, general=2048,
                sources={'qrels.train.tsv': sha(qrels), 'queries.train.tsv': sha(queries)})
    return draw, raw, qrels, queries


def inputs():
    draw, raw, qrels, queries = envelope()
    fit = calibration_panel(draw, SimpleNamespace(topics=tuple(range(256))), qrels, queries)
    return fit, *development(draw, raw, qrels, queries)


def marker(q):
    return int(q.split()[-1])


def probe(q):
    return [] if marker(q) % 2 else ['z', 'a', 'z']


def raw_tokens(tok, group):
    return [[marker(x) + 10] + [101] * len(x) for x in group]


def verify_tokens(tok, group, role, words):
    require(role == 'query' and len(group) <= 16 and words == raw_tokens(tok, group),
            'Query tokens')


def predict(codes):
    n = len(codes)
    keep = np.zeros((n, 64), '<f4')
    ties = np.zeros(n, '<i4')
    vectors = np.zeros((n, 2, 64, 128), '<f4')
    for i, raw in enumerate(codes):
        ids = np.frombuffer(raw, '<u4')
        k = int(ids[2]) - 10
        require(raw == payload(raw_tokens(None, [example(k)])[0], 'query'), 'Token clipping')
        keep[i, :2] = [1., 1 + k % 7]
        vectors[i, :, 0, 0] = 1
        vectors[i, :, 1, 1] = 1
        ties[i] = k % 2
    return dict(keys=np.tile(np.arange(64, dtype='<i4'), (n, 1)),
                weights=keep, vectors=vectors, ties=ties)


class Teacher:
    def __init__(self):
        self.calls = []

    @staticmethod
    def predict(batch):
        return [len(t) + 5 for t in batch]

    check = predict

    def encode(self, batch, role):
        require(role == 'query' and 0 < len(batch) <= 4, 'Teacher query role')
        self.calls.append(list(map(marker, batch)))
        x = np.zeros((len(batch), 4096), '<f4')
        for i, q in enumerate(batch):
            k = marker(q)
            require(q == example(k), 'Changed text')
            x[i, k % 4096] = 1
        return x

    def sync(self):
        pass


def guard():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss if sys.platform == 'darwin' else rss * 1024
    require(peak < 3 * 2 ** 30, 'Geometry rehearsal memory')
    return peak


def vectors(panel):
    with patch('l3_dense_binding.raw_inputs', raw_tokens), \
            patch('l3_dense_binding.witness', verify_tokens):
        return sparse(panel, None, probe, predict, guard)


def verify_order(panel, teacher, result):
    actual = []
    n = len(panel.topics)
    boundaries = sorted({0, 32, 256, *range(512, n, 512), n})
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        ids = panel.topics[start:stop]
        order = np.argsort([len(example(i)) for i in ids], kind='stable')
        pick = np.asarray(ids)[order].tolist()
        actual.extend(pick[i:i + 4] for i in range(0, len(pick), 4))
        if not start:
            actual.extend([[ids[0]], [ids[1]]])
    require(teacher.calls == actual and result.floor == 1., 'Teacher batches')
    require(np.array_equal(result.vectors.argmax(1), np.asarray(panel.topics) % 4096),
            'Teacher scatter')
    require(result.lengths == tuple(len(example(i)) + 5 for i in panel.topics), 'Lengths')


class Queries(TestCase):
    def test_wrong_ordinals(self):
        draw, roles, qrels, queries = envelope()
        with self.assertRaises(ValueError):
            texts(draw, (0, 1), qrels, queries)
        with self.assertRaises(ValueError):
            development(dict(draw, roles='a' * 64), roles, qrels, queries)
        with self.assertRaises(ValueError):
            development(draw, roles, qrels, queries + b' ')
        duplicate = queries.replace(b'id2100\t', b'id2101\t')
        missing = b''.join(row for row in queries.splitlines(keepends=True)
                           if not row.startswith(b'id2100\t'))
        for data, reason in ((duplicate, 'Query identity'), (missing, 'Missing query')):
            pins = {**draw['sources'], 'queries.train.tsv': sha(data)}
            with self.assertRaisesRegex(ValueError, reason):
                development(dict(draw, sources=pins), roles, qrels, data)
        with self.assertRaises(ValueError):
            development(dict(draw, order=dict(queries='x')), roles, qrels, queries)

    def test_passes_source_hash_but_not_original_draw(self):
        draw, roles, qrels, queries = envelope()
        tampered = roles.replace(b'"fit":[0,1', b'"fit":[1,0')
        with self.assertRaisesRegex(ValueError, 'Split digest'):
            development(dict(draw, files={'roles.json': sha(tampered)}), tampered, qrels, queries)

    def test_disjoint_inputs(self):
        fit, depth, general = inputs()
        self.assertEqual([len(p.topics) for p in (fit, depth, general)], [256, 1249, 2048])
        for p in fit, depth, general:
            self.assertEqual(p.questions, tuple(map(example, p.topics)))
        with self.assertRaises(ValueError):
            check(depth._replace(questions=depth.questions[::-1]))
        with self.assertRaisesRegex(ValueError, 'Reuse FIT'):
            vectors(fit)
        with self.assertRaisesRegex(ValueError, 'Student query payload'):
            with patch('l3_query_vectors.student', return_value={
                    i: payload([20], 'document') for i in fit.topics}):
                query_inputs(fit, None, probe)

    def test_query_schedule(self):
        fit, depth, _ = inputs()
        self.assertEqual(list(windows(256)), [(0, 32), (32, 256)])
        for p in fit, depth:
            teacher = Teacher()
            result = dense(p, teacher, MEDIA, guard)
            verify_order(p, teacher, result)
            self.assertEqual(len(teacher.calls[-1]), 1 if p is depth else 4)

    def test_marker_and_length_guard_before_forward(self):
        from l3_query_frame import fingerprint

        p = inputs()[0]
        for text in ('a' * 790 + '<video>', 'a' * 1020):
            rows = (text, *p.questions[1:])
            pin0 = fingerprint(p.role, p.topics, rows, p.origin)
            teacher = Teacher()
            with self.assertRaises(ValueError):
                dense(p._replace(questions=rows, pin=pin0), teacher, MEDIA, guard)
            self.assertFalse(teacher.calls)

    def test_bad_processor_and_unstable_batch(self):
        panel = inputs()[0]
        teacher = Teacher()
        teacher.check = lambda batch: [1] * len(batch)
        with self.assertRaisesRegex(ValueError, 'Processor mismatch'):
            dense(panel, teacher, MEDIA, guard)
        teacher = Teacher()
        original = teacher.encode
        teacher.encode = lambda batch, role: (
            original(batch, role) if len(batch) > 1 else np.roll(original(batch, role), 1, axis=1))
        with self.assertRaisesRegex(ValueError, 'Batch drift'):
            dense(panel, teacher, MEDIA, guard)

    def test_corrupt_student_features(self):
        panel = inputs()[1]
        codes = [payload(raw_tokens(None, [q])[0], 'query') for q in panel.questions]
        with patch('l3_query_vectors.query_inputs', return_value=(codes, ())):
            for name, reason in [('dtype', 'type'), ('keys', 'support'), ('weights', 'support'),
                                 ('ties', 'trace'), ('vectors', 'trace')]:
                batch = predict(codes[:8])
                if name == 'dtype':
                    batch['keys'] = batch['keys'].astype('<i8')
                elif name == 'keys':
                    batch['keys'][0, 1] = 0
                elif name == 'weights':
                    batch['weights'][0, 0] = 1.0001  # Not an exact fp16 value.
                elif name == 'ties':
                    batch['ties'][0] = 3  # Only two active.
                else:
                    batch['vectors'][0, 1, 4, 0] = 1.e-7  # Inactive but nonzero.
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, reason):
                    sparse(panel, None, probe, lambda rows: batch, guard)

    def test_reader_alignment(self):
        panel = inputs()[1]
        sp = vectors(panel)
        d = dense(panel, Teacher(), MEDIA, guard)
        pins = dict(sparse_pin=pin(sp), dense_pin=pin(d))
        joined = join(panel, sp, d, **pins)
        self.assertEqual(tuple(joined.topics), panel.topics)
        self.assertEqual(joined.terms, sp.terms)
        for bad in (d._replace(vectors=np.roll(d.vectors, 1, axis=0)),
                    d._replace(source='other')):
            with self.assertRaises(ValueError):
                join(panel, sp, bad, **pins)
        with self.assertRaises(ValueError):
            join(panel, sp._replace(keys=np.roll(sp.keys, 1, axis=1)), d, **pins)
        with self.assertRaises(ValueError):
            join(panel, sp._replace(terms=sp.terms[::-1]), d, **pins)

        # Exercise both original scorers with independent direct row reconstruction.
        pos = [0, 31, 32, 255, 256, 511, 512, 1023, 1024, 1248]
        ids = joined.topics[pos]
        truth = Judgments(ORDER, ids, tuple(([0, 1], [3, 0]) for _ in ids))
        docs = np.zeros((2, 4096), '<f4')
        docs[0, ids[0] % 4096] = docs[1, ids[-1] % 4096] = 1.
        plan = mapping(np.arange(2, dtype='<i4'), docs)
        lex = fixture(['z', 'a'])
        oracle = np.zeros((len(ids), 4096), '<f4')
        oracle[np.arange(len(ids)), ids % 4096] = 1.

        def run(x, terms):
            q = joined._replace(topics=ids, terms=terms, vectors=x, digest=sha(x))
            return score(plan, batches(docs), q, truth, lex, lexical_order=ORDER, beta=.1)

        expected = tuple(tuple(sorted(set(probe(example(i))))) for i in ids)
        self.assertEqual(run(oracle, expected),
                         run(joined.vectors[pos], tuple(joined.terms[i] for i in pos)))
        meta, files = source()
        bank = validate(meta, files.__getitem__)
        index = stream(np.eye(2, dtype='f2'))
        eye = np.zeros((64, 128))
        eye[0, 0] = eye[1, 1] = 1
        for i, j in enumerate(pos):
            w = np.zeros(64)
            w[:2] = [1., 1 + int(ids[i]) % 7]
            args = bank, index, lex, ORDER
            target = (np.arange(64), w, eye, eye)
            labels = truth.rows[i]
            self.assertEqual(score_one(*args, target, expected[i], *labels),
                             score_one(*args, sp.row(j), sp.terms[j], *labels))


def rehearsal():
    signal.alarm(120)
    start = time.monotonic()
    report = {}
    for panel in inputs():
        teacher = Teacher()
        d = dense(panel, teacher, MEDIA, guard)
        verify_order(panel, teacher, d)
        row = dict(topics=len(panel.topics), forwards=len(teacher.calls),
                   last_batch=len(teacher.calls[-1]), dense=pin(d))
        if panel.role != 'fit':
            sp = vectors(panel)
            q = join(panel, sp, d, sparse_pin=pin(sp), dense_pin=pin(d))
            for i, topic in enumerate(q.topics):
                require(q.terms[i] == tuple(sorted(set(probe(example(topic)))))
                        and sp.weights[i, 1] == 1 + int(topic) % 7
                        and sp.ties[i] == int(topic) % 2, 'Student order')
            row.update(student=pin(sp), empty_terms=sum(not t for t in sp.terms))
            del q, sp
        report[panel.role] = row
        del d
    elapsed = time.monotonic() - start
    require(elapsed < 120, 'Rehearsal time')
    return dict(synthetic=True, roles=report, numpy=np.__version__,
                peak_bytes=guard(), elapsed=elapsed)


if __name__ == '__main__':
    print(json.dumps(rehearsal(), sort_keys=True, allow_nan=False))
