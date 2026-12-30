"""TRAIN grading controls: artificial identifiers, grade rows and rankings."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import signal
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import l3_query_grading as grading
from l3_graded import readout
from l3_isolation import order_sha
from l3_query_grading import COUNT, DOCUMENTS, QUESTIONS, Group, Study
from l3_query_outcomes import analyze, panel
from l3_rank_trace import ranks
from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_heads import SPARSE
from test_l3_query_vectors import guard


def synthetic_run(group):
    """Distinct PIDs and ties. Only protected-both promotes a useful hit."""
    sparse, signed = [], []
    for topic, (ids, grades) in zip(group.topics, group.rows, strict=True):
        n = len(ids)
        head = np.arange(n, 0, -1, dtype=float)
        head[-1] = head[-2]

        def row(scores):
            values = np.asarray(grades)
            metrics = readout(head, 0, scores, values, True)
            trace = ranks(head, 0, scores, ids, grades, True)
            return dict(metrics, eligible=n, trace=trace, lexical_visits=4, semantic_visits=7)

        base = row(head)
        better = row(head[[1, 0, *range(2, n)]])
        left = {k: better if k.endswith('-1-both') else base for k in SPARSE}
        left['sae'] = dict(base, lexical_visits=0)
        left['bm25'] = dict(base, semantic_visits=0)
        right = {k: dict(base, eligible=DOCUMENTS, lexical_visits=v)
                 for k, v in [('dense', 0), ('dense_bm25', 4)]}
        sparse.append((topic, left))
        signed.append((topic, right))
    return sparse, signed


class Grading(TestCase):
    def test_committed_parent_formats(self):
        # Public aggregate receipts only, never the role file or a private ID.
        root = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
        draw = json.loads((root / 'l3-1-first.json').read_bytes())['draw']
        assignment = encode(draw['receipt']) + b'\n'
        census = (root / 'l3-0-f3001.json').read_bytes()
        a, b = grading.parents(assignment, census)
        self.assertEqual(a['reserved_topics'], 32668)
        self.assertEqual(b['groups']['both']['query_groups'], 206299)
        with self.assertRaisesRegex(ValueError, 'Parent pins'):
            grading.parents(assignment.rstrip(), census)

    def test_existing_readers_keep_their_ledgers(self):
        from test_l3_rank_trace import experiment

        sparse, signed, original = experiment()
        # Expected grades in corpus order, not the fixture's judgment order.
        grades = ((0, 3, 1, 2), (3, 2, 0, 0), (0, 0, 0, 0),
                  (2, 3, 2, 1), (1, 1, 0, 1), (3, 3, 0, 0))
        group = Group('general', 'source', 'order', tuple(original.topics),
                      tuple(original.roots), tuple(((0, 1, 2, 4), g) for g in grades))
        joined = panel(group, sparse, signed, guard)
        self.assertEqual(len(joined.ledgers), 47)
        for name, row in joined.ledgers.items():
            for new, old in zip(row, original.ledgers[name], strict=True):
                np.testing.assert_array_equal(new, old)

    def test_identity_and_shared_label_fault(self):
        g = Group('general', 'src', 'order', (8, 9), (1, 1),
                  (((2, 4, 7), (0, 3, 1)), ((4, 5, 7), (1, 2, 0))))
        self.assertEqual(g.truth('general', 'src', (8, 9)).rows, g.rows)
        for args in [('depth', 'src', (8, 9)), ('general', 'src', (9, 8)),
                     ('general', 'new', (8, 9))]:
            with self.assertRaisesRegex(ValueError, 'Encoder identity'):
                g.truth(*args)
        left, right = synthetic_run(g)
        frame = panel(g, left, right, guard)
        self.assertEqual(frame.roots.tolist(), [1, 1])
        # All arms agree with one another but the common source was misread.
        bad = g._replace(rows=(((2, 4, 7), (0, 1, 3)), g.rows[1]))
        with self.assertRaisesRegex(ValueError, 'Source judgment'):
            panel(g, *synthetic_run(bad), guard)
        with self.assertRaisesRegex(ValueError, 'Reader identity'):
            panel(g, left, right[::-1], guard)
        right[0][1]['dense_bm25']['lexical_visits'] += 1
        with self.assertRaisesRegex(ValueError, 'Lexical visits'):
            panel(g, left, right, guard)
        left, right = synthetic_run(g)
        left[0][1]['sae']['judged10'] += .01
        with self.assertRaisesRegex(ValueError, 'Trace readout'):
            panel(g, left, right, guard)

    def test_root_exchange_preserves_histogram_not_binding(self):
        g = Group('general', 'src', 'order', (8, 9), (1, 2),
                  (((2, 4), (3, 1)), ((5, 6), (2, 0))))
        orig = Study((0,), g._replace(role='depth'), g)
        changed = orig._replace(general=g._replace(roots=(2, 1)))
        with self.assertRaisesRegex(ValueError, 'Grading receipt'):
            analyze(changed, orig.digest(), (), (), guard)

    def test_selected_only(self):
        def take(data):
            draw = dict(sources={'qrels.train.tsv': sha(data)},
                        order=dict(queries=order_sha(('b', 'a'))))
            with patch.multiple(grading, COUNT=3, QUESTIONS=2):
                return grading._labels(draw, (1,), data, guard)

        data = b'qid\t-\tpid\trel\nb\t\xff\na\t-\t99\t0\na\t-\t88\t3\n'
        self.assertEqual(take(data), {1: {b'99': 0, b'88': 3}})
        for bad in (data.replace(b'88', b'99'), data.replace(b'\t3', b'\t4')):
            with self.assertRaisesRegex(ValueError, 'Development judgment'):
                take(bad)

    def test_read_past_last_needed_pid(self):
        raw = b'pid\ttext\n10\t\xff\n3\t\xff\n2\t\xff\n'
        draw = dict(sources={'collection.tsv': sha(raw)},
                    order=dict(documents=order_sha(('10', '3', '2'))))
        selected = {9: {b'10': 1}, 2: {b'10': 0}}

        def take(data):
            with patch.object(grading, 'DOCUMENTS', 3):
                return grading._positions(draw, selected, BytesIO(data), guard)

        self.assertEqual(take(raw), {b'10': 0})
        for bad in (raw[:-4], raw.replace(b'2\t', b'10\t'), raw + b'1\tx\n'):
            with self.assertRaises(ValueError):
                take(bad)

    def test_reject_wrong_graph_even_with_new_hash(self):
        draw, graph, raw, roots = layout()

        def check(x):
            graph['roots']['sha256'] = sha(x)
            return grading._layout(draw, graph, raw, x.tobytes())

        check(roots)
        bad = roots.copy()
        bad[GENERAL[0]] = FIT[0]
        with self.assertRaises(ValueError):
            check(bad)
        bad = roots.copy()
        bad[QUESTIONS] = QUESTIONS + 1
        with self.assertRaisesRegex(ValueError, 'Root closure'):
            check(bad)
        draw['reserved_topics'] -= 1
        with self.assertRaisesRegex(ValueError, 'Incomplete reserve'):
            check(roots)


FIT = tuple(range(2047, -1, -1))
DEPTH = tuple(range(3296, 2047, -1))
GENERAL = tuple(range(5344, 3296, -1))


def layout():
    roots = np.arange(QUESTIONS + DOCUMENTS, dtype='<u4')
    for group in (GENERAL[:233], GENERAL[233:235], GENERAL[235:237]):
        roots[list(group)] = min(group)
    end = 5345 + 32668 - len(DEPTH + GENERAL)
    roots[5345:end] = roots[GENERAL[0]]
    rest = QUESTIONS - 206299 - (32668 - 3063)
    roots[end:end + rest + 1] = end
    roots[QUESTIONS:] = roots[np.arange(DOCUMENTS) % QUESTIONS]
    reserved = sorted(set(int(roots[i]) for i in DEPTH + GENERAL))
    split = dict(fit=FIT, depth=DEPTH, general=GENERAL, reserved=reserved)
    raw = b'{"endpoints":[\xff],"split":' + encode(split) + b'}\n'
    graph = dict(run='f3001', groups=dict(both=dict(query_groups=206299)),
                 roots=dict(sha256=sha(roots), entries=len(roots), size=roots.nbytes))
    draw = dict(files={'roles.json': sha(raw)}, roles=sha(encode(tuple(split.values()))),
                fit=2048, depth=1249, general=2048, general_roots=1814, largest=233,
                general_effective=2048 ** 2 / 56108, reserved_roots=3063, reserved_topics=32668)
    return draw, graph, raw, roots


def expected(i):
    ids = tuple(i + j * QUESTIONS for j in range(7))
    if i == GENERAL[0]:
        return ids, (0,) * 7
    if i == GENERAL[1]:
        # A shared PID judged explicitly zero for the previous question.
        return (GENERAL[0], *ids[1:]), (1,) * 7
    return ids, (0, 3, 2, 3, 2, 3, 2)


def pid(index):
    return str(DOCUMENTS * 10 - 3 * index)


def collection():
    yield b'pid\ttext\n'
    for i in range(DOCUMENTS):
        yield pid(i).encode() + b'\t\xff\n'


def inputs():
    draw, graph, roles, roots = layout()
    data = sha256()
    for row in collection():
        data.update(row)
    rows = BytesIO()
    rows.write(b'qid\t-\tpid\trel\n')
    wanted = set(DEPTH + GENERAL)
    for i in range(QUESTIONS):
        if i in wanted:
            ids, grades = expected(i)
            for p, g in zip(reversed(ids), reversed(grades), strict=True):
                rows.write(f'q{i}\t-\t{pid(p)}\t{g}\n'.encode())
        else:
            rows.write(f'q{i}\t'.encode() + b'\xff\n')
    rows.write(b'q0\t\xff\n' * (COUNT - QUESTIONS - 6 * len(wanted)))
    raw = rows.getvalue()
    graph['input_sha256'] = draw['sources'] = {
        'qrels.train.tsv': sha(raw), 'collection.tsv': data.hexdigest()}
    graph['order'] = draw['order'] = dict(
        queries=order_sha(f'q{i}' for i in range(QUESTIONS)),
        documents=order_sha(pid(i) for i in range(DOCUMENTS)))
    census = encode(graph)
    draw['parents'] = dict(census=sha(census))
    assignment = encode(dict(run='ta3103', result=draw))
    with patch.multiple(grading, CENSUS=sha(census), PINS={'ta3103': sha(assignment)}):
        study = grading.project(assignment, census, roles, roots.tobytes(), raw,
                                collection(), guard)
    for group, topics in ((study.depth, DEPTH), (study.general, GENERAL)):
        require(group.topics == topics and group.roots == tuple(roots[list(topics)])
                and group.rows == tuple(map(expected, topics)), 'Independent source order')
    return study


def rehearsal():
    signal.alarm(120)
    start = time.monotonic()
    study = inputs()
    seconds = time.monotonic() - start
    pin = study.digest()
    result = analyze(study, pin, synthetic_run(study.depth), synthetic_run(study.general), guard)
    require(result['scale_screen'] and not result['retention_sensitive'], 'Synthetic uplift')
    require(result['general']['means']['dense']['no_gain'] == 1
            and result['general']['means']['dense']['no_useful'] == 2, 'Loss of zeros')
    reports = {}
    for role in ('depth', 'general', 'without_largest'):
        entry = result[role]
        change = entry['differences']['protected:both-blind']['ndcg10']
        reports[role] = dict(topics=entry['topics'], groups=entry['groups'],
                             draws=entry['draws'], mean=change['mean'])
    elapsed = time.monotonic() - start
    require(elapsed < 120, 'Grading elapsed')
    return dict(synthetic=True, source_seconds=seconds, total_seconds=elapsed,
                peak_bytes=guard(), projection=pin, reports=reports)


if __name__ == '__main__':
    print(json.dumps(rehearsal(), sort_keys=True, allow_nan=False))
