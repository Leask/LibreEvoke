"""Generated TRAIN readers and attacks on the handoff, never private topics."""

from copy import deepcopy
import json
import signal
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import l3_query_ledgers as reader
from l3_dense_readout import BLOCK, SYSTEMS, score
from l3_dense_screen import BETA, ORDER, peak
from l3_query_frame import Panel, fingerprint
from l3_query_grading import DOCUMENTS
from l3_query_outcomes import analyze, panel
from l3_query_vectors import Dense, Sparse, pin
from l3_signed_dry import fixture
from l3_stream import Semantic
from l3_supply import require
from l3_supply_run import sha
from l3_train_dry import N, SEED, semantic
from l3_train_heads import SPARSE, score_one, validate
from l3_train_pairs import BASE, NAMES, SEEDS, Ledger, checked, contrasts, describe
from test_l3_query_grading import inputs, synthetic_run
from test_l3_rank_trace import simple
from test_l3_train_heads import source


def bank():
    meta, files = source()
    return validate(meta, files.__getitem__)


def bound(group, header, *, width=3):
    n = len(group.topics)
    questions = tuple(f'synthetic {i}' for i in group.topics)
    src = fingerprint(group.role, group.topics, questions, group.origin)
    frame = Panel(group.role, group.topics, questions, group.origin, src)
    terms = tuple(tuple(sorted(set(t))) for t in header[2].terms)
    eye = np.zeros((n, 2, 64, 128), '<f4')
    for i in range(width):
        eye[:, :, i, i] = 1
    keys = np.tile(np.arange(64, dtype='<i4'), (n, 1))
    weights = np.zeros((n, 64), '<f4')
    weights[:, :width] = np.arange(1, width + 1)
    weights[0, :width] = 1.
    student = Sparse(src, terms, '1' * 64, keys, weights, eye, np.zeros(n, '<i4'))
    teacher = Dense(src, header[2].vectors, (5,) * n, '2' * 64, 1.)
    return reader.bind(frame, student, teacher, sparse_pin=pin(student), dense_pin=pin(teacher))


def sample(full=False):
    u, aliases = (2301297, 2346) if full else (103, 7)
    c, docs, lex, study, headers = fixture(u, aliases, 4, (2, 2))
    if full:
        idx = semantic(np.random.default_rng(SEED))
        idx.order = ORDER
    else:
        n = u + aliases
        ptr = np.arange(n + 1)
        idx = Semantic([(0, ptr, ptr[:n] % 5, np.ones(n, '<f2'))], n, order=ORDER)
    with patch('l3_query_frame.SIZES', dict(depth=2, general=2)):
        roles = tuple(bound(g, h) for g, h in zip(study[1:], headers, strict=True))
    net = bank()
    plan = reader.Plan('5' * 64, ORDER, sha(idx.frequencies().astype('<i8')), study.digest(),
                       tuple(r.digest() for r in roles), reader.head_pins(net), BETA)
    blocks = [(i, docs[i:i + BLOCK]) for i in range(0, len(docs), BLOCK)]
    return plan, plan.digest(), study, roles, net, idx, lex, c, blocks


def replay(args, *, full=False):
    columns, receipt = reader.produce(*args, peak)
    plan, expected, study, roles, net, idx, lex, c, blocks = args
    runs = reader.restore(plan, expected, study, columns, receipt, peak)
    for group, x, run in zip(study[1:], roles, runs, strict=True):
        sparse, signed = run
        truth = group.truth(x.role, x.origin, x.topics)
        require(score(c, blocks, x.signed()[2], truth, lex, lexical_order=ORDER,
                      beta=BETA, trace=True) == signed, 'Signed parity')
        for i, (topic, actual) in enumerate(sparse):
            keys, weights, *rest = x.student.row(i)
            terms = x.student.terms[i]
            raw = score_one(net, idx, lex, ORDER, (keys, weights, *rest),
                            terms, *group.rows[i], trace=True)
            require(topic == x.topics[i] and raw == actual, 'Sparse parity')
            live = weights > 0
            independent = idx.score(keys[live], weights[live]).semantic_visits
            require(actual['frozen']['semantic_visits'] == independent and
                    actual['frozen']['lexical_visits'] == lex.score(terms, 1.).full_visits,
                    'Control visits')
        view = panel(group, sparse, signed, peak)
        if full:
            checked(view)
    return columns, receipt


class Handoff(TestCase):
    def test_roundtrip_and_attacks(self):
        args = sample()
        cols, receipt = replay(args)
        for mode in ('whole', 'payload', 'missing', 'role', 'corrupt'):
            swap = deepcopy(cols)
            d = swap['depth']
            a, b = '31011-1-blind', '31011-1-both'
            if mode == 'whole':
                d[a], d[b] = d[b], d[a]
            elif mode == 'payload':
                first = d[a].split(b'\n', 1)
                second = d[b].split(b'\n', 1)
                self.assertNotEqual(first[1], second[1])
                d[a], d[b] = b'\n'.join((first[0], second[1])), b'\n'.join((second[0], first[1]))
            elif mode == 'missing':
                del d['sae']
            elif mode == 'role':
                d['dense'] = cols['general']['dense']
            else:
                d['frozen'] += b'\n'
            with self.assertRaises(ValueError, msg=mode):
                reader.restore(*args[:3], swap, receipt, peak)

    def test_independent_order_even_with_regenerated_digest(self):
        args = sample()
        cols, _ = reader.produce(*args, peak)
        raw = cols['general']['dense'].splitlines(keepends=True)
        cols['general']['dense'] = b''.join((raw[0], raw[2], raw[1]))
        with self.assertRaisesRegex(ValueError, 'Column order'):
            reader.restore(*args[:3], cols, reader._root(args[1], cols), peak)

    def test_common_mode_counts(self):
        args = sample()
        original = reader.score_columns
        for channel in ('semantic_visits', 'lexical_visits'):
            def short(*a, **kw):
                rows = original(*a, **kw)
                for _, row in rows:
                    if row[channel]:
                        row[channel] -= 1
                return rows

            with patch.object(reader, 'score_columns', short):
                with self.assertRaisesRegex(ValueError, 'Independent DF'):
                    reader.produce(*args, peak)

    def test_source_identity_before_serialization(self):
        args = sample()
        original = reader.score_columns

        def swap(*a, **kw):
            order = list(original(*a, **kw))
            i, j = SPARSE.index('31011-1-both'), SPARSE.index('31011-1-blind')
            order[i], order[j] = order[j], order[i]
            return order

        with patch.object(reader, 'score_columns', swap):
            with self.assertRaisesRegex(ValueError, 'Reader column'):
                reader.produce(*args, peak)

    def test_manifest_df(self):
        args = sample()
        df = args[5].frequencies()
        df[0] += 1
        with patch.object(args[5], 'frequencies', return_value=df):
            with self.assertRaisesRegex(ValueError, 'Document DF'):
                reader.produce(*args, peak)

    def test_before_scoring(self):
        args = list(sample())
        net = args[4]
        w = net.weights.copy()
        w[[8, 12]] = w[[12, 8]]
        for at, wrong in [(0, args[0]._replace(beta=.1)), (3, args[3][::-1]),
                          (4, net._replace(weights=w))]:
            changed = list(args)
            changed[at] = wrong
            with patch.object(reader, 'score_columns', side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    reader.produce(*changed, peak)
        args[3][1].student.weights[0, 0] = 4.
        with self.assertRaisesRegex(ValueError, 'Role projection'):
            reader.produce(*args, peak)

    def test_bad_eof(self):
        args = sample()
        for blocks in ([], args[-1] * 2):
            with self.assertRaises(ValueError):
                reader.produce(*args[:-1], blocks, peak)

    def test_denominators(self):
        scores = [2.] * 99 + [1., 1., 0.]
        outcomes = [simple(scores, [99, 101], g) for g in ([2, 3], [1, 0])]
        self.assertEqual([r['recall100'] for r in outcomes], [.25, 0.])
        row = reader_ledger(outcomes)
        self.assertEqual(describe(row, slice(None))['recall100'], .125)

    def test_all_contrast_signs(self):
        values = {k: (i * i + 1) / 4096. for i, k in enumerate(NAMES)}
        cols = {k: reader_ledger([dict(ndcg10=v, recall100=v / 2)]) for k, v in values.items()}
        result = contrasts(cols, slice(None))
        self.assertEqual(len(result), 25)
        for i, seed in enumerate(SEEDS):
            expected = {}
            for flag, label in [(1, 'protected:'), (0, 'open:')]:
                v = {name: values[f'{seed}-{flag}-{name}'] for name in
                     ('coarse', 'blind', 'first', 'second', 'matched', 'noise', 'both')}
                for name in (*BASE, 'coarse', 'blind', 'first', 'second', 'matched', 'noise'):
                    expected[label + 'both-' + name] = v['both'] - (v | values)[name]
                expected[label + 'matched-mean'] = v['matched'] - (v['first'] + v['second']) / 2
            expected['both:protected-open'] = values[f'{seed}-1-both'] - values[f'{seed}-0-both']
            self.assertEqual(result.keys(), expected.keys())
            for name, delta in expected.items():
                np.testing.assert_array_equal(result[name][i, 0], [delta, delta / 2])


def reader_ledger(rows):
    n = len(rows)
    return Ledger(np.arange(n), np.asarray([[r['ndcg10'], r['recall100']] for r in rows]),
                  np.ones(n), np.zeros(n, bool), np.asarray([r.get('no_useful', False) for r in rows]),
                  np.full(n, 101), None)


def geometry():
    study = inputs()
    plan = reader.Plan('3' * 64, study.depth.order, '6' * 64, study.digest(),
                       ('4' * 64, '5' * 64), reader.head_pins(bank()), BETA)
    expected = plan.digest()
    data = {}
    baseline = []
    for g in study[1:]:
        sparse, dense = synthetic_run(g)
        baseline.append((sparse, dense))
        cost = [(7, 4)] * len(g.topics)
        data[g.role] = {}
        for run, names in ((sparse, SPARSE), (dense, SYSTEMS)):
            def records():
                for topic, table in run:
                    out = []
                    for k in names:
                        row = dict(table[k])
                        # The synthetic helper has only primary fields.
                        if k in SYSTEMS:
                            del row['semantic_visits']
                        if k not in (*SYSTEMS, 'sae', 'bm25'):
                            row.update(transport=0., relative_l2=0.)
                        row['ties'] = {key: (0, 0) if k not in SYSTEMS else (1, 1)
                                       for key in ('10', '50', '100', '1000')}
                        out.append((k, row))
                    yield topic, out

            data[g.role].update(reader._columns(g, names, records(), cost, expected))
    receipt = reader._root(expected, data)
    original = analyze(study, plan.grading, *baseline, peak)
    del baseline
    result = reader.reduce_ledgers(plan, expected, study, data, receipt, peak)
    require(original == result and result['scale_screen'], 'Reducer parity')
    return dict(positions=DOCUMENTS, topics=len(study.depth.topics) + len(study.general.topics),
                bytes=sum(len(b) for group in data.values() for b in group.values()),
                synthetic_digest=receipt, draws=[result[k]['draws'] for k in
                                                 ('depth', 'general', 'without_largest')])


def rehearsal(full):
    signal.alarm(120)
    start = time.monotonic()
    if full:
        columns, receipt = replay(sample(full=True), full=True)
        result = dict(positions=N, topics=4, synthetic_digest=receipt,
                      bytes=sum(len(b) for group in columns.values() for b in group.values()))
    else:
        result = geometry()
    elapsed = time.monotonic() - start
    require(elapsed < 120, 'Rehearsal time')
    return dict(synthetic=True, full_positions=full, systems=len(NAMES), elapsed=elapsed,
                peak_bytes=peak(), **result)
