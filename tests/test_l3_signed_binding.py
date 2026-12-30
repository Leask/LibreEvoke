"""L3.4 FIT bridge fixtures. No real examples, model, queries, or labels."""

from hashlib import sha256
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from l3_blind_inputs import View
from l3_dense_binding import FIT, bind, frame, measure, texts
from l3_dense_inventory import identity
from l3_dense_readout import calibration
from l3_isolation import order_sha
from l3_train_reader import serialize
from l3_visibility import payload
from test_l3_lex_score import fixture


def encoded(x):
    return json.dumps(x, separators=(',', ':'), sort_keys=True).encode()


def pin(raw):
    return sha256(raw).hexdigest()


def fake_student(tokenizer, selected, role):
    return {p: payload([100 + int(s.split(':')[-1])], role) for p, s in selected.items()}


class Binding(TestCase):
    @classmethod
    def setUpClass(cls):
        order = list(range(FIT))[::-1]
        cls.topics = tuple(order)
        cls.questions = {i: 't:' + str(i) for i in order}
        cls.documents = {i: f'{i // 5}_{max(1, i % 5)}'.ljust(768, 'x') + f':{i}'
                         for i in range(5 * FIT)}
        cls.lex = fixture(['x y', 'x x', 'y', 'x', 'y x x x'] * FIT)
        raw = cls.lex.score(['x'], 1.).scores
        qs = fake_student(None, cls.questions, 'query')
        docs = fake_student(None, cls.documents, 'document')
        shown, inputs, expected = [], [], []
        for t in order:
            p = 5 * t
            shown.append([p + j for j in (0, 2, 1, 3, 4)])
            perm = [p + j for j in (3, 1, 2, 0, 4)]
            expected.append(perm)
            view = View(qs[t], tuple(docs[j] for j in perm), (0, 0))
            inputs.append(serialize(view, raw[perm].tolist()))
        cls.expected = np.asarray(expected)
        cls.raw = raw[cls.expected]
        keys = [identity(s[:768]) for s in cls.documents.values()]
        ix = {k: i for i, k in enumerate(dict.fromkeys(keys))}
        cls.mapping = SimpleNamespace(slot=np.array([ix[k] for k in keys], dtype='<i4'),
                                      key=np.asarray(list(ix), dtype='V32'))
        # Neither third pair nor unexposed tail is valid UTF-8 or JSON.
        endpoints = b','.join(b'[' + encoded(row) + b',[\xff]]' for row in shown)
        cls.roles = (b'{"endpoints":[' + endpoints + b',[[\xff],[\xff]]],"split":{"depth":[\xff],'
                     b'"fit":' + encoded(order)[:-1] + b',\xff],"general":[\xff]}}')
        cls.inputs = encoded(inputs)[:-1] + b',[[\xff]]]'
        cls.qrels = b'qid\t-\tpid\trel\n' + b''.join(
            f'q{i}\t'.encode() + b'\xff\n' for i in [0, 0, *range(1, FIT + 1)])
        cls.queries = (b'qid\ttext\n' + f'q{FIT}\t'.encode() + b'\xff\n'
                       + b''.join(f'q{i}\t t:{i}  \n'.encode() for i in order))
        cls.draw = dict(
            fit=2048, files={'inputs.json': pin(cls.inputs), 'roles.json': pin(cls.roles)},
            order=dict(queries=order_sha([f'q{i}' for i in range(FIT + 1)])),
            sources={'queries.train.tsv': pin(cls.queries), 'qrels.train.tsv': pin(cls.qrels)},
            prefixes={str(k): dict(inputs=pin(encoded(inputs[:k]))) for k in (32, FIT)},
        )

    def project(self, **kwargs):
        data = frame(self.draw, self.roles, self.inputs, FIT + 1, FIT * 5)
        questions = texts(self.draw, data.topics, self.qrels, self.queries)
        self.assertEqual(questions, self.questions)
        self.assertEqual(data.topics, self.topics)
        args = dict(questions=questions, documents=self.documents, mapping=self.mapping,
                    lexical=self.lex, terms=lambda x: ['x'], tokenizer=None)
        with patch('l3_dense_binding.student', side_effect=fake_student):
            return bind(data, **{**args, **kwargs})

    def test_display_binding_and_teacher_alias(self):
        bound = self.project()
        np.testing.assert_array_equal(bound.positions, self.expected)
        np.testing.assert_array_equal(bound.lexical, self.raw)
        np.testing.assert_array_equal(bound.slots, self.mapping.slot[self.expected])
        self.assertTrue((bound.slots[:, 1] == bound.slots[:, 3]).all())
        self.assertTrue((bound.lexical[:, 1] != bound.lexical[:, 3]).all())
        slots = np.unique(bound.slots)
        queries = np.ones((FIT, 1), '<f4')
        docs = np.tile([1, 1, -1, -1], FIT).astype('<f4').reshape(-1, 1)
        args = (queries, pin(queries), slots, docs, pin(docs))
        out = measure(bound, bound.topics, *args)
        values = docs[bound.slots, 0].astype(np.float64)
        self.assertEqual(out, calibration(values, self.raw))
        self.assertAlmostEqual(out['beta'], np.sqrt(4.8 * FIT / out['bm25_energy']))
        moved = np.roll(values, 1, axis=1)
        self.assertTrue(np.all(np.any(moved != values, axis=1)))
        swapped = calibration(moved, self.raw)
        self.assertAlmostEqual(out['beta'], swapped['beta'])
        self.assertNotEqual(out['dense_sha256'], swapped['dense_sha256'])
        with self.assertRaises(ValueError):
            measure(bound, bound.topics[::-1], *args)
        with self.assertRaises(ValueError):
            measure(bound, bound.topics, queries, pin(queries), slots[::-1], docs, pin(docs))

    def test_unbound_rows_and_prefix_changes_fail(self):
        with self.assertRaises(ValueError):
            self.project(documents={**self.documents, 99999: 'extra'})
        moved = dict(self.documents)
        moved[0], moved[1] = moved[1], moved[0]
        with self.assertRaises(ValueError):
            self.project(documents=moved)
        moved = dict(self.documents)
        moved[10] = 'changed:10'
        with self.assertRaises(ValueError):
            self.project(documents=moved)
        with self.assertRaises(ValueError):
            self.project(terms=lambda _: ['y'])
        with self.assertRaises(ValueError):
            self.project(questions={**self.questions, 3: 't:2'})

    def test_witness_failures(self):
        for roles in (self.roles + b'x', self.roles.replace(b'\xff', b'5')):
            with self.assertRaises(ValueError):
                frame(self.draw, roles, self.inputs, FIT + 1, FIT * 5)
        bad = dict(self.draw, prefixes={'32': dict(inputs='0' * 64)})
        with self.assertRaises(ValueError):
            frame(bad, self.roles, self.inputs, FIT + 1, FIT * 5)
        with self.assertRaises(ValueError):
            texts(self.draw, self.topics, self.qrels[:-1], self.queries)
        with self.assertRaises(ValueError):
            texts(dict(self.draw, order=dict(queries='0')), self.topics, self.qrels, self.queries)
