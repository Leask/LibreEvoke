"""Cross-article inputs: never treat a vowel sign as a word boundary."""

import unittest

import numpy as np

import l2_bn_fit as bn
from l2_fiqa import bm25
from l2_sw_fit import SW, targets


class LexicalTest(unittest.TestCase):
    def test_bengali(self):
        a = '\u09ac\u09be\u0982\u09b2\u09be'
        b = '\u09ac\u09bf'
        self.assertEqual(dict(bn.terms(a + '\u0964' + b + ' ' + a)), {a: 2, b: 1})
        q, d = bn.bm25([a + ' ' + a, b, 'missing'], [a + ' ' + a, b])
        idf = np.log(3. / 1.5)
        expected = np.diag([4.4 / (2. + 1.2 * 1.25), 2.2 / (1. + 1.2 * .75)]).astype('f2')
        np.testing.assert_allclose((q @ d.T).toarray(), idf * np.vstack([expected, [0., 0.]]), rtol=1.e-6)

    def test_ascii_parity(self):
        qs = ['Blue green', 'Green! Green', '', 'unknown', 'a b c']
        docs = ['green & blue', 'blue blue green', '', 'c b a a', 'yellow c blue green']
        q, d = bn.bm25(qs, docs)
        q0, d0 = bm25(qs, docs)
        for x, y in ((q, q0), (d, d0)):
            np.testing.assert_array_equal(x.getnnz(axis=1), y.getnnz(axis=1))
        np.testing.assert_allclose((q @ d.T).toarray(), (q0 @ d0.T).toarray(), rtol=1.e-6)

    def test_split_target_order(self):
        from types import SimpleNamespace

        def load(path):
            self.assertEqual(path.name, 'fake')
            return {}, {'b': 0, 'a': 0}, {'1': {'a': 1, 'b': 0}, '2': {'b': 0}}

        fake = SimpleNamespace(supply=SimpleNamespace(load=load))
        source = SW._replace(supply_id='fake', module=fake)
        roles = dict(sets=dict(fit=['1'], readout=['2']), keep={'1': ['a']})
        self.assertEqual(targets(roles, 'fit', source), [[(1, 1)]])
        self.assertEqual(targets(roles, 'readout', source), [[(0, 0)]])
        self.assertRaises(ValueError, targets, roles, 'unused', source)
