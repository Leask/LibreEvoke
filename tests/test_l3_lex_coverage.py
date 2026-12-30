"""Offline controls and native tokenizer smoke, no external inputs."""

import os
import unittest

from l3_lex_coverage import Probe, observe, prior


def tokenize(s, parsed=False):
    if parsed:
        return None if s.startswith('-') else {s}
    return set(s)


class CoverageTest(unittest.TestCase):
    def test_controls_and_grade_weight(self):
        x = observe({'a': 'xy', 'b': 'uv'}, {'k': 'x', 'm': 'v', 'p': 'x'},
                    {'a': {'k': 2, 'm': 2}, 'b': {'m': 3, 'p': 0}}, tokenize)
        self.assertEqual(x['common'], 2)
        self.assertEqual(x['results']['II']['hit'], 2)
        self.assertEqual(x['results']['II']['grades'], [0., None, .5, 1.])
        self.assertEqual(x['results']['II']['placebo'], 1)
        self.assertEqual(x['results']['RR']['wins'], 2)
        self.assertEqual(x['results']['PI']['wins'], 2)
        self.assertFalse(x['require_symmetric_control'])

    def test_parser_control_exclusion(self):
        x = observe({'a': '-x', 'b': 'y', 'c': 'z'}, {'k': 'z'},
                    {q: {'k': 0} for q in 'abc'}, tokenize)
        self.assertEqual(x['unsupported'], 1)
        self.assertEqual(x['common'], 1)
        self.assertEqual(x['positive'], 0)
        self.assertEqual(x['results']['PI']['hit'], 0)

    def test_run(self):
        self.assertEqual(prior('\u5317\u4eac\u5927\u5b66'), {'\u5317\u4eac\u5927\u5b66'})


@unittest.skipUnless(os.environ.get('L3_PROBE'), 'Native package is built on Rio only')
class NativeTest(unittest.TestCase):
    def test_simple_and_unsupported(self):
        c = Probe(os.environ['L3_PROBE'])
        self.assertEqual(c('Alpha BETA', True), {'alpha', 'beta'})
        self.assertEqual(c('Alpha BETA'), c('Alpha BETA', True))
        self.assertIsNone(c('-cat', True))
        self.assertIsNone(c('"a b"', True))
        self.assertEqual(c(''), set())
        with self.assertRaises(ValueError):
            c('x\0y')

    def test_chinese_no_space_and_composition(self):
        c = Probe(os.environ['L3_PROBE'])
        text = '\u5317\u4eac\u5927\u5b66\u4eba\u5de5\u667a\u80fd'
        self.assertEqual(c(text, True), {text})
        self.assertGreater(len(c(text)), 1)
        self.assertEqual(c('Cafe\u0301'), c('CAF\u00c9'))
