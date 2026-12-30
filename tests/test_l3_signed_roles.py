"""Synthetic role separation, complete EOF, and posting bounds."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from l3_dense_readout import TILE, Signed, lexical_tile, score_roles
from l3_signed_dry import BETA, ORDER, fixture, replay
from l3_train_readout import bounds, lexical_parts


class Columns(TestCase):
    def test_search_intervals(self):
        for dtype in (np.int32, np.int64):
            for data in ([], [0], [1, 3, 7, 2 ** 31 - 1]):
                ids = np.array(data, dtype=dtype)
                for start, stop in ((0, 0), (3, 7), (5, 8192), (0, 2 ** 31 - 1),
                                    (2 ** 31 - 1, 2 ** 31), (0, 2 ** 32)):
                    expected = [sum(v < x for v in data) for x in (start, stop)]
                    np.testing.assert_array_equal(bounds(ids, start, stop), expected)

    def test_raw_lexical_bytes(self):
        _, _, lex, _, _ = fixture(TILE + 23, 3, 4, (2, 3))
        words = ('x', 'z', 'x')
        oracle = lex.score(words, 1.)
        parts = lexical_parts(lex, words, 1.)
        seen = 0
        for i in range(0, len(oracle.scores), 13):
            expected = oracle.scores[i:i + 13]
            x, visits = lexical_tile(parts, lex.norm, i, len(expected))
            self.assertEqual(x.tobytes(), expected.tobytes())
            seen += visits
        self.assertEqual(seen, oracle.full_visits)
        self.assertGreater(oracle.scores[0], oracle.scores[-3])


class Paired(TestCase):
    def setUp(self):
        self.c, docs, self.lex, self.study, self.headers = fixture(97, 5, 8, (2, 3))
        self.blocks = [(0, docs)]

    def run_roles(self, blocks, *, study=None, headers=None, pin=None):
        study = study or self.study
        return score_roles(self.c, blocks, study, *(headers or self.headers), self.lex,
                           study_pin=pin or study.digest(), lexical_order=ORDER, beta=BETA)

    def unopened(self):
        self.fail('Touched document stream before validating both roles')
        yield

    def test_roles_and_batch_tails(self):
        result = replay(TILE + 5, 6, 8, (129, 130))
        self.assertEqual(result['shared_bytes'] * 2, result['separate_bytes'])
        self.assertEqual(result['comparisons_per_arm'], 259 * (TILE + 11))

    def test_study_and_labels(self):
        s = self.study
        for g in (s.general._replace(role='fit'), s.general._replace(order='5' * 64),
                  s.general._replace(roots=(0, 1, 3)), s.general._replace(topics=(0, 1, 3)),
                  s.general._replace(origin='6' * 64)):
            with self.assertRaises(ValueError):
                self.run_roles(self.unopened(), study=s._replace(general=g))
        with self.assertRaises(ValueError):
            self.run_roles(self.unopened(), study=s._replace(fit_roots=(0,)))
        with self.assertRaises(ValueError):
            self.run_roles(self.unopened(), pin='9' * 64)

    def test_bad_encoding(self):
        depth, general = self.headers
        role, origin, q = general
        for headers in ((general, depth), (depth, (role, ORDER, q)),
                        (depth, (role, origin, q._replace(topics=q.topics[::-1]))),
                        (depth, (role, origin, q._replace(digest='6' * 64))),
                        (depth, fixture(97, 5, 4, (2, 3))[-1][1])):
            with self.assertRaises(ValueError):
                self.run_roles(self.unopened(), headers=headers)

    def test_both_wait_for_end(self):
        def broken():
            yield from self.blocks
            raise OSError('read error')

        with patch.object(Signed, 'finish', side_effect=AssertionError('early finish')):
            for stream in ([], self.blocks * 2, [(0, -self.blocks[0][1])]):
                with self.assertRaises(ValueError):
                    self.run_roles(stream)
            with self.assertRaises(OSError):
                self.run_roles(broken())
