"""TRAIN panel eligibility must survive alias links outside the judgments."""

import json
import unittest

from l3_anchor_frame import complete_groups, frame


def sample(zeros=1, extras=()):
    row = list(enumerate([3] * 3 + [2] * 3 + [0] * zeros + list(extras)))
    owners = {i: 17 for i in range(len(row) + 2)}
    tokens = {i: bytes([i]) for i in owners}
    return {17: row}, owners, tokens


class Anchor(unittest.TestCase):
    def test_different_requirements(self):
        for z in range(5):
            rows, owners, tokens = sample(z)
            x = frame(rows, owners, set(), tokens, (1,))
            self.assertEqual(x['before'], x['after'])
            self.assertEqual(x['prefix'], {'1': [int(z > 0)] * 2})
            self.assertEqual(x['after']['zero_' + str(min(z, 3))], 1)
            self.assertEqual(x['background'], 2)
            json.dumps(x, allow_nan=False)

    def test_background_bridge(self):
        rows, owners, tokens = sample()
        tokens[8] = tokens[7]
        x = frame(rows, owners, {(7, 0), (8, 1)}, tokens)
        self.assertEqual(x['background_token_edges'], 1)
        self.assertEqual(x['before']['eligible'], 1)
        self.assertEqual(x['after']['lost_depth'], 1)
        self.assertEqual(x['after']['eligible'], 0)

    def test_mixed_zero_is_not_a_negative(self):
        rows, owners, tokens = sample(extras=[1])
        tokens[7] = tokens[6]
        x = frame(rows, owners, set(), tokens)
        self.assertEqual(x['after']['mixed'], 1)
        self.assertEqual(x['after']['zero_0'], 1)
        self.assertEqual(x['after']['eligible'], 0)

    def test_different_ids_same_family(self):
        rows, owners, tokens = sample(2)
        tokens[7] = tokens[6]
        x = frame(rows, owners, {(7, 6)}, tokens)
        self.assertEqual(x['token_edges'], 1)
        self.assertEqual(x['changed_representatives'], 0)
        self.assertEqual(x['before']['zero_1'], 1)
        self.assertEqual(x['after']['eligible'], 1)

    def test_sole_based_on_all_topics(self):
        rows, _, _ = sample()
        entries = dict(rows[17])
        table = {'a': entries, 'b': {7: 1}, 'c': {i + 8: g for i, g in entries.items()}}
        roots = [0, 0, 2] + [0] * 8 + [2] * 8 + [19]
        n, sole, owners, edges = complete_groups(table, {i: i for i in range(17)}, roots, {(15, 8)})
        self.assertEqual(n, 2)
        self.assertEqual(list(sole), [2])
        self.assertEqual(owners, dict.fromkeys(range(8, 16), 2))
        self.assertEqual(edges, {(15, 8)})

    def test_crossing_missing_and_alignment(self):
        rows, owners, tokens = sample()
        with self.assertRaises(ValueError):
            frame(rows, owners, set(), {0: tokens[0]})
        with self.assertRaises(ValueError):
            frame(rows, owners, {(9, 0)}, tokens)
        with self.assertRaises(ValueError):
            frame(rows, owners, set(), tokens, (1, 2))
        rows[18] = [(i + 9, g) for i, g in rows[17]]
        owners.update(dict.fromkeys(range(9, 16), 18))
        tokens.update({i: bytes([i]) for i in range(9, 16)})
        with self.assertRaises(ValueError):
            frame(rows, owners, {(9, 0)}, tokens)
        tokens[9] = tokens[7]
        with self.assertRaises(ValueError):
            frame(rows, owners, set(), tokens)
