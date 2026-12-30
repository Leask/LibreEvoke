"""Independent rank and posting budget checks, no retrieval artifacts."""

from fractions import Fraction
from itertools import combinations
import unittest

import numpy as np

from l3_rank_cover import Conflict, Target, fractional


def opposing(count, width=2):
    half = width // 2
    d = np.ones((1 + 2 * count, width))
    d[1:count + 1, :half] = 0
    d[count + 1:, half:] = 0
    return Target(np.arange(len(d)), np.arange(width), np.ones(width) / half,
                  [0.] + [1.1] * (2 * count), d)


def separate(strength, n=4):
    # Four disjoint lexical defeats. Each reserve can help just one.
    d = np.ones((n + 1, 3 + n))
    d[:, 3:] *= strength
    d[1:, 3:][np.diag_indices(n)] = 0
    return Target(range(n + 1), range(3 + n), [1.] * 3, [0.] + [1.] * n, d)


def best_rank(lex, docs, freq, swaps, box=False):
    """Exact enumeration on two slots of unit weight each, integer rows.

    All possible strict ranks attain their minimum at an endpoint or
    when a rival ties the target. On ties the target gets first place.
    """
    ans = len(lex)
    for size in (1, 2):
        for keys in combinations(range(len(freq)), size):
            if len({0, 1} - set(keys)) > swaps or sum(freq[k] for k in keys) > sum(freq[:2]):
                continue
            i, j = keys[0], keys[-1]
            lo, hi = (Fraction(3, 4), Fraction(5, 4)) if box else (0, 2)
            points = {lo, hi}
            for row in range(1, len(lex)):
                h = docs[0][j] - docs[row][j]
                delta = docs[0][i] - docs[row][i] - h
                if delta:
                    x = Fraction(lex[row] - lex[0] - 2 * h, delta)
                    if lo < x < hi:
                        points.add(x)
            for x in points:
                scores = [b + a[i] * x + a[j] * (2 - x) for a, b in zip(docs, lex, strict=True)]
                ans = min(ans, 1 + sum(s > scores[0] for s in scores[1:]))
    return ans


class RankCoverTests(unittest.TestCase):
    def test_joint_does_not_mean_top_ten(self):
        t = opposing(1)
        for box in (True, False):
            blocks = t.pack(10, box=box)
            self.assertEqual(len(blocks), 1)
            self.assertEqual(set(blocks[0].rivals), {1, 2})
            self.assertEqual(len(t.validate(blocks, box=box)), 1)
        self.assertEqual(t.screen(blocks, [2, 2], 0)['rank_at_least'], 2)

    def test_disjoint_mixtures_can_exclude_top_k(self):
        for k, width, box in ((10, 2, True), (100, 64, False)):
            t = opposing(k, width)
            proofs = t.pack(k, box=box)
            self.assertEqual(len(proofs), k)
            self.assertTrue(all(len(p.rivals) == 2 for p in proofs))
            self.assertEqual(len(t.validate(proofs, box=box)), k)
            # Each rival can separately be beaten; one weight vector
            # achieves exactly the promised optimistic rank.
            score = t.lex + t.d @ (t.w * np.repeat([1.2, .8], width // 2))
            self.assertEqual(int((score > score[0]).sum()), k)

    def test_reserve_can_break_all_conflicts_or_none(self):
        old = opposing(10)
        t = Target(old.ids, [7, 8, 9], old.w, old.lex, np.c_[old.d, [2.] + [0.] * 20])
        blocks = t.pack(20, box=False)
        self.assertEqual(t.screen(blocks, [11, 11, 1], 0)['rank_at_least'], 11)
        self.assertEqual(t.screen(blocks, [11, 11, 12], 1)['rank_at_least'], 11)
        self.assertEqual(t.screen(blocks, [11, 11, 11], 1)['rank_at_least'], 1)
        score = t.lex + t.d @ [0., 1., 1.]
        self.assertGreater(score[0], max(score[1:]))

    def test_mass_is_shared_not_duplicated(self):
        t = separate(.4)
        report = t.screen(t.pack(4, box=False), [5] * 3 + [4] * 4, 2)
        self.assertEqual(report['possible_union'], 4)
        self.assertEqual(report['by_count'], 2)
        self.assertEqual(report['by_work'], 2)
        self.assertEqual(report['by_mass'], 1)
        self.assertEqual(report['rank_at_least'], 4)
        score = t.lex + t.d @ [.2, .2, 0., 2.6, 0., 0., 0.]
        self.assertEqual(int((score > score[0]).sum()), 3)

    def test_work_upper_bound(self):
        t = separate(1.)
        report = t.screen(t.pack(4, box=False), [5] * 3 + [6] * 4, 2)
        self.assertEqual(report['by_count'], 2)
        self.assertEqual(report['by_work'], 1)
        self.assertEqual(report['rank_at_least'], 4)
        large = 2**60
        self.assertEqual(fractional([(7, 0), (2, large + 1), (1, large)], large), 8)

    def test_exact_contrasts_not_rounded_subtractions(self):
        # Subtracting float64 rows before averaging loses the unit.
        t = Target([4, 5, 6], [0], [1.], [0., 2**55, 0.], [[2**54], [0], [2]])
        proof = Conflict((5, 6), (3., 3.))
        self.assertEqual(len(t.validate([proof], box=False)), 1)
        tie = Target([4, 5, 6], [0], [1.], [0., 2**55, 0.], [[2**54], [0], [0]])
        with self.assertRaises(ValueError):
            tie.validate([proof], box=False)
        for gap in (0, 1.e-9):
            t = Target([3, 4], [0], [1], [0, gap], [[1], [1]])
            self.assertEqual(t.pack(1, box=False), ())

    def test_do_not_reuse_box_or_count_opponents_twice(self):
        t = Target([0, 1], [2, 3], [1, 1], [0., 1.4], [[1, 1], [0, 1]])
        blocks = t.pack(1, box=True)
        self.assertEqual(len(blocks), 1)
        with self.assertRaises(ValueError):
            t.screen(blocks, [1, 2], 1)
        with self.assertRaises(ValueError):
            t.validate(blocks * 2, box=True)
        for block in (Conflict((0,), (1,)), Conflict((1,), (-1,)), Conflict((1, 1), (1, 1))):
            with self.assertRaises(ValueError):
                t.validate([block], box=True)
        for df, swaps in (([0, 2], 0), ([1, 2], 3), ([1., 2.], 1), ([1, 2], True)):
            with self.assertRaises(ValueError):
                t.screen([], df, swaps)

    def test_exhaustive_slots_and_exact_tie_points(self):
        rng = np.random.default_rng(31001)
        for _ in range(40):
            docs = rng.integers(0, 5, (9, 5)).tolist()
            lex = rng.integers(0, 8, 9).tolist()
            df = [sum(r[i] > 0 for r in docs) + int(rng.integers(5)) for i in range(5)]
            t = Target(range(9), range(5), [1, 1], lex, docs)
            self.assertLessEqual(1 + len(t.pack(8, box=True)), best_rank(lex, docs, df, 0, True))
            blocks = t.pack(8, box=False)
            for swaps in (0, 1, 2):
                bound = t.screen(blocks, df, swaps)
                self.assertLessEqual(bound['rank_at_least'], best_rank(lex, docs, df, swaps))

    def test_invalid_or_mutated_source(self):
        ids = np.array([81, 83])
        t = Target(ids, [7], [1], [0, 1], [[1], [1]])
        ids[1] = 81
        self.assertEqual(t.pack(1, box=False)[0].rivals, (83,))
        for keys, scores, ids in (([7], [0, 1], [0, 0]), ([7], [1, np.nan], [0, 1]),
                                 ([7, 7], [0, 1], [0, 1])):
            with self.assertRaises(ValueError):
                Target(ids, keys, [1], scores, [[1], [1]])
