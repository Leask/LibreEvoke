"""Joint rank feasibility, with exhaustive independent tiny populations."""

from itertools import product
from unittest import TestCase

from l3_graded import D
from l3_query_order import order
from l3_query_outcomes import _verify, trace_order
from l3_rank_trace import ABSENT, CENSORED, Item
from test_l3_rank_trace import simple


def realizable(n):
    """Enumerate actual score vectors including zero ineligible documents."""
    found = set()
    for scores in product(range(5), repeat=4):
        if sum(x > 0 for x in scores) != n:
            continue

        def trace(x):
            if not x:
                return ABSENT
            a, b = scores[:2], scores[2:]
            return (sum(y > x for y in a), a.count(x) - 1,
                    sum(y > x for y in b), b.count(x))

        found.add(tuple(map(trace, scores[:2])))
    return found


def items(*rows):
    return tuple(Item(i, 3 - i, row) for i, row in enumerate(rows))


class Population(TestCase):
    def test_untied_second_place(self):
        valid = simple([2., 1., 3.], [0, 1], [3, 2])
        truth = ((0, 3), (1, 2))
        ideal = 3. + 2. * D[1]
        _verify(valid, truth, ideal, 2)
        a, b = valid['trace']
        bad = dict(valid, trace=(a, b._replace(counts=(1, 0, 0, 0))),
                   ndcg10=5 * D[1] / ideal)
        self.assertAlmostEqual(bad['ndcg10'] - valid['ndcg10'], .061442547954487114)
        with self.assertRaisesRegex(ValueError, 'unjudged order'):
            _verify(bad, truth, ideal, 2)
        with self.assertRaisesRegex(ValueError, 'unjudged order'):
            order(bad['trace'], truth)

    def test_tiny_all_weak_orders(self):
        # Two judged slots and two possible unjudged, possibly absent.
        candidates = [ABSENT, *product(range(2), range(2), range(3), range(3))]
        for n in range(5):
            feasible = realizable(n)
            accepted = set()
            for pair in product(candidates, repeat=2):
                if n - sum(c != ABSENT for c in pair) > 2:
                    continue  # Outside this four-document fixture.
                try:
                    trace_order(items(*pair), n)
                except ValueError:
                    continue
                accepted.add(pair)
            self.assertEqual(accepted, feasible)

    def test_censored_floor_and_prior_ties(self):
        last = (1, 0, *CENSORED)
        rows = items((0, 0, 99, 20), last)
        self.assertEqual(trace_order(rows, 121), [0, 1])
        for trace, n in [
            (rows, 120),
            (items((0, 0, *CENSORED)), 100),
            (items((0, 0, *CENSORED), (1, 0, 99, 0)), 200),
            (items((0, 0, 100, 0)), 101),
            (items((0, 1, 0, 1), (0, 1, 0, 2)), 4),
            (items((0, 0, 3, 2), (1, 0, 4, 0)), 8),
            (items((0, 0, False, 0)), 1),
            (items((0, 0, 0, -1)), 1),
            (items((0, 0, 0, 0)), 0),
        ]:
            with self.assertRaises(ValueError):
                trace_order(trace, n)

    def test_native_large_tie_and_signed_tail(self):
        truth = ((0, 3), (1, 2))
        for signed in (False, True):
            row = simple([1., -1. if signed else 0.] + [1.] * 1200,
                         [0, 1], [3, 2], signed=signed)
            _verify(row, truth, 3 + 2 * D[1], 2)
            self.assertEqual(row['trace'][0].counts, (0, 0, 0, 1200))
            self.assertEqual(row['trace'][1].counts, (1, 0, *CENSORED) if signed else ABSENT)
