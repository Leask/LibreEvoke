"""Synthetic ordinal retention tests; no access to real TRAIN outcomes."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, lcm, log2
import signal
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment

import l3_retention as r
from l3_dense_screen import peak
from l3_supply import require
from test_l3_query_ledgers import geometry, reader, sample
from test_l3_rank_trace import simple


def transport(h, left, right):
    """Uniform subsets as equally weighted copies, not a count approximation."""
    def subsets(n, m):
        return [sum(1 << i for i in s if i < h)
                for s in combinations(range(n), m)]

    a, b = subsets(*left), subsets(*right)
    n = lcm(len(a), len(b))
    costs = np.array([[(x & y).bit_count() for y in b] for x in a])
    matrix = np.tile(costs, (n // len(a), n // len(b)))
    return tuple(F(int(matrix[linear_sum_assignment(matrix, maximize=flag)].sum()), n)
                 for flag in (False, True))


def tiny():
    ties = [(n, m) for n in range(2, 6) for m in range(1, n)]
    for left, right in product(ties, repeat=2):
        for h in range(1, min(left[0], right[0]) + 1):
            yield h, left, right


def swaps():
    return tuple(simple(s, [0, 1], [2, 3]) for s in (
        [2, 1] + [3] * 99, [1, 2] + [3] * 99))


class Retention(TestCase):
    def test_all_small_transports(self):
        for case in tiny():
            self.assertEqual(r.overlap(*case), transport(*case), case)

    def test_large(self):
        tie = 2303643, 100
        self.assertEqual(r.overlap(tie[0], tie, tie), (0, 100))
        self.assertEqual(r.overlap(1, tie, tie), (0, F(100, tie[0])))

    def test_shared_boundary_not_independent(self):
        a, b = [simple(s, [0, 1], [2, 3]) for s in (
            [1, 1] + [2] * 99 + [0], [1, 1] + [2] * 98 + [1, 1])]
        x = r.compare(a, b)
        self.assertEqual((x['old'], x['new']), (F(1, 2), F(1, 2)))
        self.assertTrue(x['flat_certain'])
        for k in ('gain', 'loss', 'hidden', 'shared'):
            self.assertEqual((x[k + '_lo'], x[k + '_hi']), (F(1, 12), F(5, 12)))
        same = r.compare(a, a)
        self.assertTrue(same['flat_possible'] and not same['flat_certain'])

    def test_replaced_and_stable(self):
        a, b = swaps()
        for target, lost in ((b, F(1, 2)), (a, 0)):
            x = r.compare(a, target)
            self.assertEqual((x['net'], x['hidden_lo'], x['hidden_hi']), (0, lost, lost))
            self.assertEqual(x['flat_certain'], bool(lost))

    def test_signed_and_censored(self):
        old = simple([0, 1] + [2] * 101, [0, 1], [2, 3])
        new = simple([-1, -2] + [-3] * 101, [0, 1], [2, 3], signed=True)
        x = r.compare(old, new)
        self.assertEqual((x['gain_lo'], x['net'], x['loss_hi']), (1, 1, 0))
        self.assertGreater(x['up_absent'], 0)
        self.assertGreater(x['up_below'], 0)
        self.assertEqual(r.compare(new, old)['down_below'], x['up_below'])

    def test_no_useful_and_partial(self):
        for grade in (0, 1, 2):
            a = simple([1] * 101, [0, 1], [grade, 0])
            b = simple([2] + [1] * 100, [0, 1], [grade, 0])
            x = r.compare(a, b)
            self.assertFalse(x['flat'])
            self.assertEqual(x['up_partial'] > 0, grade > 0)
            self.assertEqual(x['net'], F(int(grade > 1), 101))
            self.assertEqual(x['old'], x['shared_lo'])

    def test_ordinal_metrics_and_population(self):
        a, b = swaps()
        for change in (dict(trace=b['trace'][::-1]), dict(ndcg10=.1),
                       dict(recall100=0.), dict(eligible=99)):
            with self.assertRaises(ValueError):
                r.compare(a, b | change)
        duplicate = dict(a, trace=a['trace'][:1] * 2)
        with self.assertRaisesRegex(ValueError, 'Ordinal'):
            r.compare(duplicate, duplicate)

    def test_seeds_before_aggregation(self):
        a = simple([1, 2] + [3] * 99, [0], [2])
        b = simple([2, 1] + [3] * 99, [0], [2])
        arms = dict(sae=a, dense=a, frozen=a, dense_bm25=a)
        for s, x, y in zip(r.SEEDS, (a, b, b), (b, a, b), strict=True):
            arms[f'{s}-1-blind'] = x
            arms[f'{s}-1-both'] = y
        rows = dict(zip(r.PAIRS, r._pairs(arms), strict=True))
        x = dict(zip(r.FIELDS, rows['protected:both-blind'], strict=True))
        self.assertEqual((x['net'], x['gain_lo'], x['loss_lo'], x['flat']),
                         (0., 1 / 3, 1 / 3, 1 / 3))

    def test_binding_first(self):
        args = sample()
        columns, receipt = reader.produce(*args, peak)
        columns['depth']['sae'] += b' '
        with patch.object(r, 'analyze', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'Producer receipt'):
                r.review(*args[:3], columns, receipt, peak)

    def test_draw_binding(self):
        values = np.zeros((2, len(r.PAIRS), len(r.FIELDS)))
        with self.assertRaisesRegex(ValueError, 'Draw order'):
            r._summary(np.arange(2), values, dict(seed=12, topics=2, draws='wrong'))


def rehearsal():
    """The existing generated full panel also checks unmodified screen parity."""
    signal.alarm(180)
    start = time.monotonic()
    report = {}

    def diagnostic(*args):
        original, summary = r.review(*args)
        digest = json.dumps(summary, sort_keys=True, allow_nan=False).encode()
        report['summary_sha256'] = sha256(digest).hexdigest()
        for role, n, missing in (('depth', 1249, 0), ('general', 2048, 2),
                                 ('without_largest', 1815, 0)):
            row = summary[role]
            require(row['topics'] == n and row['draws'] == original[role]['draws'],
                    'Synthetic role')
            for block in row['contrasts'].values():
                require(block['flat']['mean'] == (n - missing) / n and
                        block['hidden_hi']['mean'] == 0, 'Role isolation')
            protected = row['contrasts']['protected:both-frozen']
            # A grade-1 pair also swaps in general, with zero net change.
            drop = 1 - 1 / log2(3)
            ideal = fsum(g / log2(i + 2) for i, g in enumerate((3, 3, 3, 2, 2, 2)))
            net = (n - missing) / n * 3 * drop / ideal
            down = drop / fsum(1 / log2(i + 2) for i in range(7)) / n if missing else 0.
            require(abs(protected['ndcg_net']['mean'] - net) < 1e-11 and
                    abs(protected['up_full']['mean'] - (net + down)) < 1e-11 and
                    abs(protected['down_full']['mean'] - down) < 1e-11, 'Promotion')
            if not missing:
                x = protected['ndcg_net']
                require(x['interval'] == [x['mean']] * 2, 'Constant column')
            report[role] = dict(topics=n, flat=protected['flat'], net=protected['ndcg_net'],
                                up=protected['up_full'], down=protected['down_full'])
        return original

    with patch.object(reader, 'reduce_ledgers', diagnostic):
        data = geometry()
    signal.alarm(0)
    return dict(synthetic=True, arms=47, contrasts=len(r.PAIRS), fields=len(r.FIELDS),
                screen_parity=True, draws_per_role=4096, elapsed=time.monotonic() - start,
                peak_bytes=peak(), **data, **report)


if __name__ == '__main__':
    print(json.dumps(rehearsal(), allow_nan=False))
