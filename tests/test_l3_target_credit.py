"""Negative controls for credit attribution. All inputs are synthetic."""

import unittest

import numpy as np
from scipy import sparse

from l3_challenges import credit
from l3_target_credit import arrivals, displacement, replay, row, summary
from test_l3_frontier import run, toy


def edge(k, replacement, sibling=False):
    columns = [(0, 0, 2.), (0, 1., 1.1), (1., 0, replacement)] + [(0, 0, 3.)] * (k - 1)
    t = toy(columns, [0, 2] if sibling else [0], [1])
    teacher = np.full(128, -1.)
    teacher[0] = 1.
    return t, run(t, teacher)


class Ledger(unittest.TestCase):
    def test_tie_only(self):
        for k in (10, 100):
            t, record = edge(k, .75)
            x = row(t, record, k, 'judged', 'Box')
            full = 1. / np.log2(11.) if k == 10 else 1.
            self.assertAlmostEqual(x['recovered'], full / 2)
            self.assertAlmostEqual(x['tie_cost'], full / 2)
            self.assertEqual(x['strict_cost'], 0.)
            self.assertGreater(x['topic_gain_mass'], x['recovered'])

    def test_strict_replacement(self):
        for k in (10, 100):
            t, record = edge(k, .9)
            x = row(t, record, k, 'judged', 'Box')
            self.assertEqual(x['net'], 0.)
            self.assertEqual(x['tie_cost'], 0.)
            self.assertGreater(x['strict_cost'], 0.)

    def test_other_positive_can_take_the_only_seat(self):
        for k in (10, 100):
            t, record = edge(k, .9, True)
            x = row(t, record, k, 'judged', 'Box')
            self.assertGreater(x['topic_gain_mass'], 0.)
            self.assertEqual(x['net'], x['sibling_gain'])
            self.assertGreater(x['sibling_gain'], 0.)
            self.assertEqual(x['recovered'], 0.)
            self.assertEqual(x['strict_cost'] + x['tie_cost'], 0.)

    def test_tampered_hit_credit(self):
        t, record = edge(10, .75)
        box = record['10']['Token']['systems']['judged']['cases']['Box']
        box['rescan']['10']['credits'][0] += .05
        with self.assertRaises(AssertionError):
            row(t, record, 10, 'judged', 'Box')

    def test_denominator(self):
        t, record = edge(10, .75)
        a = row(t, record, 10, 'judged', 'Box')
        record['10']['Token']['systems']['judged']['cases']['Box']['status'] = 'unresolved'
        b = row(t, record, 10, 'judged', 'Box')
        self.assertEqual(a['opportunity'], b['opportunity'])
        self.assertEqual(b['measured'], 0.)
        zero = dict.fromkeys(a, 0.)
        report = summary([a, b, zero], np.arange(3), np.array([[0, 1, 2], [2, 2, 2]]))
        share = report['fraction']
        self.assertAlmostEqual(share['value'], a['recovered'] / (2 * a['opportunity']))
        self.assertEqual(share['excluded'], 1)
        self.assertIsNone(summary([zero], np.array([0]), np.array([[0]]))['fraction']['ci'])

    def test_brute_force_deletions(self):
        rng = np.random.default_rng(1231)
        pos = np.array([0, 1, 2, 3, 4])
        for k in (10, 100):
            for _ in range(40):
                old, new = rng.integers(0, 9, (2, 128)).astype(float)
                entrants = arrivals(old, new, pos, k)
                self.assertFalse(entrants[pos].any())
                above, tied = displacement(new, pos, k, entrants)
                for i, p in enumerate(pos):
                    def masked(mask):
                        return credit(np.where(mask, 0., new), pos, k, sparse=True)[i]

                    start, end = masked(False), masked(entrants)
                    left = masked(entrants & (new > new[p]))
                    right = masked(entrants & (new == new[p]))
                    self.assertAlmostEqual(above[i] + tied[i], end - start)
                    self.assertAlmostEqual(above[i], ((left - start) + (end - right)) / 2)

    def test_prepared_replay_no_resolve(self):
        t, record = edge(10, .75)
        record.update(topic=0, group=0)
        table = np.insert(record['token'], 2, 0.)
        teacher = table.copy()
        for col, k in enumerate((10, 100)):
            teacher[col] += sum(record[str(k)]['Token']['change'])
        post = sparse.vstack([t.postings[:2], sparse.csr_matrix((62, 128)), t.postings[2:]], format='csr')
        original = sparse.csr_matrix(np.ones((1, 65)))
        truth = [(t.ids, t.grades, None)]
        dense = np.full((1, 128), -1.)
        dense[0, 0] = 1.
        prepared = (original, original, post, truth, dense, np.arange(128), None, None,
                    dict(Token=table[None], WeMM=teacher[None]), [record['visits']], None,
                    np.zeros(1, dtype=int), np.zeros((4, 1), dtype=int))
        # Embed the already solved two-key witness in Q64, keeping its scores.
        seen = set()
        for k in (10, 100):
            for s in ('judged', 'all'):
                for case in record[str(k)]['Token']['systems'][s]['cases'].values():
                    if case['status'] == 'feasible' and id(case) not in seen:
                        case['weights'].extend([1.] * 62)
                        seen.add(id(case))
        stats = replay(prepared, iter([record]))
        self.assertEqual(len(stats), 8)
        self.assertAlmostEqual(stats['10_judged_Box']['tie_cost']['mean'], .5 / np.log2(11.))
        with self.assertRaises(ValueError):
            replay(prepared, iter([]))

    def test_swapped_opportunity_with_same_total(self):
        t, record = edge(10, .9, True)
        record.update(topic=0, group=0)
        table = np.insert(record['token'], 2, 0.)
        post = sparse.vstack([t.postings[:2], sparse.csr_matrix((62, 128)), t.postings[2:]], format='csr')
        q = sparse.csr_matrix(np.ones((1, 65)))
        dense = np.full((1, 128), -1.)
        dense[0, 0] = 1.
        prepared = (q, q, post, [(t.ids, t.grades, None)], dense, np.arange(128), None, None,
                    dict(Token=table[None]), [record['visits']], None,
                    np.zeros(1, dtype=int), np.zeros((4, 1), dtype=int))
        record['10']['Token']['change'].reverse()
        with self.assertRaises(AssertionError):
            replay(prepared, [record])
