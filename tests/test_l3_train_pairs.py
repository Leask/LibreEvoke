"""Unequal-root and per-ordinal controls, no model or panel inputs."""

from hashlib import sha256
from unittest import TestCase

import numpy as np

from l3_train_pairs import (
    Ledger, NAMES, Panel, SEEDS, bootstrap, checked, contrasts, decision, report, screen,
)


def make(roots, offset=0):
    n = len(roots)
    topics = np.arange(n) + offset
    visits = np.tile([70, 30], (n, 1))
    zero = np.zeros(n, dtype=bool)
    ledgers = {}
    for name in NAMES:
        v = visits.copy()
        eligible = np.full(n, 80)
        if name.startswith('dense'):
            v = None
            eligible[:] = 2303643
        elif name == 'sae':
            v[:, 1] = 0
            eligible[:] = 60
        elif name == 'bm25':
            v[:, 0] = 0
            eligible[:] = 26
        ledgers[name] = Ledger(topics.copy(), np.full((n, 2), .5), np.full(n, .8),
                               zero.copy(), zero.copy(), eligible, v)
    return Panel(topics, roots, ledgers)


def fixture():
    dr = np.arange(1249) + 3000
    gr = np.r_[np.full(233, 5000), [5001, 5001, 5002, 5002], np.arange(1811) + 5003]
    return make(dr), make(gr, 1249), np.arange(2048)


class Pairs(TestCase):
    def test_cluster_ratio_matches_explicit_sample(self):
        group = np.array([33, 9, 10, 33, 33, 33, 33])
        y = np.array([[0, 6], [1, 6], [1, 6], [0, 6], [0, 6], [0, 6], [0, 6]])
        got, pin = bootstrap(group, y.astype(float), 34023, repeats=305)
        draws = np.random.default_rng(34023).integers(3, size=(305, 3), dtype=np.int32)
        self.assertEqual(pin, sha256(draws.astype('<i4').tobytes()).hexdigest())
        labels = np.unique(group)
        for row, draw in zip(got, draws, strict=True):
            chosen = np.concatenate([y[group == labels[k]] for k in draw])
            np.testing.assert_array_equal(row, chosen.mean(0))
        self.assertIn(2 / 7, got[:, 0])
        self.assertNotIn(2 / 3, got[:, 0])

    def test_synthetic_screen(self):
        depth, general, fit = fixture()
        for s, gain in zip((31011, 31013, 31019), (.01, .02, .03), strict=True):
            depth.ledgers[f'{s}-1-both'].scores[:, 0] += gain
            row = general.ledgers[f'{s}-1-both'].scores
            row[:233, 0] -= .25
            row[233:, 0] += .01
        out = screen(depth, general, fit)
        self.assertFalse(out['scale_screen'])
        self.assertTrue(out['retention_sensitive'])
        self.assertFalse(out['checks']['retention'])
        self.assertEqual(out['general']['largest'], 233)
        self.assertEqual(out['without_largest']['topics'], 1815)
        primary = out['depth']['differences']['protected:both-blind']['ndcg10']
        np.testing.assert_allclose(primary['interval'], [.02, .02])
        np.testing.assert_allclose(primary['by_seed'], [.01, .02, .03])
        self.assertEqual(out['depth']['means']['frozen']['p95'], 100)
        self.assertEqual(len(out['general']['means']), 47)
        self.assertAlmostEqual(out['general']['effective'], 74.7541170599558)
        self.assertEqual(out['general']['groups'], 1814)

    def test_paired_before_bootstrap(self):
        panel = make(np.arange(13))
        panel.ledgers['31011-1-both'].scores[:] = .75
        panel.ledgers['31019-1-both'].scores[:] = .25
        panel.ledgers['31011-1-second'].scores[:] = 1.
        pairs = contrasts(panel.ledgers, slice(None))
        np.testing.assert_array_equal(pairs['protected:both-blind'].mean(0), 0.)
        np.testing.assert_array_equal(pairs['protected:matched-mean'][0], -.25)
        np.testing.assert_array_equal(pairs['open:matched-mean'], 0.)

    def test_seed_permutation_is_not_a_positive_lower_bound(self):
        depth, general, fit = fixture()
        depth.ledgers['frozen'].scores[:, 0] = .25
        for seed, a, b in zip(SEEDS, (1., 0., .2), (.2, 1., 0.), strict=True):
            depth.ledgers[f'{seed}-1-both'].scores[:, 0] = a
            depth.ledgers[f'{seed}-1-blind'].scores[:, 0] = b
        outcome = screen(depth, general, fit)
        key = 'protected:both-blind'
        primary = outcome['depth']['differences'][key]['ndcg10']
        self.assertEqual(primary['mean'], 0.)
        self.assertEqual(primary['interval'], [0., 0.])
        self.assertFalse(outcome['scale_screen'])
        self.assertFalse(outcome['checks']['disclosure'])
        self.assertTrue(all(v for k, v in outcome['checks'].items() if k != 'disclosure'))

        depth.ledgers['31019-1-both'].scores[:, 0] = np.nextafter(.2, 1.)
        out = report(depth, slice(8), 34021)['differences'][key]['ndcg10']
        self.assertEqual(out['mean'], np.spacing(.2) / 3)
        self.assertGreater(out['interval'][0], 0.)

    def test_no_judged_at_ten_can_still_recall(self):
        panel = make(np.arange(13))
        row = panel.ledgers['frozen']
        row.judged[4] = 0.
        with self.assertRaisesRegex(ValueError, 'Zero denominator'):
            checked(panel)
        row.scores[4, 0] = 0.
        self.assertGreater(row.scores[4, 1], 0.)
        checked(panel)

    def test_exact_thresholds(self):
        ref = dict(ndcg10=dict(mean=.001, interval=[-.002, .004]),
                   recall100=dict(mean=0., interval=[-.002, .002]))
        diff = {'protected:both-frozen': ref,
                'protected:both-blind': {'ndcg10': dict(interval=[1e-12, .001])}}
        self.assertTrue(decision(diff, diff, diff)['scale_screen'])
        diff['protected:both-blind']['ndcg10']['interval'][0] = 0.
        self.assertFalse(decision(diff, diff, diff)['scale_screen'])

    def test_reject_changes(self):
        for mutation in ('missing', 'order', 'work', 'support', 'outcome', 'denominator'):
            ledgers = make(np.arange(11))
            one = ledgers.ledgers['31019-1-both']
            if mutation == 'missing':
                del ledgers.ledgers['dense_bm25']
            if mutation == 'order':
                one.topics[:] = one.topics[::-1]
            if mutation == 'work':
                one.visits[0] += [-1, 1]
            if mutation == 'support':
                one.eligible[-1] -= 1
            if mutation == 'outcome':
                one.scores[0, 1] = np.nan
            if mutation == 'denominator':
                one.no_gain[1] = True
            with self.assertRaises(ValueError):
                checked(ledgers)

    def test_reject_overlap(self):
        depth, general, fit = fixture()
        general.roots[0] = depth.roots[-1]
        with self.assertRaisesRegex(ValueError, 'Role overlap'):
            screen(depth, general, fit)
        depth, general, fit = fixture()
        fit[-1] = general.roots[0]
        with self.assertRaisesRegex(ValueError, 'Role overlap'):
            screen(depth, general, fit)
