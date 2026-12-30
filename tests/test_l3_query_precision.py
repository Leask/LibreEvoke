"""Independent rational expansion and the TRAIN bootstrap tie regression."""

from fractions import Fraction
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

from l3_query_precision import exact, precise_screen
from l3_train_pairs import SEEDS, bootstrap
from l3_train_resolution import DEPTH, SWAPS, sign_lower, swap
from test_l3_train_pairs import fixture


def witness():
    depth, general, fit = fixture()
    pair = swap(*SWAPS['coarse_entry'])
    u = np.random.default_rng(31601).random((938, DEPTH))[-1]
    signs = np.where(u < .125, 1, np.where(u < .25, -1, 0))
    for seed in SEEDS:
        for arm, direction in (('both', 1), ('blind', -1)):
            ledger = depth.ledgers[f'{seed}-1-{arm}']
            ledger.scores[:, 0] = np.where(signs == direction, pair['after'], pair['before'])
    report = precise_screen(depth, general, fit)
    raw = report['legacy_fp64_audit']
    key = 'protected:both-blind'
    draw = np.random.default_rng(34021).integers(DEPTH, size=(4096, DEPTH), dtype=np.int32)
    sums = signs[draw].sum(1)
    return dict(panel=937, null=True, up=int((signs > 0).sum()), down=int((signs < 0).sum()),
                units_times_40=int(sign_lower(sums)), zero_draws=int((sums == 0).sum()),
                legacy=raw['depth'][key + '/ndcg10'], old_checks=raw['checks'],
                new_checks=report['checks'], exact=report['depth']['differences'][key]['ndcg10'],
                scale=report['scale_screen'], draws=report['depth']['draws'])


class Precision(TestCase):
    def test_full_screen_tied_lower(self):
        out = witness()
        self.assertEqual(out['units_times_40'], 0)
        self.assertGreater(out['exact']['mean'], 0)
        self.assertEqual(out['exact']['interval'][0], 0)
        self.assertFalse(out['new_checks']['disclosure'])
        self.assertFalse(out['scale'])
        self.assertTrue(all(v for k, v in out['new_checks'].items() if k != 'disclosure'))
        # Historical FP64 signs can differ across BLAS implementations.

    def test_retention_tracks_both_origins_of_regression(self):
        depth, general, fit = fixture()
        for s in SEEDS:
            depth.ledgers[f'{s}-1-both'].scores[:, 0] += .01
            general.ledgers[f'{s}-1-both'].scores[:233, 0] -= .01
            general.ledgers[f'{s}-1-both'].scores[:233, 1] += .03
            general.ledgers[f'{s}-1-both'].scores[233:, 1] -= .003
        report = precise_screen(depth, general, fit)
        key = 'protected:both-frozen'
        full = report['general']['differences'][key]
        subset = report['without_largest']['differences'][key]
        self.assertTrue(report['checks']['disclosure'])
        self.assertFalse(report['checks']['retention'])
        for name in ('ndcg10', 'recall100'):
            self.assertGreater(full[name]['mean'], -.002)
            self.assertLess(full[name]['interval'][0], -.002)
        self.assertEqual(subset['ndcg10']['interval'], [0., 0.])
        self.assertAlmostEqual(full['recall100']['interval'][0], -.003)
        self.assertEqual(full['recall100']['interval'][0], subset['recall100']['mean'])

    def test_integer_lift_against_explicit_fractions(self):
        roots = np.array([11, 1, 11, 20, 11, 30, 30])
        rng = np.random.default_rng(34027)
        x = rng.random((len(roots), 6))
        x[:, 3:] *= -1
        x[0, 1] = np.nextafter(0., 1.)
        cols = dict(regular=x, reverse=-x)
        for repeats in (40, 41, 303):
            result, pin = exact(roots, cols, 34027, repeats=repeats)
            labels = np.unique(roots)
            draw = np.random.default_rng(34027).integers(
                len(labels), size=(repeats, len(labels)), dtype=np.int32)
            self.assertEqual(pin, sha256(draw.astype('<i4').tobytes()).hexdigest())
            for name, values in cols.items():
                per = [sum(map(Fraction, row)) / 3 for row in values]
                expanded = []
                for sample in draw:
                    chosen = [v for k in sample for v, root in zip(per, roots, strict=True)
                              if root == labels[k]]
                    expanded.append(sum(chosen) / len(chosen))
                expanded.sort()
                bounds = []
                for q in (Fraction(1, 40), Fraction(39, 40)):
                    pos = q * (repeats - 1)
                    at, frac = int(pos), pos % 1
                    l, h = expanded[at:at + 2]
                    bounds.append(float(l + frac * (h - l)))
                self.assertEqual(result[name], dict(mean=float(sum(per) / len(per)),
                                                    interval=bounds))

    def test_cancellation_and_adjacent_positive(self):
        roots = np.array([3, 2, 7, 2, 7, 1])
        row = np.tile([1., 0., .2, -.2, -1., 0.], (len(roots), 1))
        tiny = row.copy()
        tiny[:, 2] = np.nextafter(.2, 1.)
        data, digest = exact(roots, dict(flat=row, tiny=tiny), 34023, repeats=129)
        self.assertEqual(data['flat']['interval'], [0., 0.])
        self.assertEqual(data['tiny']['interval'], [np.spacing(.2) / 3] * 2)
        self.assertEqual(digest, bootstrap(roots, tiny, 34023, repeats=129)[1])
        tiny[0, 2] = np.inf
        with self.assertRaisesRegex(ValueError, 'Signed gate inputs'):
            exact(roots, dict(bad=tiny), 34023)


if __name__ == '__main__':
    print(json.dumps(witness(), sort_keys=True, allow_nan=False))
