"""No real queries. Full-sort and independent clustered arithmetic."""

import json
import unittest

import numpy as np

from l3_admission import BINS, FIELDS, partition, read, replay, summarize
from l3_judgment_gap import PAIRS
from test_l3_judgment_gap import fixture


def sorted_credits(scores, pos, sparse):
    # Explicit rank spans rather than partitioning for the cutoff.
    ranked = np.sort(scores[scores > 0.] if sparse else scores)[::-1]
    discounts = 1. / np.log2(np.arange(2, 12))
    credit = np.zeros((2, len(pos)))
    for j, p in enumerate(pos):
        ranks = np.flatnonzero(ranked == scores[p])
        if ranks.size:
            credit[0, j] = discounts[ranks[ranks < 10]].sum() / ranks.size / discounts[:len(pos)].sum()
            credit[1, j] = (ranks < 100).mean() / len(pos)
    return credit


def table(teacher, student, pos):
    d, s = sorted_credits(teacher, pos, False), sorted_credits(student, pos, True)
    a = np.stack([d.sum(1), s.sum(1)])
    return read(teacher, student, pos, d - s, a), a


def placed(ranks):
    out = np.arange(140., 0., -1)
    for j, rank in reversed(list(enumerate(ranks))):
        out[j], out[rank - 1] = out[rank - 1], out[j]
    return out


def reference(totals, groups, draws):
    boot = [np.vstack([totals[groups == k] for k in chosen]).mean(0) for chosen in draws]
    return {key: dict(mean=float(col.mean()), ci=np.quantile(np.array(boot)[:, j], [.025, .975]))
            for j, (key, col) in enumerate(zip(FIELDS, totals.T, strict=True))}


def ledger():
    prepared = fixture()
    q, token, post, truth, cos, slots, _, _, _, visits, scale, groups, draws = prepared
    records, stats = [], {}
    for i, (ids, grades, _) in enumerate(truth):
        pos = ids[grades == 3]
        lexical = (q[i, 64:] @ post[64:]).toarray()[0]
        semantic = (token[i, :64] @ post[:64]).toarray()[0]
        support = (semantic[pos] > 0).astype(int) + 2 * (lexical[pos] > 0)
        rec = dict(topic=i, group=int(groups[i]), visits=visits[i], support=support.tolist(),
                   positives=pos.tolist())
        rec.update({'10': {}, '100': {}})
        for (_, b), query in zip(PAIRS, (token, q), strict=True):
            dense = cos[i, slots] + (scale * lexical if b == 'Hybrid' else 0.)
            student = (query[i] @ post).toarray()[0]
            diff = sorted_credits(dense, pos, False) - sorted_credits(student, pos, True)
            for k, change in zip(('10', '100'), diff, strict=True):
                rec[k][b] = {'change': change.tolist()}
        records.append(rec)
    for _, b in PAIRS:
        rows = [np.array(r['10'][b]['change']) for r in records]
        totals = np.array([[v.clip(min=0).sum(), v.clip(max=0).sum(), v.sum()] for v in rows])
        stats[b + '10'] = reference(totals, groups, draws)
    return prepared, records, stats


class Admission(unittest.TestCase):
    def test_same_aggregate_opposite_targets(self):
        s = placed([11, 12, 101])
        pos = np.arange(3)
        first, a = table(placed([1, 101, 20]), s, pos)
        second, b = table(placed([20, 101, 1]), s, pos)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0, 1], a[1, 1])
        np.testing.assert_allclose(first[0], [a[0, 0], 0., 0., 0.])
        np.testing.assert_allclose(second[0], [0., 0., a[0, 0], 0.])

    def test_large_tie_can_span_both_cutoffs(self):
        s = np.ones(297265)
        pos = np.array([0])
        d = -np.ones_like(s) * 2
        d[0] = -1
        result, _ = table(d, s, pos)
        self.assertGreater(result[0, 1], .9999)
        result, _ = table(-d, s, pos)
        self.assertLess(result[1, 1], 0.)
        self.assertEqual(np.count_nonzero(result[1]), 1)

    def test_boundary_edges_and_zeros(self):
        pos = np.array([0])
        dense = placed([1])
        for n, bucket in [(99, 0), (100, 0), (101, 1)]:
            s = np.zeros(140)
            s[:n] = 1.
            result, _ = table(dense, s, pos)
            self.assertEqual(result[0].argmax(), bucket)
        result, _ = table(dense, np.zeros(140), pos)
        self.assertEqual(result[0].tolist(), [0., 0., 0., 1.])
        outside, _ = table(dense, placed([101]), pos)
        self.assertEqual(outside[0].tolist(), [0., 0., 1., 0.])

    def test_paired_ambiguity_and_empty_resamples(self):
        groups = np.array([0, 0, 1, 2])
        draws = np.array([[0, 1, 2], [1, 0, 0], [2, 2, 2]])
        rows = []
        for gross in ([.4, .2, .1, .1], [.1, 0, 0, 0], [0, .2, 0, 0], [0.] * 4):
            rows.append(partition(np.array(gross), np.array([1., .4, 0., 0.]), np.array([2., 1., 1., 0.])))
        totals = np.stack(rows).sum(axis=2)
        out = summarize(rows, groups, draws, reference(totals, groups, draws))
        cell = out['admission_minus_outside']
        self.assertEqual((out['draws'], out['excluded']), (2, 1))
        np.testing.assert_allclose(cell['lower_center_upper'], np.array([-.1, .3, .7]) / 1.1)
        self.assertAlmostEqual(cell['ambiguity_span'][0], np.quantile([-.1 / 1.1, 0.], .025))
        self.assertAlmostEqual(cell['ambiguity_span'][1], np.quantile([.7 / 1.1, .6], .975))
        empty = summarize([rows[-1]] * 4, groups, draws, reference(totals * 0., groups, draws))
        self.assertEqual(empty['excluded'], 3)
        self.assertTrue(all(v is None for v in empty['admission_minus_outside'].values()))

    def test_impossible_credit(self):
        for delta, member, score in [(-1., 0., 1.), (0., .1, 0.), (0., 1.1, 2.)]:
            with self.assertRaises(ValueError):
                partition(*(np.array([x]) for x in (delta, member, score)))

    def test_both_pairs_with_aliased_teacher_slots(self):
        inputs, records, stats = ledger()
        out = replay(inputs, records, stats)
        self.assertEqual(len(out), 2)
        json.dumps(out, allow_nan=False)
        for a, b in PAIRS:
            bins = out[f'{a}_minus_{b}']['categories']
            self.assertEqual(tuple(bins), BINS)
            for key, field in zip(('mean', 'damage_mean', 'net_mean'), FIELDS, strict=True):
                self.assertAlmostEqual(sum(x[key] for x in bins.values()), stats[b + '10'][field]['mean'])

    def test_corruption_cannot_cancel(self):
        for k in ('10', '100'):
            inputs, records, stats = ledger()
            changes = records[0][k]['Hybrid']['change']
            changes[0] += .01
            changes[1] -= .01
            with self.assertRaises(AssertionError):
                replay(inputs, records, stats)
        inputs, records, stats = ledger()
        stats['Token10']['damage']['ci'][0] -= .01
        with self.assertRaises(AssertionError):
            replay(inputs, records, stats)

    def test_identity(self):
        for field in ('positives', 'group', 'support', 'visits'):
            inputs, records, stats = ledger()
            r = records[0]
            if field == 'positives':
                r[field].reverse()
            elif field == 'support':
                r[field][0] ^= 1
            else:
                r[field] += 1
            with self.assertRaises(ValueError):
                replay(inputs, records, stats)
