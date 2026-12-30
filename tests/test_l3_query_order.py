"""Generated scores only. Never load an external panel."""

from unittest import TestCase

import numpy as np

from l3_query_grading import Group
from l3_query_order import order, supplement, topic
from l3_rank_trace import ABSENT, CENSORED, Item
from l3_train_pairs import SEEDS, bootstrap
from test_l3_query_grading import DEPTH, expected, synthetic_run
from test_l3_rank_trace import simple


def run(before, after, grades, *, noise=None, dense=None):
    ids = list(range(len(grades)))
    base = simple(before, ids, grades)
    change = simple(after, ids, grades)
    control = base if noise is None else simple(noise, ids, grades)
    teacher = simple(before if dense is None else dense, ids, grades, signed=True)
    left = {'frozen': base}
    for s in SEEDS:
        for a, r in [('blind', base), ('both', change), ('noise', control)]:
            left[f'{s}-1-{a}'] = r
    return left, {'dense': teacher}, (ids, grades)


class FineOrder(TestCase):
    def test_below_both_cutoffs(self):
        tail = [3.] * 1100
        left, right, truth = run([1., 2.] + tail, [2., 1.] + tail, [3, 2])
        for row in left.values():
            self.assertEqual(row['trace'][0].counts[2:], CENSORED)
            self.assertEqual((row['ndcg10'], row['recall100']), (0., 0.))
        _, _, data = topic(left, right, truth)
        np.testing.assert_array_equal(data[:, 0], [[1, 1, 1, 0]] * 3)

    def test_top_ten_gain_without_fine_order(self):
        left, right, labels = run([2., 3., 1.], [3., 2., 1.], [3, 0, 2])
        self.assertGreater(left[f'{SEEDS[0]}-1-both']['ndcg10'], left['frozen']['ndcg10'])
        self.assertFalse(topic(left, right, labels)[2].any())

    def test_cancellation_before_averaging(self):
        left, right, labels = run([1., 3., 2.], [3., 1., 2.], [3, 3, 2])
        _, _, values = topic(left, right, labels)
        np.testing.assert_array_equal(values[:, 0], [[0, 1, .5, .5]] * 3)
        left, right, labels = run([1., 2.], [2., 1.], [3, 2])
        a, b, c = [f'{SEEDS[i]}-1-both' for i in range(3)]
        left[f'{SEEDS[1]}-1-blind'], left[b] = left[a], left['frozen']
        left[c] = left['frozen']
        data = topic(left, right, labels)[2]
        np.testing.assert_allclose(data[:, 0].mean(0), [0, 2 / 3, 1 / 3, 1 / 3])

    def test_direct_score_oracle(self):
        rng = np.random.default_rng(34041)
        grades = [3, 2, 1, 3, 0, 2, 3, 2]
        pairs = [(i, j) for i, g in enumerate(grades) for j, h in enumerate(grades)
                 if (g, h) == (3, 2)]
        for _ in range(48):
            scores = rng.integers(1, 5, size=(4, 8))
            scores[:3, rng.random(8) < .35] = 0
            scores[3] -= 3
            total, count, values = topic(*run(scores[0], scores[1], grades,
                                              noise=scores[2], dense=scores[3]))
            selected = [(i, j) for i, j in pairs if scores[0, i] and scores[0, j]]
            self.assertEqual((total, count), (len(pairs), len(selected)))
            for k, (a, b) in enumerate(((0, 1), (0, 2), (2, 1), (1, 3))):
                def credit(x):
                    return [np.sign(x[i] - x[j]) / 2 for i, j in selected]

                d = np.subtract(credit(scores[b]), credit(scores[a]))
                ref = np.array([sum(d), sum(abs(d)), sum(d[d > 0]), -sum(d[d < 0])])
                np.testing.assert_allclose(values[0, k], ref / len(pairs))
        total, live, data = topic(*run([0., 1.], [0., 2.], [3, 2]))
        self.assertEqual((total, live, data.any()), (1, 0, False))

    def test_invalid_even_if_censored(self):
        truth = [(1, 3), (2, 2)]
        one = Item(1, 3, (0, 0, *CENSORED))
        for counts in [(0, 0, *CENSORED), (2, 0, *CENSORED), (1, 1, *CENSORED)]:
            with self.assertRaises(ValueError):
                order([one, Item(2, 2, counts)], truth)
        with self.assertRaisesRegex(ValueError, 'identity'):
            order([one, Item(1, 2, ABSENT)], truth)
        with self.assertRaisesRegex(ValueError, 'support'):
            topic(*run([1., 0.], [0., 1.], [3, 2]))

    def test_depth_draw_binding(self):
        group = Group('depth', 'synthetic', 'order', DEPTH, DEPTH, tuple(map(expected, DEPTH)))
        runs = synthetic_run(group)
        n = len(DEPTH)
        _, draws = bootstrap(np.asarray(DEPTH), np.zeros((n, 1)), 34021)
        primary = dict(topics=n, seed=34021, draws=draws)
        result = supplement(group, runs, primary, lambda: None)
        self.assertEqual(result['pairs'], 9 * n)
        self.assertEqual(result['unavailable'], 0)
        self.assertEqual(result['contrasts']['both-blind']['moved']['mean'], 0)
        with self.assertRaisesRegex(ValueError, 'Depth only'):
            supplement(group._replace(role='general'), runs, primary, lambda: None)
        with self.assertRaisesRegex(ValueError, 'Root draw'):
            supplement(group, runs, dict(primary, draws='wrong'), lambda: None)
        with self.assertRaisesRegex(ValueError, 'Topic order'):
            supplement(group, (runs[0][::-1], runs[1]), primary, lambda: None)


def rehearsal():
    """Run the existing generated 47-arm round trip, preserving its parity assertion."""
    from unittest.mock import patch

    import test_l3_query_ledgers as old
    from l3_query_order import reduce_with_order
    from l3_supply import require

    evidence = {}

    def augmented(*args):
        result, extra = reduce_with_order(*args)
        diff = result['depth']['differences']['protected:both-blind']['ndcg10']
        moved = extra['contrasts']['both-blind']['moved']
        require(diff['mean'] > 0 and moved['mean'] == 0 and not evidence,
                'Expected a 3-over-0 gain only')
        evidence.update(order=extra, primary_contrast=diff)
        return result

    with patch.object(old.reader, 'reduce_ledgers', augmented):
        run = old.rehearsal(False)
    require(evidence and run['peak_bytes'] < 3 * 2 ** 30, 'Synthetic run')
    return dict(run, primary_unchanged=True, **evidence)


if __name__ == '__main__':
    import json

    print(json.dumps(rehearsal(), allow_nan=False, sort_keys=True))
