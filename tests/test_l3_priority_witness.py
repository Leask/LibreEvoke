"""Synthetic replay and order-identification checks. No real TRAIN reads."""

from unittest import TestCase

import numpy as np

from l3_priority_witness import exact_excess, verify_partition, witnessed_study
from l3_train_policy import SEEDS, partition, prepare
from l3_train_priority import audit_one, moves, replay
from test_l3_train_policy import fixture
from test_l3_train_priority import synthetic


def example():
    """Reverse two full donors with the same unit mass and fixed student."""
    w = np.full(64, 2.)
    w[[0, 30, 31]] = [1., 4., 1.]
    docs = np.zeros((1, 5, 64))
    docs[0, :4:2, 31] = 1.
    docs[0, 1:4:2, 0] = 1.
    lex = np.array([[1., 1.625, 1., 1.625, 0.]])
    data = prepare(w[None], None, None, docs, lex, np.ones((1, 2)))
    diff, gap = data.diff[0], data.gap[0] @ [1., 1.]
    a = np.arange(64)
    b = a.copy()
    b[0], b[31] = a[31], a[0]
    left, right = moves(w, a), moves(w, b)
    np.testing.assert_array_equal(left[0], right[0])
    first, base = audit_one(w, a, diff, gap)
    second, other = audit_one(w, b, diff, gap)
    np.testing.assert_array_equal(base, other)
    return dict(
        budget_mass=float(abs(left[0]).sum() / 2),
        fine_gap=float(gap[0]),
        max_gain=[float((x @ diff[0]).max()) for x in (left, right)],
        safe_swaps=[first['safe_swaps'], second['safe_swaps']],
        uncertain=[first['uncertain'], second['uncertain']],
    )


class PriorityWitnessTests(TestCase):
    def setUp(self):
        self.data = prepare(*fixture())
        self.previous = partition(self.data, SEEDS[0])[1]
        self.item = replay(self.data, SEEDS[0])

    def test_hidden_order(self):
        self.assertEqual(example(), dict(
            budget_mass=16., fine_gap=-.625, max_gain=[.75, .5],
            safe_swaps=[16, 0], uncertain=[0, 0],
        ))

    def test_original_hash(self):
        self.assertEqual(verify_partition(self.data, self.previous, self.item), 0)
        bad = dict(self.previous, decision_sha256='0' * 64)
        with self.assertRaises(ValueError):
            verify_partition(self.data, bad, self.item)

    def test_one_bit_drift_even_without_order_change(self):
        scores = self.item[0]
        scores[0, 0] = np.nextafter(scores[0, 0], np.inf)
        with self.assertRaises(ValueError):
            verify_partition(self.data, self.previous, self.item)

    def test_small_margin_counted_only_for_live_votes(self):
        self.data.gap[0, 0] = [1e-13, 0.]
        self.data.gap[0, 1] = [0., 0.]
        self.data.linear[0, 1] = 0.
        meta = partition(self.data, SEEDS[0])[1]
        self.assertEqual(verify_partition(self.data, meta, replay(self.data, SEEDS[0])), 3)

    def test_exact_zero_and_one_half_unit(self):
        rows = [dict(best_safe=0., uniform=x / 4032) for x in (1, 2, -3)]
        self.assertEqual(exact_excess(rows, 2016), 0)
        rows[2]['uniform'] -= 1 / 4032
        self.assertEqual(exact_excess(rows, 2016), 1)
        rows[2]['uniform'] += .01 / 4032
        with self.assertRaises(ValueError):
            exact_excess(rows, 2016)

    def test_shape_and_seed_order(self):
        with self.assertRaises(ValueError):
            witnessed_study(self.data, {})
        data, reference = synthetic()
        reference['partitions'].reverse()
        with self.assertRaises(ValueError):
            witnessed_study(data, reference)


if __name__ == '__main__':
    import json

    print(json.dumps(dict(
        synthetic=True, example=example(), check=witnessed_study(*synthetic()),
    ), allow_nan=False, sort_keys=True))
