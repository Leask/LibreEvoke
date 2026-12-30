"""Do not promote teachers from coverage or offset-only signals."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse

from l2_teacher_dense import aligned, collect
from l2_teacher_gain import ARMS, channels, gates, judge, ndcg
from l2_teacher_judge import subset
from l2_teacher_panel import reassigned


class TeacherGainTest(unittest.TestCase):
    def test_swap(self):
        q = ['ABC', 'abc', 'other', 'xyz']
        pages = [{0}, {1}, {0, 2}, {4}]
        swap, cost = reassigned(q, pages)
        self.assertEqual(swap.tolist(), [3, 2, 1, 0])
        self.assertEqual(cost.sum(), 4)
        with self.assertRaises(ValueError):
            reassigned(q, [{1}] * len(q))

    def test_matched_cosines(self):
        rows = dict(owner=np.array([0, 1, 1]), take=np.array([1, 1, 0]), swap=np.array([1, 0]))
        s = aligned(np.eye(2), np.eye(2), rows)
        np.testing.assert_array_equal(s, [[0., 1.], [1., 0.], [0., 1.]])

    def test_dense_order(self):
        def model(text, _):
            x = np.zeros((len(text), 4096), 'f4')
            x[np.arange(len(text)), list(map(int, text))] = 1.
            return x

        texts = [str(i) for i in reversed(range(260))]
        with tempfile.TemporaryDirectory() as root:
            x, _ = collect(model, texts, 'query', Path(root), {})
        np.testing.assert_array_equal(x.argmax(1), list(reversed(range(260))))

    def test_student_subset(self):
        x = sparse.csr_matrix(np.arange(90).reshape(30, 3))
        with tempfile.TemporaryDirectory() as root:
            for i in range(0, 30, 6):
                sparse.save_npz(Path(root) / f'document-{i:06d}.npz', x[i:i + 6])
            ids = np.array([18, 0, 16, 14, 29])
            self.assertEqual((subset(Path(root), 'document', ids) != x[ids]).nnz, 0)
            with self.assertRaises(ValueError):
                subset(Path(root), 'document', np.array([32]))

    def test_negative_scores_and_boundary(self):
        x = -np.ones((13, 2))
        x[:3, 0] = -2.
        result = ndcg(x, np.array([0]))
        self.assertEqual(result[0], 0.)
        self.assertAlmostEqual(result[1], (1. / np.log2(2. + np.arange(10))).sum() / 13.)
        self.assertTrue(np.all(channels(np.ones((3, 5))) == 0.))

    def test_macro_gross_damage_and_repair(self):
        raw = np.array([[0., 1., 1., 0., 0.], [1., 0., 0., 1., 1.],
                        [1., 0., 1., 0., 1.], [0., 1., 0., 1., 0.], [0., 1., 0., 1., 0.]])
        rows = dict(owner=np.array([0, 0, 1, 1, 1]), groups=np.array([0, 1]),
                    grade=np.array([1, 0, 1, 0, 0]), outside=np.array([False, True, False, True, True]))
        report, values, gross = judge(raw, rows)
        self.assertEqual(report['counts']['pairs'], 3)
        self.assertEqual(report['arms']['Hybrid']['accuracy'], .5)
        np.testing.assert_allclose(values[:, ARMS.index('HD'), 0], .5)
        self.assertAlmostEqual(gross[0, 0, 0], .5)
        self.assertAlmostEqual(gross[1, 0, 1], .5)
        self.assertFalse(report['summary']['dense'])

    def test_controls_required(self):
        item = dict(accuracy=dict(mean=.01, ci=[.001, .02]), ndcg=dict(mean=0.), outside=dict(mean=0.))
        d = dict(HD=dict(Hybrid=item, HD0=item), HDC=dict(Hybrid=item, HD=item, HDC0=item))
        self.assertTrue(gates(d, 1)['cross'])
        self.assertFalse(gates(d, 0)['cross'])
        d['HDC']['HDC0'] = dict(item, accuracy=dict(mean=.02, ci=[-.01, .04]))
        self.assertFalse(gates(d, 1)['cross'])
