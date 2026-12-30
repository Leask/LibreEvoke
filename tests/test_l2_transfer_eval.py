import unittest

import numpy as np

from l2_transfer_eval import decide, targets


class Transfer(unittest.TestCase):
    def test_project(self):
        t = np.array([1., 2., 1., 0.])
        y = np.array([0, 0, 0, 1])
        a, b = targets(t, y, np.array([2, 2]))
        np.testing.assert_array_equal(a, t[:2])
        np.testing.assert_array_equal(b, [.5, .5])

    def test_no_teacher_only_pass(self):
        keys = ('zero', 'Shuffle', 'FreeGrade', 'Reverse', 'True')
        identity = {k: dict(mean=.01, ci=[.001, .02]) for k in keys}
        gaps = {k: {m: dict(mean=.002, ci=[.0002, .003])
                    for m in ('coverage', 'ndcg', 'strict')} for k in keys}
        work = {k: dict(mean=100, p95=150, count=1000) for k in keys}
        self.assertTrue(decide(gaps, identity, work)['advance'])
        gaps['zero']['ndcg']['ci'][0] = 0
        self.assertFalse(decide(gaps, identity, work)['advance'])
        gaps['zero']['ndcg']['ci'][0] = .0001
        work['True']['p95'] = 154
        self.assertFalse(decide(gaps, identity, work)['advance'])
