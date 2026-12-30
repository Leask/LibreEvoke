"""The training roster is sparse in original row space."""

import unittest

import numpy as np

from l2_assignment_fit import measure


class TestFit(unittest.TestCase):
    def test_prefix_and_gather(self):
        rows = [(i, 3 * i, 3 * i + 2) for i in range(199)]
        grade = np.tile([3, 0, 0], 199)
        z = np.tile([0., 1.], 199)
        result = measure(rows, grade, {'zero': z, 'flip': -z})
        self.assertAlmostEqual(result['flip']['panel']['ndcg'], 1.)
        self.assertAlmostEqual(result['flip']['signal']['head'], 0.)
        self.assertAlmostEqual(result['flip']['prefix'][0], result['zero']['signal']['regret'])
        self.assertTrue(np.allclose(result['flip']['prefix'][1:], 0.))


if __name__ == '__main__':
    unittest.main()
