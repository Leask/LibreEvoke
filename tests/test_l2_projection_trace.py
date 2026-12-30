"""Deterministic raw maxima and pooling witnesses."""

import unittest

import torch

from l2_projection_trace import select


class TraceTest(unittest.TestCase):
    def test_ties_and_mean(self):
        h = torch.diag(torch.tensor([3., 2., 4.]))
        s = torch.tensor([[0., 1., 2.], [1., 0., 2.], [-1., 2., 0.]])
        token, mean, pos, ties = select(h, s, torch.tensor([2, 1]))
        torch.testing.assert_close(token, torch.eye(3)[[0, 2]])
        torch.testing.assert_close(mean, torch.full((3,), 1. / 3.))
        self.assertEqual(pos.tolist(), [0, 2])
        self.assertEqual(ties, 1)

    def test_direction_magnitude(self):
        h = torch.tensor([[8., 0.], [2., 2.]])
        z = torch.tensor([[1.], [2.]])
        token, _, _, _ = select(h, z, torch.tensor([0]))
        torch.testing.assert_close(token, torch.ones((1, 2)) / 2. ** .5)


if __name__ == '__main__':
    unittest.main()
