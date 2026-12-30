"""Test source identity and chain-rule signs independent of GPU."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from l2_role import flip, Router, signs


class TestRole(unittest.TestCase):
    def test_plan(self):
        lengths = np.array([2, 3, 4, 2, 3, 2])
        rows = [(0, 0, 2), (2, 5, 9)]
        q, d = signs(lengths, rows, 3)
        self.assertEqual(q[1], 0)
        np.testing.assert_array_equal(d[2:5], 0)
        for v in (q[:3], q[3:], d[:9], d[9:]):
            self.assertLessEqual(abs(int(v.sum())), 1)
        np.testing.assert_array_equal(d, signs(lengths, rows, 3)[1])
        with self.assertRaises(ValueError):
            signs(lengths, rows * 2, 3)

    def test_gradient(self):
        z = torch.ones((2, 4), requires_grad=True)
        expected = torch.tensor([[1., 1., -1., -1.], [1., 1., 1., 1.]])
        y = flip(z, torch.tensor([-1, 1]))
        torch.testing.assert_close(y, expected)
        y.sum().backward()
        torch.testing.assert_close(z.grad, expected)

    def test_batch_tokens(self):
        model = SimpleNamespace(backbone=nn.Identity(), config=SimpleNamespace(skip_token_ids=[9]))
        blocks = [SimpleNamespace(down=nn.Identity()) for _ in range(2)]
        batch = SimpleNamespace(input_ids=torch.tensor([[5, 9, 6], [8, 4, 0]]),
                                attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]))
        router = Router(model, blocks)
        router.bind(batch, 'document', np.array([-1, 1]))
        for arm, expected in [('Role', [-1] * 4), ('Shared', [1] * 4), ('Control', [-1, -1, 1, 1])]:
            router.arm = arm
            router.begin(None, (), vars(batch))
            x = blocks[0].down(torch.ones((2, 3, 4)))
            self.assertEqual(x[:, 0, -1].tolist(), expected[::2])
            y = [blocks[1].down(torch.ones((n, 4))) for n in (3, 1)]
            self.assertEqual(torch.cat(y)[:, -1].tolist(), expected)
            router.finish()
        router.begin(None, (), vars(batch))
        x = blocks[0].down(torch.ones((5, 4)))
        self.assertEqual(x[:, -1].tolist(), [-1, -1, -1, 1, 1])
        with self.assertRaises(ValueError):
            router.finish()
        router.close()


if __name__ == '__main__':
    unittest.main()
