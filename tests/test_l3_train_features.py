"""Fixed-support data and replay invariants without a GPU or real examples."""

from unittest import TestCase

import numpy as np
import torch

from l3_train_features import features, join


class Cases(TestCase):
    def test_sparse_replay(self):
        rng = np.random.default_rng(21)
        q = np.tile(np.arange(64, dtype=np.int32), (4, 1))
        d = np.arange(4 * 5 * 192, dtype=np.int32).reshape(4, 5, 192)
        d[2, 3] = d[0, 0] + 11
        qw = rng.random(q.shape).astype('f2').astype('f4')
        dw = rng.random(d.shape).astype('f2').astype('f4')
        x = join(q, qw, d, dw)
        np.testing.assert_array_equal(x[2, 3, 11:], dw[2, 3, :53])
        np.testing.assert_array_equal(x[2, 3, :11], 0.)
        np.testing.assert_array_equal(x[3], 0.)
        np.testing.assert_array_equal(x[0, 0], dw[0, 0, :64])
        d[3, 4, 0] = d[3, 4, 1]
        with self.assertRaises(ValueError):
            join(q, qw, d, dw)

    def test_ignore_unused_slots(self):
        k = torch.tensor([0, 1, 3])
        w = torch.tensor([1., 0., 2.])
        h = torch.eye(2)
        z = torch.tensor([[2., 4., 1., 0.], [2., 4., 0., 1.]])
        y = torch.tensor([[0., 1.], [1., 0.], [0., 1.], [1., 0.]])
        feat, ties = features(k, w, h, z, y)
        self.assertEqual(ties, 1)
        torch.testing.assert_close(feat[:, 1], torch.zeros((2, 2)))
        torch.testing.assert_close(feat[0, [0, 2]], h)
        torch.testing.assert_close(feat[1, [0, 2]], y[[0, 3]])
        with self.assertRaises(ValueError):
            features(k, w * 0, h, z, y)
