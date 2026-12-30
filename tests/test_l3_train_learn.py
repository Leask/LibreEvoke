"""Loss, schedule, and fixed-support invariants on generated inputs."""

from unittest import TestCase

import torch

from l3_train_eval import credit, evaluate
from l3_train_learn import Inputs, calibration, fit, score, spectral_step


def fixture():
    def unit(x):
        return torch.nn.functional.normalize(x, dim=-1)

    def random(*shape):
        return torch.rand(*shape, generator=g, dtype=torch.double)

    g = torch.Generator().manual_seed(1901)
    return Inputs(unit(random(256, 4, 3)), unit(random(256, 4, 3)), random(256, 4),
                  random(256, 5, 4), random(256, 5))


class Learning(TestCase):
    def test_one_reproducible_arm_and_schedule(self):
        data = fixture()
        signs = torch.ones((256, 2), dtype=torch.long)
        scale = calibration(data)
        first, trace, order = fit(data, signs, 'observed', scale, 11, True)
        other, repeated, replay = fit(data, signs, 'observed', scale, 11, True)
        self.assertEqual(len(trace), 9)
        self.assertEqual(trace, repeated)
        self.assertEqual(order, replay)
        self.assertTrue(torch.equal(first, other))
        self.assertGreater(float(first.abs().sum()), 0.)
        noise, _, schedule = fit(data, -signs, 'observed', scale, 11, False)
        self.assertEqual(order, schedule)
        self.assertFalse(torch.equal(first, noise))
        stats, _ = evaluate(data, first, scale, signs)
        self.assertGreater(stats['drift_rms'], 0.)

    def test_radius_mass_and_document_bound(self):
        data = fixture()
        z = torch.diag(torch.tensor([1., -.22, 3.], dtype=torch.double))
        spectral_step(z)
        torch.testing.assert_close(z.diag(), torch.tensor([.25, -.22, .25], dtype=z.dtype))
        scale = calibration(data)
        after, risk, w = score(data, z, scale)
        before = score(data, z * 0., scale)[0]
        bound = data.hits.norm(dim=-1) * (risk.sqrt() * data.weights.norm(dim=-1))[:, None]
        self.assertTrue(((before - after).abs() * scale.temperature <= bound + 1e-12).all())
        torch.testing.assert_close(w.sum(1), data.weights.sum(1))
        with self.assertRaises(ValueError):
            calibration(data._replace(lexical=data.lexical * 0.))

    def test_strict_order_and_ties(self):
        x = torch.tensor([[2., 2., 1., 3., 1.], [2., 1., 0., 3., 2.]])
        y = torch.tensor([[1, -1], [-1, 1]])
        fine, coarse = credit(x, y)
        self.assertEqual(fine.tolist(), [[.5, 1., 1., 1.], [0., 0., 0., 0.]])
        self.assertEqual(coarse.tolist(), [[1., 1., .5, 1.], [.5, 0., 0., 1.]])
        with self.assertRaises(ValueError):
            credit(x, y * 0)
