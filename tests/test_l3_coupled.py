"""Independent enumeration for the coupled compact-support probe."""

import itertools
import math
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != 'torch':
        raise
    raise unittest.SkipTest('research probe requires torch') from error

from l3_coupled import coupled, verify_gradient


def tiny(rows, offsets=(0., 0.)):
    return coupled(rows, offsets, query=(2, 5), document=(2, 5))


def witness():
    return torch.tensor([[2., 1., 0., 0., .9],
                         [0., 0., 2., 1., .8],
                         [0., 0., 2., 1., 0.]],
                        dtype=torch.double, requires_grad=True)


class Coupled(unittest.TestCase):
    def test_strict_interaction(self):
        x = witness()
        result = tiny(x)
        delta = result['delta']
        for name in ('query', 'documents', 'additive'):
            self.assertTrue((delta[name] == 0).all())
        self.assertAlmostEqual(float(delta['joint'][0].detach()),
                               .9 / 1.9 * .8 / 1.8
                               * (math.log1p(math.exp(-1)) - math.log(2)))
        hard, = torch.autograd.grad(result['direct'], x, retain_graph=True)
        self.assertTrue((hard[:, 4] == 0).all())
        grad, = torch.autograd.grad(delta['joint'].mean(), x)
        self.assertTrue((grad[:2, 4] < 0).all())
        self.assertEqual(grad[2, 4].item(), 0.)
        for row in range(2):
            dx = torch.zeros_like(x)
            dx[row, 4] = 1e-6
            hi, lo = [tiny(t.detach())['delta']['joint'].mean()
                      for t in (x + dx, x - dx)]
            self.assertAlmostEqual(grad[row, 4].item(), ((hi - lo) / 2e-6).item())

    def test_identity_requires_another_context(self):
        x = torch.tensor([[2., 1., 0., 0., .8, .8, 0.],
                          [0., 0., 2., 1., .7, .7, 0.],
                          [0., 0., 2., 1., .5, .5, 0.]], dtype=torch.double)
        x.requires_grad_()
        out = tiny(x)
        self.assertEqual(out['keys'][:2].tolist(), [4, 5])
        contrast = out['delta']['joint'] - out['delta']['additive']
        self.assertEqual(contrast[0].item(), contrast[1].item())
        grad, = torch.autograd.grad(contrast.sum(), x)
        torch.testing.assert_close(grad[:, 4], grad[:, 5], rtol=0, atol=0)

        # Same query, same compact documents, different reserve membership.
        other = x.detach().clone()
        other[1, 5] = other[2, 4] = 0.
        changed = tiny(other)
        self.assertTrue(torch.equal(out['compact'], changed['compact']))
        signal = changed['delta']['joint'] - changed['delta']['additive']
        self.assertLess(signal[0], 0.)
        self.assertGreater(signal[1], 0.)

    def test_three_coefficient_form(self):
        # Unequal donors, shared and exclusive keys, and an initial margin.
        x = torch.tensor([[3., 2., 0., 0., .9, .8, .6, .1],
                          [0., 1., 3., 0., .3, .2, 0., 0.],
                          [0., 0., 3., 2., 0., .9, .4, 0.]], dtype=torch.double)
        out = coupled(x, [-.125, 0.], query=(2, 6), document=(2, 6))
        self.assertEqual(out['keys'].tolist(), [4, 5, 6, 7])
        p, a, b = out['probability'].T
        # When query moves, preferred loses 2. When it also moves,
        # it loses another 2 in the additive control. Mixed terms are
        # 2*1*2 and 2*2*1. Verify against scalar losses without tensors.
        def coeff(hi, lo):
            before = .125 + 2 * hi
            after = before + 4 * lo - 4 * hi
            return math.log1p(math.exp(after)) - math.log1p(math.exp(before))

        prediction = p * (a * (1 - b) * coeff(1, 0) + b * (1 - a) * coeff(0, 1)
                          + a * b * coeff(1, 1))
        actual = out['delta']['joint'] - out['delta']['additive']
        torch.testing.assert_close(actual, prediction, rtol=1e-12, atol=1e-14)

    def test_noop_is_exact(self):
        for gap in (.125, -.125, .166, 1.5, -3.1):
            out = tiny(witness().detach(), (gap, 0.))
            for name in ('query', 'documents', 'additive'):
                self.assertFalse(out['delta'][name].any())
            self.assertFalse(out['delta']['joint'][1:].any())

    def test_same_donor_and_harm(self):
        x = torch.tensor([[3., 1., 0., 0., .9],
                          [0., 1., 2., 0., .5],
                          [0., 1., 3., 0., 0.]])
        result = tiny(x)
        arm = result['alternatives']
        self.assertEqual(arm['joint'][-1, 0, 0].item(), 1.)
        self.assertEqual(arm['additive'][-1, 0, 0].item(), -1.)
        rows = witness().detach()
        swapped = tiny(rows[[0, 2, 1]])
        self.assertGreater(swapped['delta']['joint'][0], 0.)
        original = tiny(rows)
        for name, arm in swapped['alternatives'].items():
            mirror = arm[[0, 2, 1, 3, 4, 6, 5, 7]].flip(-1)
            self.assertTrue(torch.equal(mirror, original['alternatives'][name]))

    def test_rounding_and_other_endpoint_collision(self):
        x = witness().detach()
        x[0, 4] = 1.0001
        x = x.half().float()
        self.assertEqual(tiny(x)['keys'][0].item(), 4)
        x[2, 4] = 1.5
        self.assertFalse(tiny(x)['allowed'].any())

    def test_document_donor_in_query_tail(self):
        x = witness()
        out = tiny(x)
        grad, upstream = torch.autograd.grad(
            out['delta']['joint'].mean(), (x, out['probability']))
        # Key 3 is the preferred document's donor and a padded query proposal.
        self.assertFalse(out['allowed'][out['keys'] == 3].any())
        self.assertGreater(grad[1, 3].item(), 0.)
        active, collisions = verify_gradient(x, out, [1, 3, 3], grad, upstream)
        self.assertEqual(collisions, 1)
        self.assertEqual(active[~out['allowed']].count_nonzero(), 0)
        grad[2, 4] = .001
        with self.assertRaises(AssertionError):
            verify_gradient(x, out, [1, 3, 3], grad, upstream)

    def test_empty(self):
        x = torch.zeros((3, 5), requires_grad=True)
        result = tiny(x)
        self.assertFalse(result['allowed'].any())
        value = result['delta']['joint'].sum()
        self.assertEqual(value.item(), 0.)
        value.backward()
        self.assertTrue((x.grad == 0).all())

    def test_reject_invalid(self):
        for bad in (float('nan'), -1., float('inf')):
            x = witness().detach()
            x[0, 4] = bad
            with self.assertRaises(ValueError):
                tiny(x)
        with self.assertRaises(ValueError):
            tiny(witness()[:, :4])
        with self.assertRaises(ValueError):
            tiny(witness(), (1., float('nan')))

    def test_brute_rewrite(self):
        rng = torch.Generator().manual_seed(3001)
        for _ in range(32):
            rows = torch.randint(0, 5, (3, 9), generator=rng).double()
            self.check_rows(rows, (2, 5, 5))
        self.check_rows(witness().detach(), (2, 2, 2))

    def check_rows(self, x, caps):
        bias = [-.125, .125]
        out = coupled(x, bias, query=(caps[0], 5), document=(caps[1], x.size(1)))
        order = [sorted(range(len(row)), key=lambda j: (-row[j], j))
                 for row in x.tolist()]
        base = torch.zeros_like(x)
        for i, cap in enumerate(caps):
            ids = order[i][:cap]
            base[i, ids] = x[i, ids]
        self.assertTrue(torch.equal(base, out['compact']))
        for k, key in enumerate(order[0][caps[0]:5]):
            self.assertEqual(key, out['keys'][k])
            ok = bool(x[0, key] > 0 and not base[1:, key].any())
            docs = [ok and bool(x[i, key] > 0) for i in (1, 2)]
            legal = [any(docs), *docs]
            self.assertEqual(legal, out['allowed'][k].tolist())
            total = dict.fromkeys(out['delta'], 0.)
            for j, bits in enumerate(itertools.product((0, 1), repeat=3)):
                z = base.clone()
                mass = 1.
                for i, (switch, allowed) in enumerate(zip(bits, legal, strict=True)):
                    donor = order[i][caps[i] - 1]
                    r = x[i, key].item()
                    p = r / (r + base[i, donor].item()) if allowed else 0.
                    mass *= p if switch else 1 - p
                    if switch and allowed:
                        z[i, key] = z[i, donor]
                        z[i, donor] = 0.
                self.assertTrue(torch.equal(z.sort().values, base.sort().values))
                self.assertAlmostEqual(out['mass'][j, k].item(), mass)
                initial = base[1:] @ base[0]
                q, d = base[1:] @ z[0], z[1:] @ base[0]
                pairs = dict(query=q, documents=d, joint=z[1:] @ z[0],
                             additive=q + d - initial)

                def loss(pair):
                    return math.log1p(math.exp(float(pair[1] - pair[0]) + .25))

                for name, pair in pairs.items():
                    actual = out['alternatives'][name][j, k]
                    self.assertEqual(actual.tolist(), [pair[i] + bias[i] for i in range(2)])
                    total[name] += mass * (loss(pair) - loss(initial))
            for name, value in total.items():
                self.assertAlmostEqual(out['delta'][name][k].item(), value, places=8)
