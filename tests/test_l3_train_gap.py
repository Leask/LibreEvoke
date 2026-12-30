"""Check the fixed-objective certificates, without loading any examples."""

import math
from unittest import TestCase

import numpy as np
from scipy.optimize import minimize_scalar

from l3_train_gap import CAP, bracket, chord, risk


class Gap(TestCase):
    def test_direction_not_just_radius(self):
        g = np.diag([3., -2., 0.])
        answer = -np.diag([CAP, -CAP, 0.])
        for start, regret in [(answer, 0.), (-answer, 2.5)]:
            result = bracket(start, lambda w: (float(np.sum(w * g)), g))
            self.assertAlmostEqual(result['lower'], regret, places=9)
            self.assertAlmostEqual(result['upper'], regret, places=9)

    def test_quadratic(self):
        rng = np.random.default_rng(31201)
        for shape in [(1, 1), (5, 7), (8, 3)]:
            for _ in range(12):
                w = rng.normal(size=shape)
                w *= CAP / np.linalg.norm(w, 2)
                target = rng.normal(size=shape) * rng.uniform(0., .3)

                def cost(x):
                    return .5 * float(np.square(x - target).sum()), x - target

                optimum = .5 * np.square(np.maximum(0., np.linalg.svd(
                    target, compute_uv=False) - CAP)).sum()
                evidence = bracket(w, cost)
                exact = evidence['start'] - optimum
                self.assertLessEqual(evidence['lower'], exact + 1.e-10)
                self.assertGreaterEqual(evidence['upper'], exact - 1.e-10)

    def test_protection(self):
        row = dict(end=2., drift_rms=.5, protect=True)
        self.assertEqual(risk(row, True), 2.)
        self.assertEqual(risk(row, False), 1.875)
        self.assertEqual(chord((2., .5), (2., .5)), 2.)
        self.assertEqual(chord((2., .5), (2., 0.)), 1.96875)
        self.assertEqual(chord((2., .5), (1., 0.)), 1.)

    def test_chord(self):
        rng = np.random.default_rng(31202)
        for _ in range(50):
            a, b = rng.random(2)
            u, v = rng.normal(size=(2, 7))
            bound = chord((a, np.linalg.norm(u)), (b, np.linalg.norm(v)))
            step = np.linspace(0., 1., 10001)
            actual = (a + (b - a) * step
                      - .5 * step * (1. - step) * np.sum((u - v) ** 2))
            self.assertLessEqual(actual.min(), bound + 1.e-7)

    def test_stored_history(self):
        from base64 import b64encode
        from hashlib import sha256
        import json
        from unittest.mock import patch

        from l3_train_gap import LEARNED, history, inspect

        epochs, files, fits = {}, {}, {}
        for key in LEARNED:
            seed, guard, arm = key.split('-')
            protect = bool(int(guard))
            rms, base = (.125, 1.) if protect else (.25, 1.01)
            end = base + .5 * protect * rms ** 2
            record = dict(start=2., end=end, norm=CAP, arm=arm, protect=protect,
                          true_loss=base, drift_rms=rms, seed=int(seed),
                          fine=dict(rate=.5), coarse=dict(rate=.5 + int(protect) / 2048))
            seq = [[2., 0.]] + [[end, CAP]] * 8
            raw = json.dumps(seq).encode()
            epochs[key + '.json'] = b64encode(raw)
            files[key + '.json'] = sha256(raw).hexdigest()
            fits[key] = record
        data = json.dumps(dict(result=dict(fits=fits, files=files))).encode()
        packet = dict(receipt=b64encode(data), epochs=epochs)
        with patch('l3_train_gap.unpack') as validate:
            result = inspect(*history(packet))
            validate.assert_called_once()
            self.assertEqual(result['summary']['0-both']['witnessed'], 3)
            self.assertEqual(result['summary']['1-both']['witnessed'], 0)
            self.assertAlmostEqual(result['heads']['31013-0-both']['floor'], .01)
            self.assertEqual(result['pairs']['31013-both']['coarse'], .5)
            self.assertEqual(result['pairs']['31013-both']['fine'], 0.)
            epochs[key + '.json'] = b64encode(b'{}')
            with self.assertRaisesRegex(ValueError, 'Trace digest'):
                history(packet)
            epochs.clear()
            with self.assertRaisesRegex(ValueError, 'Trace inventory'):
                history(packet)

    def test_tightening(self):
        def cost(w):
            return .5 * float(np.square(w).sum()), w

        result = bracket(np.array([[.125]]), cost)
        self.assertGreater(result['tangent'], result['upper'])
        self.assertAlmostEqual(result['lower'], .125 ** 2 / 2, places=9)
        self.assertLess(result['upper'] - result['lower'], 1.e-7)

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, 'Domain'):
            bracket(np.eye(2), None)
        with self.assertRaisesRegex(ValueError, 'Gradient'):
            bracket(np.zeros((2, 2)), lambda x: (0., x + np.nan))
        with self.assertRaisesRegex(ValueError, 'Convexity'):
            bracket(np.eye(2) / 8, lambda x: (-np.sum(x * x), -2 * x))


def torch_audit():
    """Optional original learner check, run separately in the pinned Torch environment."""
    import torch
    from l3_train_gap import fixed_objective
    from l3_train_learn import Inputs, Scale

    check = TestCase()
    rng = np.random.default_rng(31212)
    cases, derivative_error, max_width, previous = 0, 0., 0., 0.
    for field in ('coarse', 'observed', 'blind', 'matched'):
        for mask in ((1, -1), (1, 0), (0, 0)):
            for protect in (False, True):
                # Both keys respond to one scalar with opposite signs. After
                # centering the shift is exactly x^2 and the guard is x^2/2.
                hits = rng.random((4, 5, 2))
                lex = rng.normal(size=(4, 5))
                e = np.broadcast_to([[[1.], [-1.]]], (4, 2, 1))
                items = (np.ones_like(e), e, np.ones((4, 2)), hits, lex)
                data = Inputs(*(torch.tensor(x, dtype=torch.double) for x in items))
                fn = fixed_objective(data, torch.tensor([mask] * 4), field,
                                     Scale(.7, 1.), protect)
                start = rng.uniform(-CAP, CAP, size=(1, 1))
                result = bracket(start, fn)
                # Independent probability calculation: one directed
                # Plackett-Luce event, or the sum of both orders.
                def direct(x):
                    z = hits @ [1. + x, 1. - x] + .7 * lex
                    a = np.exp(z[:, :4] - z[:, 4:])
                    losses, weights = [], []
                    for s in (1, -1):
                        for t in (1, -1):
                            y = [s, -s, t, -t]
                            cell = np.zeros(len(a))
                            for i in range(4):
                                for j in range(i + 1, 4):
                                    u, v = a[:, i], a[:, j]
                                    p = u * v / (1. + u + v)
                                    left, right = p / (1. + v), p / (1. + u)
                                    win = left if y[i] > y[j] else right
                                    if field == 'coarse' or y[i] == y[j]:
                                        win = left + right
                                    cell -= np.log(win) / 6
                            count = int(s == mask[0]) + int(t == mask[1])
                            shown = int(mask[0] != 0) + int(mask[1] != 0)
                            weight = 1
                            if field == 'observed':
                                weight = int(count == shown)
                            elif field == 'matched' and shown:
                                weight = count
                            weights.append(weight)
                            losses.append(cell.mean())
                    return np.average(losses, weights=weights) + .5 * protect * x * x

                x = start.item()
                value, g = fn(start)
                check.assertAlmostEqual(value, direct(x), places=12)
                estimate = (direct(x + 1.e-5) - direct(x - 1.e-5)) / 2.e-5
                derivative_error = max(derivative_error, abs(estimate - g.item()))
                opt = minimize_scalar(direct, bounds=(-CAP, CAP), method='bounded',
                                      options={'xatol': 1.e-13})
                check.assertTrue(opt.success)
                minimum = min(opt.fun, direct(-CAP), direct(CAP))
                regret = result['start'] - minimum
                check.assertLessEqual(result['lower'], regret + 1.e-10)
                check.assertGreaterEqual(result['upper'], regret - 1.e-10)
                check.assertAlmostEqual(result['lower'], regret, places=9)
                max_width = max(max_width, result['upper'] - result['lower'])
                previous = max(previous, result['tangent'] - result['lower'])
                cases += 1
    check.assertTrue(math.isfinite(derivative_error) and derivative_error < 1.e-8)
    return dict(cases=cases, derivative_error=derivative_error, max_width=max_width,
                original_width=previous)


def scale_audit():
    """A cost and numerical check only. All labels and codes are artificial."""
    import time
    import torch
    from l3_train_gap import fixed_objective
    from l3_train_learn import Inputs, calibration

    rng = np.random.default_rng(31213)
    n, k, d = 256, 64, 128

    def units():
        z = rng.normal(size=(n, k, d))
        return z / np.linalg.norm(z, axis=-1, keepdims=True)

    hits = rng.random((n, 5, k)) * (rng.random((n, 5, k)) < .2)
    items = (units(), units(), rng.uniform(.1, 1., (n, k)), hits, rng.normal(size=(n, 5)))
    data = Inputs(*(torch.from_numpy(x) for x in items))
    signs = torch.from_numpy(rng.choice([-1, 1], size=(n, 2)))
    fn = fixed_objective(data, signs, 'observed', calibration(data), True)
    start = time.monotonic()
    result = bracket(CAP * np.eye(d), fn)
    return dict(seconds=time.monotonic() - start, result=result)


if __name__ == '__main__':
    import json
    print(json.dumps(dict(scalar=torch_audit(), scale=scale_audit()), sort_keys=True))
