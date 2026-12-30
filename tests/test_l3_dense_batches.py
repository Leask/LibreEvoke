"""Do not trade away a reference to make the encoder look faster."""

from hashlib import sha256
import unittest

import numpy as np

from l3_dense_batches import measure, paired, screen, windows
from l3_dense_inventory import BLOCK, samples


TOTAL = 2301297
STARTS = samples(TOTAL)


def texts(n):
    return [str(i) + ' ' * (i % 4) for i in range(n)]


def model(rows, role):
    if role != 'document':
        raise AssertionError(role)
    values = np.zeros((len(rows), 4096), dtype='f4')
    values[np.arange(len(rows)), list(map(int, rows))] = -1.
    return values


def panels():
    rows = []
    for i, start in enumerate(STARTS):
        a = dict(seconds=1., output='a')
        b = dict(seconds=.9, output='a')
        rows.append(dict(count=BLOCK, start=start, token_first=i % 2 == 1,
                         chars=a, tokens=b, difference=dict(changed=0)))
    return rows


class Batches(unittest.TestCase):
    def test_windows(self):
        steps = list(windows(TOTAL))
        self.assertEqual(steps[:3], [(0, 32), (32, 256), (256, 512)])
        self.assertEqual(steps[-1], (TOTAL - 369, TOTAL))
        self.assertEqual(sum(b - a for a, b in steps), TOTAL)
        self.assertTrue(all(b == c for (_, b), (c, _) in zip(steps, steps[1:])))
        self.assertTrue(all((a, a + BLOCK) in steps for a in STARTS))
        self.assertEqual(list(windows(512))[-1], (256, 512))

    def test_order_and_charge(self):
        events = []

        def encode(rows, role):
            events.append(tuple(rows))
            return model(rows, role)

        def predict(rows):
            events.append('lengths')
            return [int(t) % 2 + 1 for t in rows]

        def clock():
            events.append('timer')
            return len(events)

        data = texts(9)
        matrix, keys, order, seconds = measure(
            data, encode, lambda: events.append('sync'), predict, clock)
        self.assertEqual(seconds, 6.)
        self.assertEqual(events[:3], ['sync', 'timer', 'lengths'])
        self.assertEqual(events[-2:], ['sync', 'timer'])
        self.assertEqual([len(x) for x in events[3:-2]], [4, 4, 1])
        self.assertEqual(order.tolist(), [0, 2, 4, 6, 8, 1, 3, 5, 7])
        self.assertEqual(keys.tolist(), predict(data))
        np.testing.assert_array_equal(matrix, model(data, 'document'))

    def test_bit_veto(self):
        data = texts(BLOCK)
        actual = np.arange(BLOCK, 0, -1)

        def moved(rows, role):
            result = model(rows, role)
            if int(rows[0]) == BLOCK - 1:
                result[0, 123] = np.finfo(np.float32).smallest_subnormal
            return result

        matrix, row = paired(1, STARTS[1], data, actual, moved, lambda: None,
                             lambda _: actual, clock=iter([0., 2., 3., 6.]).__next__)
        self.assertEqual(row['difference']['changed'], 1)
        self.assertEqual(row['difference']['cosine'], 1.)
        self.assertTrue(row['token_first'])
        self.assertEqual(row['chars']['seconds'], 3.)
        self.assertEqual(row['chars']['output'], sha256(matrix).hexdigest())
        self.assertNotEqual(row['tokens']['output'], row['chars']['output'])
        np.testing.assert_array_equal(matrix, model(data, 'document'))
        rows = panels()
        rows[1] = row
        with self.assertRaisesRegex(ValueError, 'schedule'):
            screen(rows, TOTAL)
        for i in range(2, 16):
            rows[i].update(tokens=None, difference=None, token_first=False)
        result = screen(rows, TOTAL)
        self.assertTrue(result['veto'])
        self.assertEqual(result['pairs'], 2)
        self.assertIsNone(result['saving'])
        self.assertFalse(result['review'])

    def test_character_only(self):
        data = texts(BLOCK)
        actual = np.arange(1, BLOCK + 1)
        matrix, row = paired(3, STARTS[3], data, actual, model, lambda: None, None)
        self.assertFalse(row['token_first'])
        self.assertIsNone(row['tokens'])
        np.testing.assert_array_equal(matrix, model(data, 'document'))
        with self.assertRaisesRegex(ValueError, 'witness'):
            paired(3, STARTS[3], data, actual, model, lambda: None, lambda _: actual + 1)

    def test_reject_vectors(self):
        for wrong in (np.zeros((1, 4096)), np.zeros((1, 4095), 'f4'),
                      np.full((1, 4096), np.nan, 'f4'), np.ones((1, 4096), 'f4')):
            with self.assertRaises(ValueError):
                measure(['0'], lambda *_: wrong, lambda: None)
        for bad in ([1.], [-1], [1, 2]):
            with self.assertRaises(ValueError):
                measure(['0'], model, lambda: None, lambda _: bad)

    def test_decision(self):
        rows = panels()
        result = screen(rows, TOTAL)
        self.assertTrue(result['review'])
        self.assertEqual(result['remaining'], TOTAL - BLOCK * 16)
        self.assertAlmostEqual(result['saving'], .1)
        self.assertAlmostEqual(result['buffered_compute_hours'],
                               (TOTAL - BLOCK * 16) * 1.35 / (BLOCK * 3600))
        for row in rows:
            row['tokens']['seconds'] = .96
        self.assertFalse(screen(rows, TOTAL)['review'])
        for i, row in enumerate(rows):
            row['tokens']['seconds'] = 1. if i < 5 else .7
        self.assertFalse(screen(rows, TOTAL)['review'])
        for i, row in enumerate(rows):
            row['tokens']['seconds'] = .6 if i % 2 else .99
        rows[0]['tokens']['seconds'] = 1.1
        result = screen(rows, TOTAL)
        self.assertGreater(result['saving'], .05)
        self.assertEqual(result['faster'], 15)
        self.assertFalse(result['review'])

    def test_coverage(self):
        rows = panels()
        for changed in (rows[:-1], rows[1:] + rows[:1], rows[:15] + rows[:1]):
            with self.assertRaises(ValueError):
                screen(changed, TOTAL)
        rows[3]['tokens']['output'] = 'different'
        with self.assertRaisesRegex(ValueError, 'Numerical'):
            screen(rows, TOTAL)
        rows[3]['tokens']['seconds'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'seconds'):
            screen(rows, TOTAL)
