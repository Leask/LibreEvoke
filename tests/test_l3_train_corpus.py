"""Alias, stability, and precision checks for the frozen D192 stream."""

from unittest import TestCase

import numpy as np

from l3_train_corpus import bind, document_codes, reuse, verify


def example(n):
    k = np.tile(np.arange(192, dtype=np.int32), (n, 1))
    w = np.zeros_like(k, dtype=np.float32)
    w[:, :2] = [.5, .125]
    return dict(keys=k, weights=w)


class Corpus(TestCase):
    def test_interleaved(self):
        calls = []

        def model(rows):
            calls.extend(rows)
            return example(len(rows))

        old = example(1)
        cache = {}
        reuse(cache, b'a', old['keys'][0], old['weights'][0] * 2)
        rows = [b'a', b'b', b'a', b'c', b'b']
        arr, fresh = document_codes(rows, cache, model)
        self.assertEqual(calls, [b'b', b'c'])
        self.assertEqual(fresh, 2)
        self.assertEqual(arr['weights'][::2].tolist(), [1, .5, 1, .5, .5])
        verify(arr, 10, len(rows))
        with self.assertRaises(ValueError):
            verify(arr, 10, len(rows) + 1)

    def test_collision(self):
        old = example(1)
        cache = {}
        k, w = old['keys'][0], old['weights'][0]
        reuse(cache, b'a', k, w)
        reuse(cache, b'a', k, w)
        with self.assertRaises(ValueError):
            reuse(cache, b'a', k, w * 2)
        self.assertNotEqual(bind([b'ab', b'c']), bind([b'a', b'bc']))

    def test_invalid(self):
        for key, val in [('keys', -1), ('keys', 1), ('weights', 1 / 3),
                         ('weights', -1), ('weights', float('nan'))]:
            out = example(1)
            out[key][0, 0] = val
            with self.assertRaises(ValueError):
                document_codes([b'a'], {}, lambda _: out)
        out = example(1)
        out['weights'][:] = 0
        with self.assertRaises(ValueError):
            document_codes([b'a'], {}, lambda _: out)

    def test_full_cache_and_tail(self):
        out = example(1)
        cache = {b'x': (out['keys'][0], out['weights'][0])}
        arr, fresh = document_codes([b'x'], cache, None)
        self.assertEqual(fresh, 0)
        self.assertEqual(arr['ptr'].tolist(), [0, 2])
        rows = [bytes([i]) for i in range(11)]
        arr, fresh = document_codes(rows, {}, lambda x: example(len(x)))
        self.assertEqual(fresh, 11)
        self.assertEqual(arr['ptr'][-1], 22)
