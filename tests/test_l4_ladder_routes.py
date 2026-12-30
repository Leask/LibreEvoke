"""The native pool and the routed reserve are different truncations."""

import numpy as np

from l4_axis import support
from l4_ladder_bank import native
from l4_ladder_routes import routes


def test_native_respects_repeated_keys_relu_and_fp16_underflow():
    ids = np.array([[0, 1, 2], [1, 3, 4]])
    v = np.array([[-1., -1., .25], [2., .5, 1e-10]], np.float32)
    gate = np.array([1., 1., -1., 1., 1.], np.float32)
    assert native(ids, v, gate).tolist() == [1, 3]


def test_equal_merit_is_stable_and_key_alignment_survives_chunking():
    t = dict(wide=np.arange(8)[None, :],
             impact=np.array([[1., 0., 1., 9., 1., 1., 1., 4.]]),
             origin=np.array([[2, -1, 1, 5, 5, 0, 2, 9]]))
    idf = np.ones(8)
    idf[0] = 2.
    parts = list(routes(t, idf, 2))
    assert parts[0]['keys'].tolist() == [[0, 3]]
    for i in range(1, 5):
        expected = support(t, idf, 2 * i)
        slots = np.argsort(np.hstack([p['keys'] for p in parts[:i]]))
        for k, v in expected.items():
            actual = np.hstack([p[k] for p in parts[:i]])
            assert np.array_equal(np.take_along_axis(actual, slots, axis=1), v)
