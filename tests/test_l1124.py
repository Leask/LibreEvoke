"""Test fractional membership and hard endpoint replay."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l170_slack import adjust
from l1124_softcells import MODES, encode, ramp, screen, shares


def test_halfway_and_clipping():
    i, a = ramp(np.array([0., .02, .2, 1.]), .02, .2)
    np.testing.assert_allclose(i + a, [0., .5, 1.5, 2.])


def test_partition_across_brackets():
    freq, mean = np.array([0., .02, .1, .2, .9]), np.ones(5)
    v = np.array([.05, .4, .75, 1.6, 4.])
    for mode in MODES:
        z = np.zeros((5, 9))
        for k, share in shares(freq, mean, np.arange(5), v, mode):
            z[np.arange(5), k] += share
        np.testing.assert_allclose(z.sum(1), 1.)
        assert z.min() >= 0. and (z > 0.).sum(1).max() <= 4


def test_shared_center_and_single_round():
    ref = (np.array([.03, .14, .13]), np.ones(3))
    d = csr_matrix([[.8, 1.2, 1.], [1., 0., .5]])
    p, t = np.array([0, 1, -1, 2, 1]), np.array([.9, -.8, .1])
    c = np.linspace(.6, 1.4, 9)
    for mode in MODES:
        plain, out, err = encode(d, ref, c, p, t, mode)
        assert err < 1.e-12 and np.all(out.data > 0.)
        assert out.data[2] == plain.data[2]
        if mode == 'hard':
            band = next(shares(*ref, d.indices, d.data, mode))[0]
            old, _ = adjust(d, band, c, p, t)
            np.testing.assert_array_equal(out.data, old.data)
        else:
            assert out.data[0] > plain.data[0] and out.data[1] < plain.data[1]


def test_retention_blocks_a_better_reversal_count():
    w = {'lexical': [[1, .5, .4], [0, 0., 0.]], 'new': [[2, .7, .5], [1, .2, .1]]}
    b = {k: dict(arms=w.copy()) for k in ['dual', 'agree', 'ordinary']}
    assert screen(b, b, 'new', ['lexical'])['passed']
    b['agree']['arms']['new'] = [[2, .4, .5], [1, .2, .1]]
    assert not screen(b, b, 'new', ['lexical'])['passed']
