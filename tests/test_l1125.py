"""Check true combined radius, caps and original quantization."""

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

from l1124_softcells import encode
from l1125_radius import radius, replay, transport


def test_opposite_endpoints_free_space():
    row = np.zeros(2, int)
    parts = [(np.full(2, i), np.full(2, .5)) for i in (0, 1)]
    t = np.array([-1., 1.])
    u, diff, old, new = transport(row, np.ones(2), parts, np.array([.5, 1.5]),
                                  np.ones(2, bool), t, -t)
    np.testing.assert_allclose(u, 1.)
    np.testing.assert_allclose(old, 0.)
    np.testing.assert_allclose(new, .5)
    np.testing.assert_allclose(diff['combined'], t * .25)
    np.testing.assert_allclose(diff['shuffle'], -t * .25)
    np.testing.assert_allclose(diff['capped'], 0.)


def test_no_extra_room_on_one_side():
    for x, y in [(.5, .9), (1., 1.5)]:
        a = np.array([0., .1, .8, 1.])
        r = radius(a * x + (1. - a) * y)
        np.testing.assert_allclose(r, a * radius(np.float64(x)) + (1. - a) * radius(np.float64(y)))


def test_missing_peaks_and_fp16_replay():
    x = csr_matrix([[.9, 1.2, 1.], [.7, .8, .5]])
    p = np.array([0, 1, -1, 2, 2, 1])
    ref = (np.array([.02, .04, .17]), np.ones(3))
    c = np.linspace(.5, 1.5, 9)
    t = np.array([-.4, .3, .7])
    grid, out, _ = encode(x, ref, c, p, t, 'both')
    variants, info = replay(x, ref, c, p, t, t[::-1])
    np.testing.assert_array_equal(out.data, variants['soft'].data)
    for z in variants.values():
        assert z.data[2] == grid.data[2]
    assert info['capped'] <= info['soft'] + 1.e-12
