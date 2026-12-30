"""Check actual transition labels and abstention and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1241_edgefit import DIM, LEARNED, encode, responses


@pytest.mark.parametrize('other', [-1., 0., 1.])
def test_hard_matches_joint_outcomes(other):
    m = np.array([-.25, 2., -.2])
    delta = np.array([[.25, -2., 1.], [.5, .5, .5], [-.5, .1, -.1]])

    def total(v):
        w = int(min(v[0], other) > 0.)
        lost = int(max(v[0], other) < 0.)
        return (2 * w - lost + (v[1:] > 0.).mean()) / 3.

    expected = [total(m + d) - total(m) for d in delta]
    assert np.allclose(responses(m, delta, other, True), expected)


def test_continuous_near_misses_and_zero_action():
    m = np.array([-.3, 1., -1.])
    delta = np.array([[.1, 0., 0.], [-.4, 0., 0.], [0., 0., 0.]])
    assert not responses(m, delta, 1., True).any()
    s = responses(m, delta, 1.)
    assert s[0] > 0. > s[1] and s[2] == 0.


def test_constant_abstention_and_id_ties():
    rng = np.random.default_rng(1241)
    ids = rng.permutation(64)[None]
    w = rng.uniform(.1, .7, ids.shape).astype('e').astype(float)
    params = np.zeros((DIM, len(LEARNED)))
    out = encode(ids, w, params)
    for key in LEARNED:
        assert np.array_equal(out[key], out['raw'])
    params[0] = 1.
    out = encode(ids, w, params)
    order = rng.permutation(64)
    repeat = encode(ids[:, order], w[:, order], params)
    for key in LEARNED:
        assert (out[key] != out['raw']).sum() == 2
        assert np.array_equal(out[key][:, order], repeat[key])
