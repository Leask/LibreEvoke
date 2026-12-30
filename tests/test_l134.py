"""Contrast direction checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l134_head import feature_bank, moments


def test_holdout_and_mass_centering():
    rng = np.random.default_rng(134)
    slot = np.stack([rng.permutation(18)[:6] for _ in range(15)])
    q = rng.uniform(.1, 1., slot.shape)
    docs = sparse.csr_matrix(rng.random((14, 18)))
    fit = np.arange(15) < 12
    x = feature_bank(q, slot, fit, docs)
    assert np.allclose((x * q[:, :, None]).sum(1), 0.)
    q[-1] *= 2.
    slot[-1] = slot[0]
    y = feature_bank(q, slot, fit, docs)
    assert np.array_equal(y[:-1], x[:-1])


def test_component_weight_and_common_offset():
    jac = np.eye(2)[[0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0]]
    offset = np.array([[.5], [0.], [0.], [.5]] * 3)
    ix = np.arange(12).reshape(3, 4)
    group = [0, 0, 1]
    gram, b = moments(jac, ix, group)
    assert np.allclose(b, 0.)
    assert np.allclose(gram, moments(jac + offset, ix, group)[0])
    assert np.allclose(gram, [[.5, -.5], [-.5, .5]])


def test_empty_contrast():
    gram, b = moments(np.ones((4, 2)), np.arange(4)[None, :], [0])
    assert not gram.any() and not b.any()
