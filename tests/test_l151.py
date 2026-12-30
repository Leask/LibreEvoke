"""Prior factorization checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l151_within import contributions, variants


def test_all_terms_define_mean():
    doc = np.array([0, 0, 3])
    weight = np.array([3., 1., 2.])
    role = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 2]])
    z = variants(doc, weight, role, role, np.array([1., 3., 2.]), 2.)
    np.testing.assert_allclose(z['prior'], [1.5, 1.5, 2.])
    np.testing.assert_allclose(z['within'] * z['prior'], 2. * z['learned'])
    np.testing.assert_array_equal(z['learned'], z['permuted'])


def test_additive_credit():
    out = contributions(dict(learned=7, scalar=2, prior=3, within=5))
    assert out == dict(prior=1.5, within=3.5)
