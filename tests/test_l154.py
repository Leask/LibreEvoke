"""Semantic role checks."""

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

from l154_semantic import adjust, permute, proportions, train


def test_mapped_only_and_inversion():
    d = csr_matrix([[1., 2., 1., 0.], [0., 2., 1., 3.]])
    roles = np.array([0, 1, 4, 1, 2, 3], dtype=np.uint8)
    p = proportions(d, roles)
    np.testing.assert_allclose(p[0], [1. / 3., 2. / 3., 0.])
    a, info = adjust(d, roles, p, np.array([4., 1., .25]))
    b, _ = adjust(d, roles, p, np.array([4., 1., .25]), True)
    assert a.data[0] > 1. > b.data[0]
    np.testing.assert_array_equal(a.data[roles > 2], d.data[roles > 2])
    assert info['max_drift'] < .001
    assert np.all(np.abs(a.data - d.data) <= .25 * d.data)


def test_no_mapped_sites():
    d = csr_matrix([[1., 1.]])
    r = np.array([3, 4], dtype=np.uint8)
    out, info = adjust(d, r, proportions(d, r), np.array([.25, 1., 4.]))
    assert info['changed'] == 0
    np.testing.assert_array_equal(out.data, d.data)


def test_within_permutation():
    r = np.array([0, 1, 3, 2, 2, 4], dtype=np.uint8)
    out = permute([0, 3, 6], r, 15401)
    assert (out[2:] == r[2:]).all() and sorted(out[:2]) == [0, 1]


def test_fit_excludes_held_block():
    db = dict(ordinary=np.array([[0, 1], [2, 3]]), group=np.array([0, 0, 1, 1]))
    x = np.array([[1., -1., 0.], [0., 0., 0.], [1., -1., 0.], [0., 0., 0.]])
    base = np.array([1., 0., 1., 0.])
    held = db['group'] == 1
    w, _ = train(base, x, db, held, False)
    x[2:] = -x[2:]
    v, _ = train(base, x, db, held, False)
    np.testing.assert_allclose(w, v)
