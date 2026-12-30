"""Common preference checks."""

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

from l156_response import hits
from l160_common import axes, design, roles, solve, train


def test_swapping_queries_or_items():
    m = np.array([4., 1., 3., 2.])
    b, c = axes(m, np.array([[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2]]))
    assert b.tolist() == [1., -1., -1.]
    assert c.tolist() == [2., 2., -2.]


def test_scalar_fit_and_bound():
    g = np.eye(2)
    r = np.array([1., -.8])
    np.testing.assert_allclose(solve(g, r, True), [.1, .1])
    np.testing.assert_allclose(solve(g, r, False), [.5, -.5])


def test_roles_formula():
    q = csr_matrix([[.1, .2, 0.], [0., .3, .4]], dtype='f')
    d = csr_matrix([[.3, .1, 0.], [0., 0., .2]], dtype='f')
    k = np.array([[0, 0], [1, 1], [1, 0]])
    code = roles(d, np.array([0, 1, 4]), np.array([0]))
    x, pos = design(hits(q, d, k), d, k, code)
    assert max(code) < 36 and set(pos) == {0, 1, 2}
    np.testing.assert_allclose(x.sum(1), [.05, .08, .03])


def test_held_targets_cannot_affect_fit():
    rng = np.random.default_rng(160)
    x = rng.random((24, 4))
    base, t = rng.normal(size=(2, 24))
    db = dict(dual=np.arange(24).reshape(-1, 4), ordinary=np.arange(24).reshape(-1, 2),
              group=np.arange(24) // 4)
    held = db['group'] == 4
    a, alpha = train(x, base, t, db, held, 4)
    t[held] = x[held, 1] = base[held] = np.nan
    b, beta = train(x, base, t, db, held, 4)
    assert alpha == beta
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
