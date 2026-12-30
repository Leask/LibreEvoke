"""Tests for local bias and template decomposition."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1166_localshift import attribute, game, split, template


def test_shared_is_opposite_for_reversals():
    x = np.array([[3., -1.]])
    shared, diff = split(x, True)
    np.testing.assert_array_equal(shared, [[2., -2.]])
    np.testing.assert_array_equal(diff, [[1., 1.]])
    np.testing.assert_array_equal(split(x, False)[0], diff)


def test_template_uses_train_only():
    q = csr_matrix([[3., 1., 0.], [1., 0., 0.], [20., 0., 42.]])
    x, counts = template(q, np.array([0, 1, 1]))
    np.testing.assert_allclose(x.toarray()[2], [2., 0., 5. / 3.])
    assert counts.tolist() == [2, 1, 0]


def test_interaction_and_actual_games():
    v = np.array([int(i & 3 == 3) for i in range(16)])
    np.testing.assert_allclose(attribute(v), [.5, .5, 0., 0.])
    s = dict(live=np.zeros(4), radial=np.array([1., 0., 2., 0.]))
    s.update(hit=s['radial'], extra=s['live'])
    db = dict(group=np.zeros(4, dtype=int), links=np.zeros(1, dtype=int))
    g, a = game(db, np.arange(4)[None], s, True)
    assert g[15, 0, 0] == 1 and g[0, 0, 0] == 0
    np.testing.assert_allclose(a[2:], 0.)
