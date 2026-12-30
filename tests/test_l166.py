"""Document neighborhood checks."""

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

from l166_neighbors import bucket, covered, dot_features, neighbors, panel_ids, train, votes


def test_roles_and_neighbors():
    x = np.eye(32, dtype='f')
    x[:, 0] += 1.
    d = csr_matrix(x)
    family = np.arange(32) // 2
    pool = panel_ids(family, np.arange(24), 1)
    assert len(pool) == 12 and pool.max() < 24
    raw, dense, i, j = dot_features(d, np.eye(32, dtype='f'), 'cpu')
    for random in (False, True):
        ids = neighbors(dense, family, pool, random, 7)
        assert not (family[ids.numpy()] == family[:, None]).any()
        assert np.isin(ids.numpy(), pool).all()
        got = votes(raw, ids, i, j)
        np.testing.assert_array_equal(got, 8 * (j.numpy() == 0))
    np.testing.assert_array_equal(bucket(np.arange(9)), [0, 1, 2, 2, 3, 3, 3, 3, 3])


def test_empty_pool():
    with pytest.raises(Exception, match='Reference size'):
        panel_ids(np.zeros(10), np.arange(10), 1)


@pytest.mark.parametrize('paired', [True, False])
def test_training_unaffected_by_held(paired):
    db = dict(ordinary=np.arange(24).reshape(-1, 2))
    z = np.random.default_rng(166).normal(size=(24, 7))
    db['group'] = np.arange(24) // 4
    tasks = {k: (np.arange(24).reshape(-1, 4), np.arange(6)) for k in ('agree', 'reverse')}
    held = db['group'] >= 4
    w, _ = train(z, db, tasks, held, paired)
    z[held] += 1000.
    other, _ = train(z, db, tasks, held, paired)
    np.testing.assert_allclose(other, w, atol=1.e-6)
    assert w.min() >= .5 and w.max() <= 1.5

def test_judged_inventory_cannot_omit_a_scored_row():
    dense = np.eye(3)
    dense[1] = 0.
    keys = np.array([[0, 2], [0, 1], [1, 0]])
    ids, lookup = covered(dense, keys, [0, 2])
    assert ids.tolist() == [0, 2] and lookup.tolist() == [0, -1, 1]
    with pytest.raises(ValueError, match='Missing judged ID'):
        covered(dense, keys, [0, 1, 2])
