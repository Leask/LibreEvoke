"""Check label budgets and source isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l198_sources import info, panels, sample, summary


def test_budget_and_permutation():
    g = np.repeat(np.arange(3), [1, 8, 4])
    i = np.arange(len(g))
    for n in range(3, 14):
        a = sample(i, g, n, 12)
        assert len(np.unique(a)) == n
        np.testing.assert_array_equal(np.unique(g[a]), np.arange(3))
        np.testing.assert_array_equal(a, sample(i, g, n, 12))
    with pytest.raises(ValueError, match='Sample size'):
        sample(i, g, 2, 0)
    with pytest.raises(ValueError, match='Repeated'):
        sample(np.array([1, 1]), g, 2, 0)


def test_target_and_source():
    block = np.repeat(np.arange(3), [20, 6, 6])
    e = np.arange(len(block)).reshape(-1, 2)
    db = dict(block=block, ordinary=e, group=block)
    arms = dict(panels(db, 1, [5, 8]))
    assert all(not (block[e[v]] == 1).any() for v in arms.values())
    assert len(arms['other']) == len(arms['mix0']) == len(arms['large1']) == 3
    assert (block[e[arms['large1']]] == 0).all()
    assert (block[e[arms['other']]] == 2).all()
    assert set(block[e[arms['mix0']]].flat) == {0, 2}
    keys = np.c_[block, np.arange(len(block))]
    assert info(db, keys, arms['other'], 1)['products'] == 6
    with pytest.raises(ValueError, match='Target'):
        info(db, keys, arms['other'], 2)


def test_direction_record():
    db = dict(dual=np.arange(8).reshape(2, 4), ordinary=np.arange(8).reshape(4, 2),
              group=np.repeat([1, 2], 4))
    result = summary(db, {'agree': (db['dual'], None)},
                     {'a': np.array([3., 2., 4., 2., 0., 1., 0., 2.])}, np.ones(8, bool))
    assert result['dual']['arms']['a'] == [1., 0., .5, 0.]
