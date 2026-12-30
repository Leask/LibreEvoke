"""Check matched query dose, strict judgments and identity."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1135_inject import augment, choose, intake, lexical_input, recycled


def test_exact_overlap():
    y = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [3, 2, 1, 1, 0, 1, 1, 0]] * 2)
    p, q = intake(y, 2, 0, 2)
    assert (y.ravel()[p[:, 0]] > y.ravel()[p[:, 1]]).all()
    assert len(np.unique(p)) == 8
    assert (p[:, 0] == q[:, 0]).sum() == 2
    assert np.array_equal(np.sort(p, 1), np.sort(q, 1))


def test_matching_backtrack():
    g = np.random.default_rng(5)
    assert choose([[1, 2], [1, 3]], g, 2) is None
    assert len(np.unique(choose([[1, 2], [1, 3], [2, 4]], g, 2))) == 4


def test_no_recycling_targets():
    db = dict(group=np.repeat([0, 1], 4), ordinary=np.arange(8).reshape(4, 2))
    keys = np.column_stack([db['group'], np.arange(8)])
    held = db['group'] == 0
    pairs = recycled(db, keys, held, 2, 1, n=1)
    assert set(pairs.ravel()) == set(range(4, 8))
    z = np.ones((8, 10))
    _, info, omit, hp = augment(z, db, held, z, pairs, 2, n=1)
    assert len(info['ordinary']) == 4 and not omit[info['ordinary']].any()
    assert hp['groups'] == 1 and info['group'][-1] == 2
    with pytest.raises(ValueError):
        recycled(db, keys, held, 2, 1, n=2)


def test_term_identity():
    row, _, _, roles = lexical_input(['a b'], ['b b', 'c a'], [[''] * 4] * 2, np.array([[0, 0], [0, 1]]))
    assert row.tolist() == [0, 1] and roles[:, 1].tolist() == [4, 5]
