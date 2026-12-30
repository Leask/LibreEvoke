"""Test finite rank-policy input contracts and packed action equivalence."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1262_droppolicy import AXES, FITS, encode, extract, preference


def test_separate_cutoff_and_roll():
    ids = np.arange(128).reshape(2, 64)
    w = np.ones((2, 64))
    value = np.ones((2, 64))
    value[0, 0] = .5
    value[1, 0] = 2.
    kept = np.ones_like(value, dtype=bool)
    kept[0, 0] = False
    x = extract(ids, w, w, np.array([2, 0]), value, kept)
    np.testing.assert_array_equal(x[0, 0, 0], [0., .5, .5])
    np.testing.assert_array_equal(x[0, 1, 0], [.25, .75, .75])
    np.testing.assert_array_equal(x[0, 2, 0], [.5, .5, .5])
    np.testing.assert_array_equal(x[0, 3, 4], x[0, 0, 0])
    assert not x[1].any()


def test_batched_policy_replay():
    rng = np.random.default_rng(262)
    ids = np.stack([rng.permutation(64) for _ in range(5)])
    w = rng.uniform(.1, .4, ids.shape).astype('e').astype(float)
    x = rng.normal(size=(5, len(FITS), 64, 3))
    x[1] = 0.
    assert len(AXES) == 13
    all_g = preference(ids[0], w[0], x[0], AXES.T)
    for t in range(26):
        steps = encode(ids, w, x, [t] * len(FITS))
        signs = 1 if t < 13 else -1
        for j, k in enumerate(FITS):
            d = transfer(ids[0], w[0], all_g[j, t % 13])[0]
            assert np.array_equal(steps[k][0], signs * d)
            assert np.array_equal(steps[k][1], signs * steps['raw'][1])
        assert np.array_equal(steps['misplaced'], steps['roll'])
        assert np.array_equal(steps['reverse'], -steps['full'])
        assert np.array_equal(steps['full'][2:3], encode(ids[2:3], w[2:3], x[2:3], [t] * 4)['full'])
