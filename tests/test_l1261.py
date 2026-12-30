"""Test query token boundaries, truncation and intervention summaries."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1261_tokendrop import eligible, gather, remove, summary


def test_boundary_and_special_tokens():
    offsets = np.array([[0, 0], [0, 4], [4, 7], [7, 8], [8, 11], [11, 12], [0, 0]])
    mask = np.ones(7, int)
    special = np.array([1, 0, 0, 0, 0, 1, 0])
    assert eligible(offsets, special, mask, 5).tolist() == [3, 4]
    mask[4] = 0
    assert len(eligible(offsets, special, mask, 5)) == 0


@pytest.mark.parametrize('left', [False, True])
def test_remove_one(left):
    ids = np.array([[0, 1, 4, 9, 0], [2, 5, 7, 8, 1]])
    ids[0] = [0, 0, 1, 4, 9] if left else [1, 4, 9, 0, 0]
    mask = (ids != 0).astype('i8')
    x, m = remove(ids, mask, np.array([3 if left else 1, -1]), 0, left)
    assert x[0, m[0] > 0].tolist() == [1, 9]
    assert np.array_equal(x[1], ids[1]) and np.array_equal(mask[1], m[1])
    assert np.array_equal(m, x != 0)


def test_response_is_not_cutoff():
    full = np.zeros((2, 32768))
    full[:, :67] = 1.
    full[0, 66] = 0.
    keys = np.tile(np.arange(3, 67), (2, 1))
    v, k = gather(full, keys)
    assert not k[:, -3:].any()
    stats = summary(np.array([0, 2]), v, k, np.array([2, 0]))
    assert stats == dict(queries=2, eligible=1, changed=1, deleted=2,
                         zero=1, below=5, kept=122, controls=2)
