"""Dense witness endpoint restrictions checks."""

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
from l131_dense import cosine, part, stages, units


def test_endpoints_are_incremental():
    pairs = np.array([[2, 0], [2, 1], [9, 1], [2, 5]])
    db = dict(dual=np.array([[0, 1, 1, 0], [2, 1, 2, 1]]), ordinary=np.array([[0, 3]]),
              block=np.array([1, 1, 0, 1]))
    panels = stages(db, pairs, 2)
    assert [[x.tolist() for x in panel] for panel in panels] == [
        [[2], [0, 1]], [[9], []], [[], [5]]]


def test_sort_and_restore():
    def encode(rows, role):
        return np.eye(4096, dtype='f')[[len(s) for s in rows]]

    x = part(encode, ['abcd', 'a', 'xyz'], 'query', [2, 1, 0])
    assert x.argmax(axis=1).tolist() == [3, 1, 4]


def test_missing_is_not_a_zero_score():
    a = units(np.eye(2))
    assert np.allclose(cosine(a, a, np.array([[0, 1], [1, 1]])), [0., 1.])
    with pytest.raises(ValueError):
        cosine(a, np.zeros((1, 2)), np.array([[0, 0]]))
