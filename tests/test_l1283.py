"""Check matched transfer and the sign/axis decomposition."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1283_pairedaxes import active, compare

CONTROL = dict(base=[4, 1, 6], raw=[5, 2, 5])
A = np.array([[[7, 4, 6], [1, -3, 7]], [[4, 2, 6], [4, 3, 7]]])


def test_strict_sign():
    v, strong = active(A, CONTROL)
    np.testing.assert_array_equal(v, [[True, False], [False, False]])
    np.testing.assert_array_equal(strong, v)
    row = A.copy()
    row[0, 0, 2] = 4
    weak, strong = active(row, CONTROL)
    np.testing.assert_array_equal(v, weak)
    assert not strong.any()


def test_paired_reversal():
    counts, m = compare(A, A[:, ::-1], CONTROL, CONTROL)
    assert counts == dict(chosen=1, same=0, opposite=1, shared=0, conflict=1)
    assert m['selected'] == [1, -3, 7]
    assert not m['passed']


def test_components_and_symmetry():
    out = compare(A, A, CONTROL, CONTROL)
    assert out == compare(A[:, ::-1], A[:, ::-1], CONTROL, CONTROL)
    c, stats = out
    assert stats['passed'] and c['shared'] == 1
    np.testing.assert_allclose(np.add(stats['odd'], stats['even']),
                               np.subtract(stats['selected'], stats['uniform']))


def test_empty():
    c, stats = compare(A[1:], A[1:], CONTROL, CONTROL)
    assert not c['chosen'] and not stats['passed']
    assert 'selected' not in stats


def test_native_is_not_enough():
    v = A.copy()
    v[0, 0] = [6, 3, 5]
    c, stats = compare(A, v, CONTROL, CONTROL)
    assert c['same'] == 1
    assert not stats['passed']
