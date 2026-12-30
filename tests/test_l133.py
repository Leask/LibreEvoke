"""Reference bank checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l133_run import partition, priors


def test_reference_does_not_include_self():
    keys = np.array([[0, 1], [2, 4], [0, 2], [3, 4]])
    f = np.array([0, 1, 0, 1])
    q, d = partition(keys, f, f, 1)
    assert q.tolist() == [0]
    assert d.tolist() == [4]
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        partition(keys, f, np.zeros(4), 1)
    keys[1, 0] = 0
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        partition(keys, f, f, 1)


def test_local_offset_and_contrast():
    local, broad = priors(np.arange(24.).reshape(12, 2))
    assert local.tolist() == [6.5, 7.]
    assert broad.tolist() == [5.5, 6.]
    x = np.array([[3., 1.], [0., .2]])
    a, b = x - local
    assert np.isclose(a[0] - a[1] + b[1] - b[0], 2.2)
