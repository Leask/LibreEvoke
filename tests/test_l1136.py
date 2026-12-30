"""Check mirrored contributions and joint cross-tabulation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1136_even import controls, identity, joint


def test_even_term():
    assert identity(np.array([-100., -5., 0., 2., 125.])) < 1.e-12


def test_mixed_pairs_retain_query_weights():
    p = np.arange(8).reshape(-1, 2)
    pos, even, rev = list(controls('source_a', p, 2))
    assert pos[2] == rev[2] == 2 and even[2] == 4
    assert np.array_equal(even[1][::2], p)
    assert np.array_equal(even[1][1::2], rev[1])
    assert np.array_equal(even[1][:4].ravel() // 4, np.zeros(8))
    assert len(list(controls('null_a', p, 2))) == 1


def test_strict_transitions_include_ties():
    rows = np.arange(12).reshape(3, 4)
    a = np.array([1., 0., 1., 0.] * 2 + [1., 1., 1., 0.])
    b = np.array([1., 0., 0., 0.] * 2 + [1., 0., 1., 0.])
    assert joint(rows, a, b) == [0, 1, 2, 0]
    with pytest.raises(ValueError):
        joint(rows, a, b * np.nan)
