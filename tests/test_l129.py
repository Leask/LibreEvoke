"""Metadata isolation and capability checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l129_fields import missing, permute
from l129_run import opportunity


def test_absent_and_union():
    fields = ['Frost', 'Blue', 'Blue Blue <li>left</li>', None]
    a, p, both = missing('FROST pen', fields)
    assert a == {'blue'} and p == both == {'blue', 'left'}


def test_bucket_and_fold_safe_permutation():
    lengths = np.tile([0, 0, 3, 4, 4, 9], 2)
    block = np.repeat([0, 1], 6)
    x = permute(lengths, block)
    assert np.array_equal(np.sort(x), np.arange(len(x)))
    assert np.array_equal(block[x], block)
    assert np.array_equal(np.floor(np.log2(1 + lengths[x])), np.floor(np.log2(1 + lengths)))
    assert (x == np.arange(len(x))).sum() == 2


def test_narrow_interval_and_zero_width():
    start = np.array([[-1., 2.], [-1., 1.], [1., 1.]])
    step = np.array([[1., -1.], [1., -1.], [0., 0.]])
    result = opportunity(start, step, np.array([0, 0, 1]))
    assert result == dict(affected=2, saved=1, potential=.25)
