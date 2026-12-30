"""Witness identity and replay checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l126_witness import CHUNK, chunks, controls, replay


def test_swapped_is_wrong_when_both_right():
    m = np.array([[2., 3.], [-1., 2.], [1., 2.]])
    out = controls(m, np.array([True, False, False]))
    assert not (out['common'] > 0.).all(1).any()
    assert np.array_equal(out['swapped'], [[-3., -2.], [-1., 2.], [1., 2.]])


def test_pilot_excluded_from_extension():
    labels = np.arange(9999) % 5
    first, second = chunks(labels)
    assert np.all(labels[np.concatenate(first)] == 1)
    assert np.all(labels[np.concatenate(second)] != 1)
    ids = np.sort(np.concatenate(first + second))
    assert np.array_equal(ids, np.arange(len(labels)))
    assert max(map(len, first + second)) <= CHUNK


def test_batch_replay():
    x = np.arange(10.)
    assert replay(x, x)['err'] == 0.
    with pytest.raises((RuntimeError, AssertionError, ValueError)):
        replay(x, x + 1.)
