"""Check lexical gate alignment and matched identity control."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

import torch

from l168_gate import gate
from l195_wordgate import cross_word, encode, fold_input, setup


def test_shuffle_excludes_held_and_preserves_words():
    cols = np.array([1, 1, 2, 4, 2, 1, 1, 2])
    held = np.array([0, 0, 1, 0, 0, 1, 1, 0], bool)
    p = cross_word(cols, held)
    np.testing.assert_array_equal(p, [1, 0, 2, 3, 7, 5, 6, 4])
    np.testing.assert_array_equal(cols, cols[p])
    np.testing.assert_array_equal(cross_word(cols, ~np.zeros_like(held)), np.arange(len(cols)))


def test_center_after_role_calibration_with_empty_document():
    x = csr_matrix([[1., 1., 0.], [0., 0., 0.], [0., 3., 4.]])
    count = np.array([1, 1, 0, 2])
    h = np.random.default_rng(195).normal(size=(4, 64))
    pos, owners, f = setup(x, count, h, 'cpu')
    values = np.array([2., 1., 6., 1.], dtype='f')
    f = fold_input(f, values, pos >= 0, owners)
    owner = np.array([0, 0, 2, 2])
    zero = gate(f, torch.zeros(64), 'learned')
    np.testing.assert_array_equal(encode(values, pos, zero, owner, True)[0], values)
    delta = gate(f, torch.linspace(-.2, .2, 64), 'learned')
    out, error = encode(values, pos, delta, owner, True)
    assert out.dtype == np.float32 and error < 1.e-6
    assert out[0] != values[0]
    np.testing.assert_allclose(out[2:], values[2:])


def test_bad_sentinel():
    with pytest.raises(ValueError, match='Shift'):
        encode(np.ones(1), np.array([-1]), torch.tensor([.1]), np.array([0]), False)
