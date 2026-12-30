"""Action bounds checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l163_action import envelopes, masks, select, summarize


def test_membership_constraint_relative_to_reference():
    seen = np.arange(16) < 4
    signal = np.arange(16) < 2
    triples, cost, gates = masks(np.ones(16, int), seen, signal)
    assert len(triples) == 560
    assert gates['seen'].sum() == 4 and gates['signal'].sum() == 1
    assert select(np.ones(560), cost) == 0


def test_strict_crossed_bounds():
    m = np.array([[.5, .7], [-1., .8], [0., -.2], [.4, .4]])
    bounds = envelopes(m, dict(all=np.array([True, True])))['all']
    ans = summarize(bounds.reshape(2, 2, 2), m[:, 0].reshape(2, 2), np.arange(2))
    assert ans['can_gain'] == 1 and ans['side_changes'] == 1
    assert ans['upper'] == 1 and ans['lower'] == 0


def test_reference_with_no_training_signal():
    freq = np.arange(16) ** 2
    choices, cost, gates = masks(freq, freq > 0, freq < 0)
    assert gates['signal'].sum() == 1 and gates['signal'][cost.argmax()]
    assert np.array_equal(choices[cost.argmax()], [13, 14, 15])
