"""Exact crossed signs, ties, duplicate exposures and decision checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1198_replayfit import changes, collapse, cross, gate, grouped, margins, metric


def test_contrast_and_imbalance_reconstruct_strict_outcomes():
    x = np.array([[1., 2.], [-1., -2.], [0., 2.], [0., 0.], [-1., 1.]])
    assert np.array_equal(cross(x, x), metric(x))
    assert metric(x).tolist() == [[1., 1.], [0., -1.], [0., 0.], [0., 0.], [0., 0.]]
    assert np.array_equal(margins(x.ravel(), np.array([[0, 1, 2, 3]])), [[-1., 1.]])


def test_common_preference_can_cancel_contrast():
    old = np.array([[-1., 1.]])
    new = np.array([[-1., 5.]])
    a = changes(old, new, np.zeros_like(old), np.ones(1), False)[0]
    assert a[:8].tolist() == [0., 0., 1., 1., 0., 0., 2., 2.]
    assert a[-1] < 0.


def test_training_objective_mask_only_changes_loss_readout():
    old = np.array([[3., -1.]])
    new = np.array([[4., -1.]])
    b = np.array([[3., -2.]])
    x, y = (changes(old, new, b, np.ones(1), r)[0] for r in (True, False))
    assert np.array_equal(x[:-1], y[:-1])
    assert x[-1] < y[-1] < 0.


def test_average_repeated_rows_before_components_and_links():
    ids, value = collapse(np.array([1, 1, 1, 2, 3, 4]), np.array([[1.], [2.], [3.], [0.], [2.], [3.]]))
    assert ids.tolist() == [1, 2, 3, 4]
    out = grouped(value, np.array([0, 0, 1, 2]), np.array([0, 0, 1]))
    assert out['row'] == [1.75]
    assert out['component'] == [2.]
    assert out['link'] == [2.25]


def test_cancellation_requires_matched_and_full_directional_gains():
    def row():
        return {'a': {k: [0., -1., 1., 1.] for k in ('row', 'link')}}

    panels = {key: {s: row() for s in ('train', 'matched', 'held')} for key in ('all', 'outside')}
    assert gate(panels, 'a')['cancellation']
    panels['outside']['matched']['a']['link'][3] = 0.
    assert not gate(panels, 'a')['cancellation']
