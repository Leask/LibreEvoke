"""Verify the retention bound by brute force."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1303_harmledger import DRAWS, ledger, order, summary, tally


def test_exhaust_actions():
    rng = np.random.default_rng(303)
    base = rng.integers(-1, 2, size=(64, 4, 2, 3))
    step = rng.integers(-2, 3, size=(64, 2, 3, DRAWS + 1))
    saved = ledger(base, step, np.zeros((64, 2)))
    for protect in (False, True):
        cases = []
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            action = step[..., 0] * np.array([a, b])[:, None]
            after = base + action[:, None]
            delta = tally(after[..., None]) - tally(base[..., None])
            loss = (base[..., 1:] > 0) & (after[..., 1:] <= 0)
            if protect:
                delta[loss.any((1, 2, 3))] = -10.
            cases.append(delta[:, 0, :2])
        np.testing.assert_equal(np.max(cases, axis=0), saved['result'][:, 1 if protect else 2, :2])


def test_repeated_loss_vetoes_all_cells():
    b = np.ones((1, 4, 2, 3))
    b[0, :, 0, 0] = 0.
    z = np.zeros((1, 2, 3, DRAWS + 1))
    z[0, 0, 0] = 1.
    z[0, 0, 1, :97] = -1.
    saved = ledger(b, z, np.zeros((1, 2)))
    rec = summary(saved)
    assert rec['learned']['protect']['wins'] == 0.
    assert rec['learned']['free']['wins'] == 1.
    assert rec['info']['stable_pairs'] == 1
    assert rec['info']['recurring'] == 384
    assert rec['info']['probability'] is None


def test_frequency_weighted_order():
    x = np.array([.5, .1, .5])
    assert order(x, np.array([2, 1, 0]), np.array([0, 0, 2])) == pytest.approx(1 / 3)
