"""Check physical assignment and private protection and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1238_opensignal import geometry
from l1240_physical import ARMS, changes, report


def test_oracle_cross_check_by_explicit_relocation():
    rng = np.random.default_rng(1240)
    ids = np.arange(64)
    w = rng.uniform(.1, .7, 64).astype('e').astype(float)
    raw = transfer(ids, w, w)[0]
    cap, fits = geometry(w, raw)
    picks = np.flatnonzero(fits)[:len(ARMS)]
    gap = rng.integers(-8, 9, (3, 64)).astype(float)
    step, margins, null, high, low = changes(ids, w, picks, gap)
    attempts = [gap @ (w + raw)]
    for j in np.flatnonzero(fits):
        for i in np.flatnonzero(raw):
            if abs(raw[i]) <= cap[j]:
                s = raw.copy()
                s[i], s[j] = s[j], s[i]
                attempts.append(gap @ (w + s))
    answers = np.stack(attempts)
    allowed = ((answers[:, 1:] > 0.) | (answers[0, 1:] <= 0.)).all(1)
    for i, v in enumerate((answers, answers[allowed]), 2):
        assert high[i] == v[:, 0].max() and low[i] == v[:, 0].min()
    assert ((step != raw).sum(1) == 2).all()
    assert np.array_equal(margins[2:], (w + step) @ gap.T)
    assert (null[:, 0] + null[:, 1] <= 1.).all()


def test_expected_wins_are_independent_side_products():
    margins = np.ones((2, 2 + len(ARMS), 3))
    z = np.ones((2, 4))
    draws = np.zeros((2, len(ARMS), 3))
    draws[:, :, 0] = .5
    s = report(margins, draws, z, z)
    for k in ARMS:
        assert s['matched'][k]['w'] == .25
        assert s['actual'][k]['repair'] == 0
