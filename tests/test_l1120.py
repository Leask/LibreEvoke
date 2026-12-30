"""Check nested exclusion, rotations and decision invariance."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1120_crossfit import check_split, decide, schedule, stitch


def test_schedule_and_exclusions():
    block = np.repeat(np.arange(5), 3)
    db = dict(block=block, group=block, links=np.arange(5))
    pairs = schedule(block, range(5))
    assert len(pairs) == len(set(pairs)) == 10
    assert len(schedule(block, [1])) == 4
    for pair in pairs:
        mask = check_split(db, np.column_stack([block, block]), pair)
        assert set(block[mask]) == set(pair)
    db['links'][0] = 4
    with pytest.raises((ValueError, RuntimeError, AssertionError), match='crossing'):
        check_split(db, np.column_stack([block, block]), [0, 1])


def test_seen_controls_have_same_fits_and_different_exposure():
    block = np.arange(5)
    for i in block:
        pairs = schedule(block, [i])
        models = {p: np.full((5, 11), sum(p) - i) for p in pairs}
        for step in [-1, 0, 1]:
            out = stitch(block, i, models, step)[:, 0]
            assert np.isnan(out[i])
            q = block[block != i]
            assert set(out[q]) == set(q)
            assert np.all((q == out[q]) == (step == 0))


def test_selector_cannot_read_outer_rows():
    rng = np.random.default_rng(1120)
    block = np.repeat(np.arange(5), 4)
    rows = np.arange(20).reshape(-1, 4)
    db = dict(block=block, group=block, links=np.arange(5),
              ordinary=rows[:, :2], dual=rows.copy(), sem=rng.normal(size=20))
    paired = {'agree': (rows.copy(),)}
    models = {p: rng.normal(size=(20, 11)) for p in schedule(block, [0])}
    before = decide(db, paired, 0, models)
    for v in models.values():
        v[:4] = np.nan
    db['sem'][:4] = np.nan
    db['dual'][0] = db['dual'][0, ::-1]
    paired['agree'][0][0] = paired['agree'][0][0, ::-1]
    assert before == decide(db, paired, 0, models)
