"""Regression checks for frozen training records and hybrid scoring."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1217_oddpair import ARMS, apply
from l1218_frozenhybrid import judge, student, transitions


def test_frozen_reproduces_source_encoder():
    rng = np.random.default_rng(1218)
    ids = np.stack([rng.permutation(120)[:64] for _ in range(10)])
    w = rng.uniform(.02, .2, (4, 64)).astype('e').astype(float)
    weights = {k: rng.normal(size=3) * .1 for k in ARMS}
    record = {k: dict(beta=v.tolist()) for k, v in weights.items()}
    old = apply(ids[4:], ids[:4], w, weights)[0]
    new = student(ids[4:], ids[:4], w, record)
    for k in (*ARMS, 'reverse'):
        assert np.array_equal(old[k], new[k])
    for move in new.values():
        assert np.array_equal(abs(move).sum(1), abs(old['full']).sum(1))
    assert (new['strong'] * w).sum() > 0.


def test_gate_checks_each_view_and_same_market_controls():
    low = [[1., .2, .3], [0., .0, .0]]
    high = [[2., .3, .4], [1., .1, .1]]
    refs = dict(live=low, soft=low, lexical=low, es_full=high, jp_full=high, es_rare=low)
    t = {k: dict(arms=dict(refs)) for k in ('dual', 'ordinary', 'agree')}
    assert all(judge(t, 'es').values())
    t['ordinary']['arms']['es_full'] = [[2., .3, .2]]
    t['dual']['arms']['es_rare'] = [low[0], high[1]]
    gate = judge(t, 'es')
    assert not gate['ordinary'] and not gate['es_rare'] and gate['agree']
    assert all(judge(t, 'jp').values())


def test_strict_ties_and_unique_links():
    rows = np.arange(12).reshape(3, 4)
    links = np.repeat([5, 5, 6], 4)
    before = np.array([2, 1, 2, 1, 2, 1, 1, 1, 0, 2, 0, 2])
    after = np.array([2, 1, 1, 1, 2, 1, 2, 1, 0, 2, 1, 1])
    assert transitions(rows, links, before, after) == dict(repaired=1, lost=1, links=1)
