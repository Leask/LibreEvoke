"""Synthetic controls for L4.0b."""

from collections import Counter

import numpy as np
import pytest

from l4_judge import summarize, validate
from l4_panel import diagnose, shortlist, strata


def test_pinned_cache(tmp_path):
    root = tmp_path / '.cache' / 'huggingface'
    (root / 'trees').mkdir(parents=True)
    (root / 'trees' / 'pin.json').touch()
    validate(tmp_path, {}, 'pin')
    with pytest.raises(ValueError):
        validate(tmp_path, {})
    with pytest.raises(ValueError):
        validate(tmp_path, {}, 'wrong')
    (root / 'extra.py').touch()
    with pytest.raises(ValueError):
        validate(tmp_path, {}, 'pin')


def test_shortlist_excludes_nontraining():
    mask = np.arange(1500) % 2 == 1
    scores = np.arange(1500)
    item = dict(id='demo', marks={'13': {}, '11': {}})
    choices = shortlist((scores, -scores, scores), mask, item)
    assert {13, 11, 1499, 1497, 1301} <= set(choices)
    assert mask[choices].all()
    assert len(set(choices)) == len(choices)


def test_controls_preserve_marginals():
    raw = [(i, i, i % 2, [10, 20], [1, 2]) for i in range(12)]
    raw += [(20, 20, 1, [300, 20], [1, 2])]
    eligible, median = strata(raw)
    assert len(eligible) == 12 and median == 1.5
    assert Counter((x['stratum'], x['y']) for x in eligible) == Counter(
        (x['stratum'], x['control']) for x in eligible)
    assert any(x['y'] != x['control'] for x in eligible)
    assert strata(raw)[0] == eligible


def test_teacher_costs_broken_wins():
    pair = dict(marks={'0': dict(labels=[1]), '1': dict(labels=[0])})
    blank = dict(marks={'0': dict(labels=[0])})
    slates = [[0, 1]] * 3
    x = np.array([[1, 0], [0, 1], [0, 1]])
    frozen = np.array([[0, 1], [1, 0], [0, 1]])
    got = summarize([pair, pair, blank], slates, [x, 1 - x, x], frozen)
    assert not got['allow']
    assert got['improved'] == got['broken'] == got['harmed_perfect'] == 1
    assert got['true_minus']['F'][0] == 0
    assert got['null_max_median'] == 1
    got = summarize([pair, pair], slates[:2], [x, x], frozen[[0, 0]])
    assert got['allow']
    got = summarize([pair, pair], slates[:2], [x[[0, 0, 2]], x], frozen[[0, 0]])
    assert not got['allow']


def test_impossible_if_zero_query_key_is_best():
    q = dict(keys=np.array([[1, 2]]), weights=np.array([[1, 0]]))
    d = dict(keys=np.array([[1, 2], [1, 2]]), weights=np.array([[1, 9], [2, 0]]),
             spans=np.zeros((2, 2, 2), int))
    marks = {'0': dict(labels=[1], lengths=[1]), '1': dict(labels=[0], lengths=[1])}
    sae = np.array([[1., 2.]])
    _, info = diagnose(q, d, dict(frozen=sae, sae=sae, bm25=sae * 0), [dict(marks=marks)])
    assert info['wrong_pairs'] == 1 and info['individually_reachable'] == 0
