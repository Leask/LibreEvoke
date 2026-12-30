import numpy as np
import pytest

from l4_kp_judge import cluster, diagnose, rotated, slates, wins


def panel():
    return [dict(topic='t', side=1, group='g', query=str(i),
                 positive=[i], negative=[1 - i]) for i in (0, 1)]


def test_no_rotation_to_new_topic_or_side():
    a, b = panel()
    assert rotated([a, b, dict(a, topic='v'), dict(b, side=-1)]) == [1, 0, 2, 3]
    assert rotated([a, dict(b, query=a['query'])]) == [0, 1]


def test_bootstrap_uses_groups_not_pairs():
    rows = panel()
    assert cluster([2, -1], rows) == [.5, .5, .5]
    rows[1]['group'] = 'new'
    assert cluster([2, -1], rows) == [.5, -1, 2]


def test_nets_and_ties():
    rows = panel()
    arms = dict(true=np.eye(2), wrong=1 - np.eye(2), tie=np.ones((2, 2)))
    report = diagnose(arms, rows)
    assert report['wrong']['repaired'] == 2 and report['wrong']['harmed'] == 0
    assert report['tie']['repaired'] == report['tie']['unchanged'] == 1
    assert report['tie']['true_minus'] == [.5, .5, .5]
    with pytest.raises(ValueError):
        wins(np.full((2, 2), np.nan), rows)


def test_measured_and_unjudged_slate():
    rows = panel()
    s = np.tile(np.arange(600), (2, 1))
    for slate in slates(dict(F=s, sae=s, bm25=-s), rows):
        assert {0, 1, 500, 590, 599}.issubset(slate)
        assert len(slate) == len(set(slate))
