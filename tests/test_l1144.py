"""Check fixed score application and strict direction gates."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1144_fixedmix import changes, combine, permute, screen


def test_permute_within_question():
    q = np.tile([9, 3, 5], 12)
    values = np.arange(len(q))
    y = permute(q, values)
    assert not np.array_equal(y, values)
    assert np.array_equal(y, permute(q, values))
    for i in np.unique(q):
        assert np.array_equal(np.sort(y[q == i]), values[q == i])


def test_raw_weights_only():
    scores = np.array([1., 2.])
    rows = {d: dict(weights=[1., w], model=dict(rms=[4., 2.], standardized=[4., 2. * w]))
            for d, w in [('a_to_b', .5), ('b_to_a', 1.)]}
    y = combine(scores, scores, -scores, rows)
    assert np.array_equal(y['a'], 1.5 * scores)
    assert np.array_equal(y['null_b'], np.zeros(2))
    rows['a_to_b']['weights'][1] = 2.
    with pytest.raises(ValueError):
        combine(scores, scores, -scores, rows)


def test_strict_recovery_and_loss():
    rows = np.arange(8).reshape(2, 4)
    base = np.array([1, 0, 1, 0, 2, 2, 1, 0])
    now = np.array([1, 1, 1, 0, 2, 1, 1, 0])
    changeset = changes(rows, dict(soft=base, teacher=now, a=base, b=now))
    assert changeset['teacher'] == [1, 1] and changeset['a'] == [0, 0]


def test_net_direction_and_linked_retention():
    x = {k: [[1., .4, .4], [1., .4, .4]] for k in ('lexical', 'hard', 'soft', 'null_a')}
    d = dict(arms=dict(x, a=[[2., .6, .6], [2., .6, .4]]))
    a = dict(arms=dict(x, a=[[1., .4, .3], [1., .2, .4]]))
    panel = dict(dual=d, agree=a, ordinary=a)
    assert not any(screen(panel, 'a').values())
    d['arms']['a'][1][-1] = .45
    a['arms']['a'][0][-1] = .4
    assert all(screen(panel, 'a').values())
