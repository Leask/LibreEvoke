"""Distinguish episode normalization, exposure masks and label signs."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1223_flipbudget import directions
from l1224_netvote import decide, train


def fixtures():
    m = np.ones((4, 13, 2, 2, 2))
    m[0, 0, :, 1] = [-.5, 8.]
    m[1, :4, :, 1] = -1.
    m[2, :, 0, 1] = -1.
    return m, np.ones((4, 13))


def test_episode_contribution_and_mask():
    m, s = fixtures()
    b, r, x = train(m, s)
    assert r['full']['rows'] == 2
    assert np.array_equal(abs(x['votes_full']).sum(1), [1., 1., 0., 0.])
    assert x['votes_full'][0, 0] == 1 and x['votes_masked'][0, 0] == -1
    assert not x['flip'].sum()
    u = directions()
    expected = u[0] + u[:4].mean(0)
    assert np.allclose(b['full'], expected / np.linalg.norm(expected))
    assert not np.allclose(b['pool'], b['full'])


def test_reversing_labels_negates_direction_not_exposure():
    m, s = fixtures()
    b, _, x = train(m, s)
    c, _, y = train(-m, -s)
    for k in b:
        assert np.allclose(b[k], -c[k])
        assert np.array_equal(x['votes_' + k], -y['votes_' + k])


def test_zero_signal_cannot_qualify():
    m, s = fixtures()
    _, stats, _ = train(abs(m), s)
    result = dict(learned=stats, scores=dict(base=dict(wins=0, net=0, private=1),
                                            full=dict(wins=1, net=1, private=1)))
    decide(result)
    assert not result['passed'] and not result['gate']['direction']
