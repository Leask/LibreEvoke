"""Test stopping bounds and private protection."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1242_stopbound import counts, decide, fair, gate


def test_no_exchange_of_private_wins():
    m = np.array([[[-1, 1, 0], [1, 0, 1]], [[1, 0, 0], [1, 0, 1]]])
    assert decide(m, True)[1].tolist() == [0, 1]
    assert decide(m, False)[1].tolist() == [1, 1]
    assert fair(m) == dict(w=.5, p=.5, private=1.5)


def test_shared_zero_ties_and_stable_order():
    m = np.array([[[-1, 1, 1], [0, 0, 0]], [[-1, 0, 0], [-1, 0, 0]]])
    result, picks = decide(m, False)
    assert picks.tolist() == [1, 0]
    assert result == dict(w=0, l=0, p=0, private=0, repair=0, rescue=1)


@pytest.mark.parametrize('protect', [False, True])
@pytest.mark.parametrize('size', [2, 6, 7])
def test_extrema_by_enumeration(size, protect):
    rng = np.random.default_rng(1242)
    for _ in range(25):
        m = rng.integers(-1, 2, (2, size, 3))
        rows = []
        for a in m[0]:
            for b in m[1]:
                pair = np.stack([a, b])
                if not protect or not ((m[:, 0, 1:] > 0) & (pair[:, 1:] <= 0)).any():
                    rows.append(counts(pair))
        out, _ = decide(m, protect)
        for key in ('w', 'p'):
            assert out[key] == max(x[key] for x in rows)
        if size == 2 and not protect:
            for key, value in fair(m).items():
                assert value == np.mean([x[key] for x in rows])


def test_gate_requires_full_floor_retention_and_strict_wins():
    score = dict(w=17, p=9, private=13, repair=5)
    actual = dict(w=12, p=5, private=13)
    menus = dict(stop=dict(protected=score), bank=dict(free=score), first=dict(protected=score))
    report = dict(menus=menus, actual=dict(base=actual, raw=actual))
    ref = dict(wins=16.5, net=8.)
    assert all(gate(report, ref).values())
    assert not gate(report, dict(wins=17, net=8.))['stop']
    score['private'] -= 1
    assert not gate(report, ref)['stop']
    score.update(private=13, repair=4)
    assert not any(gate(report, ref).values())
