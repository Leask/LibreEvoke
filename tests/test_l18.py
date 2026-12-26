"""L1.8: information boundaries, margin projection, shared error accounting."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l18_eval import consensus, preference, rescue
from l18_features import features, field
from l18_capacity import cost, objective
from l18_review import prefix
from l18_swap import intervene
from l18_ridge import GAP, arms, columns, moments, score, solve


def test_margin_covariance_equals_pairwise():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(4, 5, 3))
    y = rng.normal(size=(4, 5))
    mask = np.arange(5) < np.array([5, 3, 1, 0])[:, None]
    cov, vec = moments(x, y, mask)
    weights = rng.normal(size=3)
    scale = np.sqrt(np.mean([y[i, mask[i]].var() for i in (0, 1)]))
    pair = []
    for i in (0, 1):
        r = x[i, mask[i]] @ weights - y[i, mask[i]] / scale
        pair.append(.5 * np.mean((r[:, None] - r[None, :]) ** 2))
    assert np.mean(pair) == pytest.approx(1. + weights @ cov @ weights - 2 * weights @ vec)


def test_privileged_score_absent_at_inference():
    data = {k: np.zeros((1, 4, 1)) for k in ('x', 'local', 'attributes', 'bullets')}
    for name, spec, kind in arms(True):
        if 'Q' in name:
            assert kind == 'H'
            with pytest.raises(KeyError):
                columns(data, spec)
        else:
            assert 'Q' not in spec
            assert columns(data, spec).shape[-1] == len(spec)
    assert all('A' not in spec and 'B' not in spec for _, spec, _ in arms(False))


def test_mask_and_amplitude():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(16, 20, 4))
    b, y, t = x[:, :, 0], x[:, :, 1].copy(), x[:, :, 2]
    mask = rng.random(size=b.shape) < .3
    for kind in ('H', 'HT', 'T', 'HB'):
        model, _ = solve(x, y, mask, b, t, kind)
        r = score(x, model)
        assert 2 * r.var(axis=1).mean() == pytest.approx(GAP ** 2)
        alt = np.where(mask, y, 100.)
        other, _ = solve(x, alt, mask, b, t, kind)
        assert np.allclose(r, score(x, other))


def test_text_evidence():
    assert features(['washer', '12', 'mm'], 'washer 12 mm')[6] == 1.
    assert features(['washer', '12', 'mm'], '12 mm washer')[6] == .5
    assert features(['washer', '12', 'mm'], 'washer 13 mm')[6] < 1.
    assert features(['charger'], 'chargers')[2] > 0.
    assert features([], '') == [0.] * 8
    assert field(['blue', 'chair'], 'blue', {'chair'})[1] == .5
    assert field(['blue', 'chair'], 'blue', {'blue', 'chair'})[1] == 0.


def test_shared_error_gain_and_damage():
    ids = np.tile(np.arange(20), (2, 1))
    y = np.zeros_like(ids, dtype='d')
    y[0, 1], y[1, 0] = 1., 1.
    ds = dict(gains=y, ideal=np.ones(2), judged=ids < 2, start=-ids * .1)
    counts, info = consensus(ds, preference(ids), preference(ids))
    assert counts['wrong'] == counts['right'] == 1
    ids[:, :2] = [1, 0]
    result = rescue(info, ids)
    assert result['fixed'] == result['harmed'] == 1
    assert result['opportunity'] == pytest.approx(result['damage'])


def test_exchange_keeps_title_and_query_matches():
    src = ['12-mm  wash BLACK  blue', 'white black   screws']
    within, across, n, total = intervene('black 12', src, 18)
    assert (n, total) == (4, 7)
    for original, altered in zip(src, within):
        assert sorted(original.split()) == sorted(altered.split())
    for texts in (within, across):
        assert texts[0].startswith('12-mm  ')
        assert ' BLACK  ' in texts[0] and ' black   ' in texts[1]


def test_prefix_does_not_read_tail_or_change_its_order():
    ids = np.arange(20)[None, :]
    rank = prefix(ids, np.arange(5)[None, :], 5)
    assert np.array_equal(rank[:, :5], ids[:, 4::-1])
    assert np.array_equal(rank[:, 5:], ids[:, 5:])


def test_nonlinear_risk_matches_linear_moments():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(4, 5, 2))
    mask = np.arange(5) < np.array([5, 3, 1, 0])[:, None]
    y = rng.normal(size=mask.shape)
    cov, vec = moments(x, y, mask)
    w = np.array([.5, -.7])
    target = objective(mask, y)
    risk = cost(torch.tensor(x @ w), *target)
    assert risk.item() == pytest.approx(1. + w @ cov @ w - 2. * w @ vec)
