"""Check restricted refit and out-of-sample effect estimators."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1246_intervene import ARMS as ORIGINAL, metrics
from l1247_interaction import ARMS, REPS, alignment, bootstrap, effect, fit, gate, table_metrics


def fixture():
    rng = np.random.default_rng(1247)
    x = rng.normal(size=(32, 63, 7))
    x[:, :, 4] += x[:, :, 0]
    y = x[:, :, 4:5]
    return x, y, dict(gram=x.transpose(0, 2, 1) @ x / 63.,
                      rhs=x.transpose(0, 2, 1) @ y / 63., utility=y)


def test_refit_is_not_deletion():
    x, y, rows = fixture()
    params = fit(rows)
    assert params['refit'][0] > params['delete'][0]
    assert not params['refit'][4:].any()
    assert not params['delete'][4:].any()
    obs = effect(params, rows)
    for j, b in enumerate(params.values()):
        direct = (y[:, :, 0] ** 2 - (y[:, :, 0] - x @ b) ** 2).mean(1)
        np.testing.assert_allclose(obs[:, j], direct)
    np.testing.assert_allclose(obs[:, 3], obs[:, 0] - obs[:, 2])


def test_paired_resampling_and_angular_identity():
    x, y, rows = fixture()
    m = fit(rows)
    a = alignment(dict(a=m, b=m), dict(a=rows, b=rows))
    np.testing.assert_allclose(list(a.values()), 1.)
    v = effect(m, rows)
    result = bootstrap(v, 123)
    assert result['valid'] == REPS
    assert result == bootstrap(v, 123)
    assert result['estimates']['increment'][1] > 0.


def test_two_metrics_required_to_isolate_harm():
    base = dict(wins=1, net=1, private=1, pair=.5, head=.5)
    scores = dict(base=base, raw=base, full=base, refit=dict(base, pair=.6))
    stats = dict(estimates=dict(increment=[-.3, -.4, -.2]))
    assert not gate(scores, stats)['harms']
    scores['refit']['head'] = .6
    assert gate(scores, stats)['harms']
    assert not gate(scores, stats)['passed']


def test_exact_replay_of_control_columns():
    control = ('base', 'raw', 'reflect', 'idf', 'flip')
    rng = np.random.default_rng(1247)
    for n in range(8, 49):
        grade = rng.integers(4, size=n)
        old = rng.normal(size=(n, len(ORIGINAL)))
        new = rng.normal(size=(n, len(ARMS) - 1))
        for k in control:
            new[:, ARMS.index(k)] = old[:, ORIGINAL.index(k)]
        before, after = metrics(old, grade), table_metrics(new, grade)
        for k in control:
            assert np.array_equal(before[ORIGINAL.index(k)], after[ARMS.index(k)])
