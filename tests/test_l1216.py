"""Check exclusion, feature centering, matched storage and target isolation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import basis, companions, experiment, transfer


def test_training_omits_peer():
    ids = np.array([np.arange(64), np.arange(64), np.arange(1, 65), np.arange(64, 128)])
    x = companions(ids, ids, True)
    assert np.array_equal(x[0], companions(ids[:1], ids[2:], False)[0])
    assert np.array_equal(x[0, 0], [0., 0.])
    assert np.array_equal(x[0, 1], [1., 62. / 126.])


def test_prediction_is_not_transductive():
    bank = np.array([np.arange(64), np.arange(1, 65)])
    questions = np.array([np.arange(10, 74), np.arange(64)])
    raw = companions(questions, bank, False)
    assert np.array_equal(raw[0], companions(questions[:1], bank, False)[0])
    w = np.tile(np.arange(1, 65, dtype=float), (2, 1))
    f = basis(w, raw)
    for x in f.values():
        assert np.max(abs((x * w[:, :, None]).sum(1))) < 1.e-9
    assert not f['frequency'][:, :, 2].any()


def test_priority_independent_budget():
    rng = np.random.default_rng(21)
    for _ in range(20):
        w = rng.uniform(.01, 2., 64).astype('e').astype(float)
        x, _ = transfer(np.arange(64), w, rng.normal(size=64))
        y, ties = transfer(np.arange(64), w, np.ones(64))
        assert ties and abs(x).sum() == abs(y).sum()
        assert not x.sum()
        assert np.array_equal(w + x, (w + x).astype('e'))


def test_target_values_cannot_enter_actions():
    rng = np.random.default_rng(362)

    def fixture():
        return dict(qi=np.stack([rng.permutation(96)[:64] for _ in range(8)]),
                    qw=rng.uniform(.1, 2., (8, 64)).astype('e').astype('f'),
                    di=np.tile(np.arange(96), (40, 1)),
                    dw=rng.uniform(.1, 2., (40, 96)).astype('e').astype('f'),
                    labels=np.ones((8, 2)), target=np.ones(4))

    a, b = fixture(), fixture()
    _, first = experiment(a, b)
    b['dw'] *= .5
    b['target'] *= -1
    b['labels'] *= -1
    _, second = experiment(a, b)
    for k, v in first.items():
        if k.startswith('step_'):
            assert np.array_equal(second[k], v)
