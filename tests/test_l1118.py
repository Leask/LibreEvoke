"""Check switch training, eligibility and sparse scoring."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1118_switches import (
    WORDS, choose, compile_cells, materialize, panels, permute, score, search,
)


def test_guard_differs_from_pooled_and_unguarded():
    ref = np.zeros(12)
    metrics = np.zeros((512, 12))
    metrics[14, 6:] = .1
    metrics[32, 6:] = .1
    metrics[13, 6:] = .3
    metrics[13, 0] = -.01
    metrics[11, 6:] = .2
    metrics[11, 1] = -.01
    assert choose(metrics, ref, 'free')['word'] == 13
    assert choose(metrics, ref, 'pooled')['word'] == 11
    assert choose(metrics, ref, 'guard')['word'] == 32
    metrics[:, 6] = 0.
    assert choose(metrics, ref, 'guard')['word'] == -1


def test_second_side_tie_and_link_weights():
    q = np.arange(16).reshape(-1, 4)
    db = dict(ordinary=q[:, :2], dual=q, group=np.repeat([0, 0, 1, 2], 4),
              links=np.array([0, 0, 1]))
    inputs = panels(db, {'agree': (q,)}, np.zeros(16, bool))
    v = np.array([1., 0., 1., 0.] * 2 + [1., 0., 0., 0., 0., 1., 0., 1.])
    got = score(v[:, None], inputs)[0]
    np.testing.assert_allclose(got[:6], [.75, 2/3, .5, .5, 1/3, .25])
    np.testing.assert_allclose(got[9:], [.125, 0., -.125])


def test_training_projection_and_discrete_scores():
    row = np.arange(4)
    codes = np.array([2, 7, 2, 8])
    hit = row, row, np.ones(4), np.ones(4)
    d = csr_matrix(np.diag([1., 2., 3., 4.]))
    s = csr_matrix(np.diag([4., 2., 1., 1.]))
    base, delta = compile_cells(hit, row, codes, d.data, s.data, 4, row == 3)
    assert base[3] == 0 and not delta[3].any()
    base, delta = compile_cells(hit, row, codes, d.data, s.data, 4, row < 0)
    one = np.ones((1, 3))
    inputs = dict(ordinary=(row[None, :2], one), dual=(row[None], one),
                  agree=(row[None], one))
    results = search(base, delta, np.zeros(4), inputs)
    assert len(np.unique(WORDS, axis=0)) == 512
    for k in range(512):
        x = materialize(d, s, codes, k)
        np.testing.assert_array_equal(results[k], score(x.data[:, None], inputs)[0])


def test_control_keeps_counts_per_item():
    x = np.arange(45) % 9
    y = permute(x, np.arange(0, 46, 5), 123)
    assert not np.array_equal(x, y)
    np.testing.assert_array_equal(np.sort(x.reshape(-1, 5)), np.sort(y.reshape(-1, 5)))
