"""Check the partial regression, role controls and singleton budget."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1291_roleview import features
from l1292_rolerank import RIDGE, extra, learn, normalize, permute, policy


def sample():
    rng = np.random.default_rng(81)
    rows = 10
    ids = np.stack([rng.choice(1024, 64, replace=False) for _ in range(rows)])
    x = normalize(rng.normal(size=(rows, 64, 7)), 1)[0]
    y = rng.normal(size=(rows, 2, 64))
    y[0, 1] = 0.
    v = rng.random(size=(rows, 4, 64))
    z = extra(ids, v, features(v, x)[0])
    return ids, x, y, z


def test_joint_fit():
    _, x, y, z = sample()
    params = learn(x, z, y)
    a, mask = normalize(y, -1)
    target = a[mask].ravel()
    for i in range(3):
        design = np.concatenate([x, z[:, :, i:i + 1]], axis=2)
        m = np.repeat(design[:, None], 2, axis=1)[mask].reshape(-1, 8)
        b = np.linalg.solve(m.T @ m + len(m) * RIDGE * np.eye(8), m.T @ target)
        np.testing.assert_allclose(np.r_[params['signed'], params['coeff'][i]], b, atol=1.e-11)


def test_null_and_permutation():
    ids, _, _, z = sample()
    assert not extra(ids, np.ones((10, 4, 64)), z[:, :, :3]).any()
    p = np.arange(64)[::-1]
    np.testing.assert_array_equal(permute(ids[:, p], z[:, p, 0]), z[:, p, -1])
    np.testing.assert_array_equal(np.sort(z[:, :, -1]), np.sort(z[:, :, 0]))


def test_single_query():
    ids, x, y, z = sample()
    rows = dict(qi=ids, qw=np.full_like(ids, .125, dtype=float))
    params = learn(x, z, y)
    steps, _ = policy(rows, x, z, params)
    one = {k: v[2:3] for k, v in rows.items()}
    solo, _ = policy(one, x[2:3], z[2:3], params)
    for name, d in steps.items():
        np.testing.assert_array_equal(d[2:3], solo[name])
        if name != 'base':
            np.testing.assert_equal(abs(d).sum(1), abs(steps['raw']).sum(1))
