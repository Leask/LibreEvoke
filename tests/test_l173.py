"""Same-grade comparison and loss checks."""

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

import torch

from l168_gate import contributions, features
from l173_ties import ARMS, auxiliary, fit


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_buckets():
    ids = np.arange(8)
    keys = np.c_[ids // 4, ids]
    grades = np.c_[keys, [1, 1, 1, .1, 1, 1, 1, 1]]
    family = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    mask = ids >= 6
    teacher = ids.astype(float)
    teacher[5] = np.nan
    a, b, t, stats = auxiliary(keys, grades, family, mask, teacher, 0)
    assert stats['pairs'] == 2 and stats['all_pairs'] == 3
    np.testing.assert_array_equal(a, [0, 1])
    np.testing.assert_array_equal(b, [2, 2])
    np.testing.assert_allclose(t['learned'] + t['reverse'], 1.)
    assert np.all(t['learned'] < .5)
    teacher[mask] *= -100.
    np.testing.assert_array_equal(auxiliary(keys, grades, family, mask, teacher, 0)[2]['shuffle'],
                                  t['shuffle'])


@pytest.mark.parametrize('arm', ARMS)
def test_no_held_training(arm):
    x, pos, f = setup()
    r = np.arange(6)
    keys = np.c_[r // 4, r]
    hit = r, r % 4, np.ones(6), x.data[r * 4 + r % 4]
    terms = contributions(x, pos, keys, hit)
    db = dict(ordinary=r.reshape(-1, 2), group=r // 4)
    held = r >= 4
    aux = auxiliary(keys, np.c_[keys, r % 2], r, held, r.astype(float), 4)
    base = np.array([1., 2., 3., 0., 2., 3.])
    a, _ = fit(f, terms, base, db, held, aux, arm, steps=4)
    base[held] *= -100.
    b, _ = fit(f, terms, base, db, held, aux, arm, steps=4)
    assert torch.equal(a, b) and a.abs().max() > 0.
