"""All-pair comparison and loss checks."""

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
from l180_slate import ARMS, labels, fit


def setup():
    x = csr_matrix(np.tile([1., 2., 3., 4.], (6, 1)).astype('f'))
    pos = np.arange(24)
    pos[-1] = -1
    owners = np.arange(23) // 4
    h = np.random.default_rng(168).normal(size=(23, 64)).astype('e')
    return x, pos, features(x, pos, owners, h, 'cpu')


def test_all_pairs_and_controls():
    ids = np.arange(8)
    keys = np.c_[ids // 4, ids]
    grade = np.array([3, 0, 2, 3, 0, -1, 1, 3])
    family = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    mask = ids >= 6
    teacher = ids.astype(float)

    def targets():
        return labels(keys, grade, family, ids // 4, mask, teacher, 2. * teacher,
                      -teacher, 0)

    i, j, mass, t, info = targets()
    assert info['pairs'] == 5 and info['ties'] == 1 and info['within_family'] == 1
    np.testing.assert_array_equal(i, [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(j, [2, 3, 2, 3, 3])
    np.testing.assert_array_equal(t['human'], [1., .5, 0., 0., 0.])
    np.testing.assert_allclose(mass, .2)
    np.testing.assert_allclose(t['learned'], t['dense'])
    np.testing.assert_allclose(t['learned'] + t['qwen'], 1.)
    teacher[mask] *= -100.
    teacher[5] = np.nan
    grade[:4] = [1, 2, 3, 0]
    for arm in set(ARMS) - {'human'}:
        np.testing.assert_array_equal(targets()[3][arm], t[arm])


@pytest.mark.parametrize('arm', ARMS)
def test_no_held_training(arm):
    x, pos, f = setup()
    r = np.arange(6)
    keys = np.c_[r // 4, r]
    hit = r, r % 4, np.ones(6), x.data[r * 4 + r % 4]
    terms = contributions(x, pos, keys, hit)
    held = r >= 4
    v = r.astype(float)
    aux = labels(keys, r % 2, r, r // 4, held, v, v, v, 4)
    base = np.array([1., 2., 3., 0., 2., 3.])
    a, _ = fit(f, terms, base, held, aux, arm, steps=4)
    base[held] *= -100.
    b, _ = fit(f, terms, base, held, aux, arm, steps=4)
    assert torch.equal(a, b) and a.abs().max() > 0.
