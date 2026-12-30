"""Test held supervision isolation and correction projections."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1256_coactrank import ARMS, fields, row


def test_projector_and_complement_and_isolation():
    rng = np.random.default_rng(7)
    teacher = rng.normal(size=(2, 8, 64))
    u, _ = np.linalg.qr(rng.normal(size=(2, 4, 64, 10)))
    a, energy = fields(teacher, u)
    for t, k in ((2, 10), (6, 11)):
        np.testing.assert_allclose(a[:, t] + a[:, k], a[:, 0] + a[:, 1], atol=1.e-12)
        np.testing.assert_allclose(energy[:, t - 1] + energy[:, k - 1], energy[:, 0])
    keys = np.arange(64)
    w = rng.uniform(.1, .3, 64).astype('e').astype(float)
    raw = transfer(keys, w, w)[0]
    docs = rng.normal(size=(12, 64))
    grade = np.arange(12) % 4
    ref = row(keys, w, raw, docs, grade, u, teacher)
    grade[1::2] = 0
    teacher[1] *= -1.
    other = row(keys, w, raw, docs, grade, u, teacher)
    assert np.array_equal(ref['steps'][0], other['steps'][0])
    assert len(ref['steps'][0]) == len(ARMS) == 14


def test_null_correction():
    t = np.ones((2, 8, 64))
    u = np.broadcast_to(np.eye(64)[:, :10], (2, 4, 64, 10))
    a, energy = fields(t, u)
    assert not energy.any() and (a == 1.).all()
