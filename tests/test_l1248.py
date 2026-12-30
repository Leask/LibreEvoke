"""Test cross-family query fitting and paired scoring."""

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
from l1248_halfcross import ARMS, contrast, cosine, estimate, row


def fixture():
    ids = np.arange(64)
    w = np.linspace(.15, .20, 64).astype('e').astype(float)
    return ids, w, transfer(ids, w, w)[0], np.eye(64)[:12]


def test_other_half_cannot_influence_training():
    g = np.arange(12) % 4
    a = row(*fixture(), g, 0)
    g[1::2] = 0
    b = row(*fixture(), g, 0)
    for k in ('steps', 'beta', 'predicted', 'observed'):
        assert np.array_equal(a[k][0], b[k][0])
    assert np.any(a['active'][1])
    assert not np.any(b['active'][1])
    assert np.array_equal(b['steps'][1][0], fixture()[2])


def test_undefined_metrics_do_not_create_a_gain():
    r = row(*fixture(), np.zeros(12, dtype=int), 0)
    assert (np.array(r['values']) == -1.).all()
    _, lower, ok = contrast(np.array([r['values']]))
    assert not ok and not any(lower.values())


def test_symmetric_transfer_and_ridge():
    x = np.eye(3)
    assert np.array_equal(estimate(x, x), .5 * x)
    assert cosine(x, 0. * x) == 0.
    v = np.zeros((8, 2, len(ARMS), 4))
    v[:, :, 0, 2:] = .5
    assert contrast(v)[2]
    v[:, :, 1, 3] = .5
    assert not contrast(v)[2]
