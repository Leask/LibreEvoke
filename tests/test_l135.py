"""Decision polarity checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l135_run import breakdown, certificate, polarity


def test_tie_neutral_and_wrong_reversal():
    x = np.array([[1., 2.], [1., 0.], [-1., -1.], [1., -1.]])
    y = polarity(x)
    assert y.tolist() == [[1, 1, 1], [0, 0, 0], [0, 1, -1], [0, 0, 0]]
    report = breakdown(y, y, np.arange(4), np.arange(4))
    assert report['common'] == 2
    assert report['polar']['mean'] == 0.


def test_agreement_includes_wrong_orders():
    a = np.array([1, 1, 0, -1, -1, 0])
    b = np.array([1, 0, 1, 1, -1, 0])
    s = certificate(a, b, np.zeros(6), np.arange(6), np.arange(6))
    assert s['agree']['n'] == 2
    assert s['agree']['right'] == 1
    assert sum(v['n'] for v in s.values()) == 6
