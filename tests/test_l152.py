"""Voting contribution checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l152_votes import NAMES, credit, subsets


def test_symmetric_interaction():
    x = {name: int(i == 7) * 3. for i, name in enumerate(NAMES)}
    assert credit(x) == dict(position=1., shape=1., field=1.)


def test_single_group():
    x = {name: 1. if i & 2 else 4. for i, name in enumerate(NAMES)}
    assert credit(x) == dict(position=0., shape=-3., field=0.)


def test_doc_prior_and_raw():
    role = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 2]])
    x = dict(subsets(np.array([0, 0, 3]), np.array([3., 1., 2.]), role, np.array([1., 3., 2.])))
    np.testing.assert_allclose(x['prior'], [1.5, 1.5, 2.])
    np.testing.assert_allclose(x['learned'], [1., 3., 2.])
    assert len(x) == 8
