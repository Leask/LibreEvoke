"""Test query-local margin signals, discrete controls and independent ties."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1285_localchoice import decisions, expected, resample, table, utility


def test_cancellation_and_flat():
    q = np.array([[[1., 0., -1.]]])
    u = np.array([[[1., 2., 3.], [2., 4., 6.]]])
    h, n = np.array([[1, -1]]), np.ones((1, 2))
    np.testing.assert_array_equal(utility(q, u, h, n), [[[0, -1]]])
    np.testing.assert_array_equal(utility(q, u + 23, h, n), [[[0, -1]]])
    np.testing.assert_array_equal(utility(q, u * 0, h, n), [[[0, 0]]])


def test_independent_and_strict():
    state = np.array([[[8, 2], [0, 6]]], dtype=np.int8)
    np.testing.assert_array_equal(expected(state, np.zeros((1, 2))), [[.25, 0., 2.]])
    state[0, 1, 1] = 7
    np.testing.assert_array_equal(expected(state, np.zeros((1, 2))), [[.25, .25, 2.]])


def test_response_without_private_flip():
    state = np.array([[[2, 3], [0, 5]]], dtype=np.int8)
    signs = np.array([[[1, 1], [-1, 1]]])
    options, report = decisions(state, signs)
    assert report['disagreement'] == 1 and report['grade'] == 0
    assert report['response'] == report['margin_only'] == 2
    np.testing.assert_array_equal(options['human'], options['oracle'])


def test_reflection():
    state = np.array([[[2, 3], [0, 5]], [[4, 5], [1, 0]]], dtype=np.int8)
    signs = np.ones((2, 2, 2))
    a, b = table(state, signs, state[0, 0])
    c, d = table(state[:, ::-1], -signs, state[0, 0])
    np.testing.assert_array_equal(a, c)
    assert b == d


def test_resample_episodes():
    values = np.zeros((2, 7, 7, 3))
    values[0, :, 0, :2] = 1
    counts, lower = resample(values, 0, 64)
    np.testing.assert_array_equal(counts.sum(1), np.full(64, 7))
    np.testing.assert_array_equal(lower, np.full(4, 3.5))
