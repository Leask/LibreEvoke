"""Nonliteral coordinates and cross-link votes."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1199_termbridge import average, design, effect, measure, transport


def test_minimal_replacement_repeats_without_verbatim_document_evidence():
    q = [set(s.split()) for s in ('red hat', 'blue hat', 'blue bag', 'red bag')]
    d = [set(s.split()) for s in ('red wine', 'blue sea', 'sea', 'wine')]
    x, p = design(q, d, [(0, 1), (2, 3)], [(0, 1), (2, 3)], [0, 1])
    assert p == dict(pairs=2, minimal=2, repeat=2, word=2)
    assert x.shape == (2, 4)
    assert np.allclose(x.toarray()[0], x.toarray()[1])


def test_self_link_exclusion_even_when_repeated():
    from scipy import sparse

    group = np.array([0, 0, 1, 2])
    link = np.array([0, 0, 1])
    ix, pool = average(group, link)
    x = sparse.csr_matrix([[1., 0.], [1., 0.], [0., 1.], [0., -1.]])
    votes, reach = transport(x, ix, pool)
    assert np.allclose(votes.sum(1), [0., 0., -1., -.5])
    assert reach.tolist() == [False, False, True, True]


def test_opposite_evidence_cancels_lexical_not_reverses():
    x = np.array([-1., -1., 1., 1., 0., 1.e-14])
    y = np.array([1., -1., -1., 1., 1., -1.])
    assert effect(x, y).tolist() == [.5, 0., -.5, 0., .5, -.5]


def test_empty_cross_link_signal_fails_even_on_perfect_baseline():
    _, pool = average(np.arange(5), np.arange(5))
    result, raw = measure(np.ones(5), np.zeros((5, 5)), pool, 4)
    assert not result['passed']
    assert result['lexical'] == 1.
    assert not raw['samples'].any()
