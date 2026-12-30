"""Tests for signed finite token supervision."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l127_router import match
from l1173_sloteffect import center, choose, effects, prepare_hits, summary


def test_single_posting_changes_all_its_incident_sides():
    doc = csr_matrix([[1., 1., 0.], [1., 0., .5], [0., 1., 1.]])
    q = csr_matrix([[1., 1., 1.], [1., .5, .5]])
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0], [0, 2], [1, 2]])
    lex = np.array([0., .45, .35, 0., -.05, .35])
    terms = []
    for a, b in [([[0], [1]], [[1], [4]]), ([[0, 2], [1, 5]], [[1, 3], [4, 2]]),
                 ([[0, 3], [1, 2]], [[1, 2], [4, 5]])]:
        terms.append((np.array(a), np.array(b), np.array([[.5, .2], [.5, .8]])))
    sem = match(q, doc, keys)
    design, pos, delta = prepare_hits(q, doc, keys, np.zeros(len(keys), bool))
    y, _ = effects(design, delta, terms, sem, lex)
    assert np.any(y)
    for i, slot in enumerate(pos):
        for j, step in enumerate(delta):
            alt = doc.copy()
            alt.data[slot] += step[i]
            truth = summary(match(q, alt, keys) + lex, terms) - summary(sem + lex, terms)
            np.testing.assert_allclose(y[j, i], truth, atol=1.e-12)


def test_center_transpose_and_unmapped_skip():
    doc = csr_matrix([[1., 2., 1., 5.], [0., 2., 3., 0.]])
    token = np.array([0, 0, 1, -1, 2, 3])
    owner = np.array([0, 0, 1, 1])
    y = np.arange(48.).reshape(6, 8)
    mass, coef = center(doc, token, owner, np.arange(6), y)
    np.testing.assert_allclose(mass, [.75, .25, .4, .6])
    np.testing.assert_allclose(coef[:2].sum(0), 0., atol=1.e-12)
    np.testing.assert_allclose(coef[0], (y[0] + 2 * y[1] - 3 * y[2]) / 16)
    scores = np.ones((4, 8))
    scores[3, 0] = -1.
    slot, sign, _, agree = choose(doc, token, scores)
    assert slot.tolist() == [1, 5]
    assert sign.tolist() == [1, 1]
    assert agree.tolist() == [True, False]
