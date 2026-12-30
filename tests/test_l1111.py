"""Test length interventions and entry-direction diagnostics."""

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
from l1110_responsemap import alignment
from l1111_unitresponse import HEADS, choose, concentration, describe, mass, radial


def test_zero_rows_and_direction():
    y = np.array([[3., 4.], [0., 0.], [0., -1.], [8., 0.]])
    unit, swapped, length = radial(csr_matrix(y), np.random.default_rng(45))
    np.testing.assert_allclose(length, [5, 0, 1, 8])
    np.testing.assert_allclose(np.linalg.norm(unit.toarray(), axis=1) ** 2, [30, 0, 30, 30])
    np.testing.assert_allclose(np.sort(np.linalg.norm(swapped.toarray(), axis=1)), [0, 1, 5, 8])
    for x in [unit.toarray(), swapped.toarray()]:
        np.testing.assert_allclose(x[:, 0] * y[:, 1], x[:, 1] * y[:, 0])
        np.testing.assert_array_equal(np.sign(x), np.sign(y))


def test_effective_size_and_top_tie_break():
    chosen, v = concentration(np.ones(19))
    assert v['effective'] == pytest.approx(19)
    assert v['fraction'] == pytest.approx(2. / 19)
    assert chosen.tolist() == [0, 1]
    assert concentration(np.zeros(3))[1]['effective'] == 0.


def test_exit_specific_mass_and_covariance():
    u = np.array([0, 0, 1, 1])
    p = np.tile([1., 2., 2., 1.], (len(HEADS), 1))
    gold = p[0] + np.array([10., 10., -2., -2.])
    rows = [(0, alignment(z * p, gold, u)) for z in (1., -2.)]
    r = np.stack([mass(z * p, gold, u) for z in (1., -2.)])
    desc = describe(np.ones(4), r, rows)
    assert desc['raw']['independent'] == pytest.approx(0.)
    assert desc['raw']['covariance'] == pytest.approx(-.125)
    assert desc['raw']['top'][0] == pytest.approx(-.5)


def test_preserve_no_move_for_all_heads():
    p = choose(np.array([]), np.array([]), np.zeros((len(HEADS), 0)), None, None)
    assert not any(p.values()) and len(p) == len(HEADS) + 2
