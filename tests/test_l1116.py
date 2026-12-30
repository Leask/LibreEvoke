"""Check mass projection, sparse replay and linked aggregation."""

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

from l170_slack import adjust
from l1116_masssplit import average, project, rebuild, report


def test_project_clips_and_redistributes_only_within_document():
    row = np.repeat([0, 1], 3)
    mass = np.tile([1., 2., 1.], 2)
    m = np.array([.5, .5, 1.4, 1.5, 1.5, .6])
    y = project(row, mass, m, 1.)
    np.testing.assert_allclose(y, [5/6, 5/6, 1.5, 7/6, 7/6, .5])
    np.testing.assert_allclose(average(row, mass, y), 1.)
    np.testing.assert_allclose(project(row, mass, y, 1.), y)


def test_weighted_projection_matches_bisection():
    rng = np.random.default_rng(1116)
    row = np.repeat(np.arange(7), np.arange(1, 8))
    mass = rng.uniform(.1, 1., len(row))
    m = rng.uniform(.5, 1.5, len(row))
    for target in [.5, .51, .93, 1., 1.4, 1.5]:
        y = project(row, mass, m, target)
        lo, hi = np.full(7, -1.), np.ones(7)
        for _ in range(55):
            mid = (lo + hi) / 2
            v = np.clip(m + mid[row], .5, 1.5)
            lower = average(row, mass, v) < target
            lo[lower], hi[~lower] = mid[lower], mid[~lower]
        np.testing.assert_allclose(y, v, atol=1.e-10)


def test_reference_grid_and_training_only_scale():
    d = csr_matrix([[1., 1., 0., 1.], [0., 2., 3., 0.]])
    band = np.array([0, 0, 1, 2, 2])
    c = np.ones(9)
    c[:3] = [.75, 1.5, 1.25]
    pos = np.array([0, 1, -1, 2, 3])
    response = np.array([.9, -.9, .5, -.5])
    out, hp = rebuild(d, band, c, pos, response, [0, 0])
    assert hp['scale'] == pytest.approx(1.)
    expected, _ = adjust(d, band, c, pos, response)
    np.testing.assert_array_equal(out['slack'], expected.data)
    np.testing.assert_array_equal(out['scalar'], [1., 1., 1., 2.5, 3.75])
    assert np.all(out['slack_unit'] > 0.)


def test_component_then_link_and_ties():
    ix = np.arange(16).reshape(-1, 4)
    v = np.array([1., 0., 1., 0.] * 2 + [1., 1., 1., 0.] + [0., 1., 0., 1.])
    info = report(ix, np.array([1, 1, 2, 3]), np.array([0, 8, 8, 10]), {'test': v})
    w, p = info['arms']['test']
    np.testing.assert_allclose(w, [2, 1/3, .25])
    np.testing.assert_allclose(p, [1, 0., -.25])
