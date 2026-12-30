import numpy as np

from l4_axis_eval import interference, overlap, summarize, turnover
from l4_ps_encode import questions


def test_support_requires_same_row_and_active():
    main = dict(keys=np.array([[3, 4], [0, 7]]), weights=np.array([[1., 0.], [2., 3.]]))
    other = dict(keys=np.array([[3, 4, 6], [0, 3, 7]]))
    assert overlap(main, other).tolist() == [[True, False, False], [True, False, True]]


def test_unknown_promotion_and_new_losses():
    rows = questions([dict(claim='test', sides=[[0], [1]], group='a', dev=True)])
    base = np.zeros((3, 102))
    changed = base.copy()
    changed[:2, 2:] += 1.
    effects = interference(base, changed, rows)
    assert effects.shape == (1, 4)
    assert (effects[0, :2] == 0.).all()
    assert effects[0, 2] < 0 and effects[0, 3] == -1.
    assert turnover(base, changed, rows).tolist() == [0, 0, 2, 2]
    assert np.array_equal(interference(changed, base, rows), -effects)


def test_sign_control_must_lose_even_when_frozen_improves():
    data = {k: np.zeros((32, 7)) for k in ['F', 'T', 'X', 'sae', 'A', 'R']}
    data['H'] = np.ones((32, 7))
    assert summarize(data)['passed']
    data['R'] = data['H']
    assert not summarize(data)['passed']
