"""An empty action table cannot pass the L4.14 ranking gates."""

import numpy as np

from l4_abstain_eval import actions, comparison


def test_reachable_is_not_repaired():
    values = {k: np.ones((3, 7)) for k in ('F', 'E', 'T', 'P', 'W')}
    assert not comparison(values, 'E')['passed']
    base = np.array([[.9, 1., 1.2]])
    rows = [dict(positive=[0, 2], negative=[1], side=0)]
    action = actions(rows, base, np.ones_like(base), np.zeros_like(base))
    assert action['reachable'] == 1 and action['repair_correct'] == 0
    assert action['keep_correct'] == 1 and action['keep_active'] == 0
    change = np.array([[.4, .21, 0.]])
    action = actions(rows, base, np.ones_like(base), change)
    assert action['keep_correct'] == 0 and action['repair_correct'] == 1
