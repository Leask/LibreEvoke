"""Perfect reconstruction need not change the winner, even without rivals."""

import numpy as np
import pytest

from l4_abstain_target import audit


def test_target_feasibility_and_no_leakage():
    rows = [dict(positive=[0, 1], negative=[2], dev=False),
            dict(positive=[2], negative=[0, 1], dev=False),
            dict(positive=[0, 1, 2], negative=[], dev=False)]
    base = np.array([[1.6, 2.5, 2.], [2., 1., .5], [1., 1., 1.]])
    result = audit(rows, base, 1., np.zeros_like(base))
    assert result['cases'] == 2 and result['mixed_groups'] == 1
    assert result['flips'] == dict(human=1, relative=0, absolute=0, combined=0)
    assert result['within_auc'] == [.5, .5, .5]
    rows[0]['dev'] = True
    with pytest.raises(ValueError):
        audit(rows, base, 1., np.zeros_like(base))
