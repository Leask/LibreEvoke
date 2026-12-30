"""Expanding the corpus must not change which documents were judged."""

import numpy as np
import pytest

from l4_switch_audit import remap


def test_convert_local_label_ids_to_original_order():
    old = dict(positive=[0, 2], negative=[1], dev=False)
    mask = np.array([False, True, False, True, True])
    row = remap([old], mask)[0]
    assert row == dict(positive=[1, 4], negative=[3], dev=False)
    assert old['positive'] == [0, 2]
    with pytest.raises(ValueError, match='Expected fit'):
        remap([dict(old, dev=True)], mask)
