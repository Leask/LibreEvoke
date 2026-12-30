"""A single document code must respect all its requests."""

import numpy as np
import pytest

from l4_doc_witness import bounds, common, use_units


def test_per_posting_not_per_query():
    a = np.array([[1., 1.], [0., 0.], [1., 0.]]) / 127.
    cap = np.array([127, 127], np.int8)
    limits = np.array([np.inf, 0., 0.])
    optimal = use_units(a, cap, limits, 0, .7)
    assert optimal.tolist() == [0, 89]
    assert not common(a, cap, limits, 0, .7).any()
    assert not use_units(a, cap, limits, 0, 1.1).any()


def test_int8_capacity_and_scalar():
    a = np.array([[1., .5], [0., 0.]]) / 127.
    cap = np.array([1, 127], np.int8)
    limits = np.array([np.inf, 0.])
    assert common(a, cap, limits, 0, .5).any()
    assert use_units(a, cap, limits, 0, .5).any()
    assert not use_units(a, cap, limits, 0, .51).any()


def test_other_claim_retention_limit():
    rows = [dict(positive=[0], negative=[1]), dict(positive=[1], negative=[0]), {}]
    f = np.array([[1., 0., .6], [2., 1., 1.2], [0., 0., 0.]])
    limit, owners = bounds(rows, f)
    assert owners == {0: 0, 1: 1}
    assert limit[0, 1] == 0 and np.isinf(limit[1, 2])
    assert limit[0, 2] == pytest.approx(.3999)
    with pytest.raises(ValueError):
        bounds(rows * 2, np.vstack([f, f]))
