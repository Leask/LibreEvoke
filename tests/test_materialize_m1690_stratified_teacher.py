from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'materialize_m1690_stratified_teacher.py'
)
SPEC = importlib.util.spec_from_file_location('m1690_stratified', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_stratified_indices_are_distinct_and_cover_endpoints() -> None:
    scores = [float(value) for value in range(100)]
    result = MODULE.stratified_indices(scores, 8)
    assert len(result) == 8
    assert len(set(result)) == 8
    assert result[0] == 0
    assert result[-1] == 99


def test_score_range_coverage_is_one_for_endpoints() -> None:
    full = np.asarray([[0.0, 1.0, 2.0, 3.0]])
    selected = np.asarray([[0.0, 3.0]])
    assert MODULE.score_range_coverage(full, selected) == 1.0
