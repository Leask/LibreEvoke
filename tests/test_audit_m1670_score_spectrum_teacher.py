from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'audit_m1670_score_spectrum_teacher',
    SCRIPTS / 'audit_m1670_score_spectrum_teacher.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_stratified_indices_cover_min_median_and_max() -> None:
    scores = [8.0, 1.0, 5.0, 2.0, 7.0, 3.0, 6.0, 4.0]
    indexes = MODULE.stratified_negative_indices(scores, 3)
    assert len(set(indexes)) == 3
    selected = [scores[index - 1] for index in indexes]
    assert min(selected) == 1.0
    assert max(selected) == 8.0
    assert 4.0 in selected or 5.0 in selected


def test_selection_sources_are_deterministic() -> None:
    cross = np.asarray(
        [[10.0, 1.0, 8.0, 2.0, 7.0, 3.0, 6.0, 4.0, 5.0]]
    )
    legacy = MODULE.selection_indices(cross, 'legacy_first3')
    top = MODULE.selection_indices(cross, 'cross_top3')
    stratified = MODULE.selection_indices(cross, 'cross_stratified3')
    assert legacy.tolist() == [[0, 1, 2, 3]]
    assert top.tolist() == [[0, 2, 4, 6]]
    assert stratified.tolist() == [[0, 1, 7, 2]]


def test_range_coverage_measures_selected_negative_span() -> None:
    full = np.asarray([[10.0, 0.0, 2.0, 4.0, 8.0]])
    subset = np.asarray([[10.0, 0.0, 4.0, 8.0]])
    assert MODULE.range_coverage(full, subset) == 1.0
    narrow = np.asarray([[10.0, 2.0, 4.0, 4.0]])
    assert MODULE.range_coverage(full, narrow) == 0.25


def test_gate_requires_coverage_delta_and_pair_safety() -> None:
    validation = {
        'sources': {
            'legacy_first3': {
                'dense_sparse_cross': {'range_coverage': 0.60},
            },
            'cross_stratified3': {
                'dense_sparse_cross': {'range_coverage': 0.90},
            },
        },
        'full9': {
            'dense_sparse': {'pair_accuracy': 0.80},
            'dense_sparse_cross': {'pair_accuracy': 0.81},
        },
    }
    actual = MODULE.gate(validation)
    assert actual['authorize_paired_training'] is True
