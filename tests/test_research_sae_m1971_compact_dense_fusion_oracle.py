from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'research_sae_m1971_compact_dense_fusion_oracle',
    SCRIPTS / 'research_sae_m1971_compact_dense_fusion_oracle.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_positive_top_indices_excludes_zero_fillers() -> None:
    scores = np.asarray([0.0, 0.2, 0.4, 0.0], dtype=np.float32)
    assert MODULE.positive_top_indices(scores, top_k=4).tolist() == [2, 1]


def test_minmax_matches_native_constant_contract() -> None:
    assert MODULE.minmax(np.asarray([4.0, 4.0])).tolist() == [1.0, 1.0]
    actual = MODULE.minmax(np.asarray([2.0, 4.0, 3.0]))
    assert np.allclose(actual, [0.0, 1.0, 0.5])


def test_fixed_hybrid_sums_independent_source_normalization() -> None:
    semantic = MODULE.SourceRows(
        rankings=(np.asarray([3, 1], dtype=np.int64),),
        scores=(np.asarray([2.0, 1.0], dtype=np.float32),),
    )
    lexical = MODULE.SourceRows(
        rankings=(np.asarray([1, 2], dtype=np.int64),),
        scores=(np.asarray([4.0, 2.0], dtype=np.float32),),
    )
    candidates, scores = MODULE.fixed_hybrid_rows(semantic, lexical)
    assert candidates[0].tolist() == [1, 2, 3]
    assert np.allclose(scores[0], [0.5, 0.0, 1.0])


def test_dense_correction_is_bounded_by_fixed_weight() -> None:
    baseline = [np.asarray([0.5, 0.0, 1.0], dtype=np.float32)]
    dense = [np.asarray([0.2, 0.7, 0.4], dtype=np.float32)]
    actual = MODULE.corrected_score_rows(baseline, dense, weight=0.25)
    assert np.allclose(actual[0], [0.5, 0.25, 1.1])


def test_protected_head_is_fixed_while_tail_can_change() -> None:
    candidates = [np.asarray([10, 11, 12, 13], dtype=np.int64)]
    baseline = [np.asarray([4.0, 3.0, 2.0, 1.0], dtype=np.float32)]
    correction = [np.asarray([0.0, 0.0, 0.0, 10.0], dtype=np.float32)]
    rankings = MODULE.corrected_rankings(
        candidates,
        baseline,
        correction,
        weight=5.0,
        protected_head=2,
        top_k=4,
    )
    assert rankings[0].tolist() == [10, 11, 13, 12]
