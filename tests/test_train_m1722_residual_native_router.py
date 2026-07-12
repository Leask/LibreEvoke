from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'train_m1722_residual_native_router.py'
SPEC = importlib.util.spec_from_file_location('m1722_router', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_stable_top_positive_is_score_then_index_ordered() -> None:
    scores = np.asarray([0.5, 2.0, 2.0, 0.0, 1.0], dtype=np.float32)

    selected = MODULE.stable_top_positive(scores, 3)

    assert selected.tolist() == [1, 2, 4]


def test_residual_teacher_excludes_bm25_covered_document() -> None:
    dense_top = np.asarray([0, 1, 2], dtype=np.int32)
    bm25_top = np.asarray([0], dtype=np.int32)
    document_keys = np.asarray([[[0]], [[1]], [[2]]], dtype=np.int32)
    costs = np.asarray([1, 1, 1], dtype=np.int32)

    selected = MODULE.greedy_teacher_keys(
        dense_top,
        bm25_top,
        document_keys,
        costs,
        kind='residual',
        keys_per_group=3,
        read_budget=2,
    )

    assert {key for key, _utility in selected} == {1, 2}


def test_unified_evaluation_counts_bm25_and_semantic_recovery() -> None:
    pool = MODULE.DensePool(
        queries=np.asarray([[1.0, 0.0]], dtype=np.float32),
        documents=np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
            dtype=np.float32,
        ),
        candidates=np.empty((1, 0), dtype=np.int32),
        dense_top256=np.asarray([[0, 1, 2]], dtype=np.int32),
        query_ids=('q0',),
        document_ids=('d0', 'd1', 'd2'),
    )
    bm25 = MODULE.BM25Surface(
        indices=np.asarray([[0, -1, -1]], dtype=np.int32),
        scores=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        counts=np.asarray([1], dtype=np.int32),
    )
    document_keys = np.asarray([[[0]], [[1]], [[2]]], dtype=np.int32)
    key_scores = np.asarray([[0.0, 2.0, -1.0]], dtype=np.float32)

    result = MODULE.evaluate_key_scores(
        pool,
        bm25,
        document_keys,
        key_scores,
        keys_per_group=3,
        read_ratio=0.34,
    )

    assert np.isclose(result['unified_overlap_at_100'], 2.0 / 3.0)
    assert np.isclose(result['residual_recovery_at_100'], 0.5)
    assert np.isclose(result['semantic_posting_read_ratio'], 1.0 / 3.0)


def variant(
    *,
    selected_score: float,
    trained: bool = True,
) -> dict[str, object]:
    base = {
        'unified_overlap_at_100': 0.90,
        'unified_overlap_at_256': 0.84,
        'residual_recovery_at_100': 0.80,
        'residual_recovery_at_256': 0.78,
    }
    teacher = {
        'unified_overlap_at_100': 1.00,
        'unified_overlap_at_256': 0.96,
        'residual_recovery_at_100': 1.00,
        'residual_recovery_at_256': 0.98,
    }
    selected = {
        'unified_overlap_at_100': selected_score,
        'unified_overlap_at_256': 0.90,
        'residual_recovery_at_100': 0.91,
        'residual_recovery_at_256': 0.90,
    }
    return {
        'base': base,
        'teacher': teacher,
        'selected': selected,
        'selected_trained_checkpoint': trained,
        'capture_fraction': {
            'unified_overlap_at_100': 0.6,
            'unified_overlap_at_256': 0.5,
            'residual_recovery_at_100': 0.55,
            'residual_recovery_at_256': 0.6,
        },
    }


def test_decision_requires_residual_advantage_over_dense_control() -> None:
    residual = variant(selected_score=0.96)
    dense = variant(selected_score=0.94)

    decision, gate = MODULE.decide(residual, dense)

    assert decision == 'authorize_m1722b_full_residual_native_training'
    assert gate['beats_dense_control'] is True

    dense = variant(selected_score=0.97)
    decision, gate = MODULE.decide(residual, dense)
    assert decision == 'hold_residual_signal_below_scale_gate'
    assert gate['beats_dense_control'] is False
