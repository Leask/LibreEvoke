from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'audit_m1721_clear_residual_factorability.py'
SPEC = importlib.util.spec_from_file_location('m1721_factorability', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rank_signal_uses_fixed_log_discount() -> None:
    matrix = MODULE.rankings_to_signal(
        [['d1', 'd2', 'missing']],
        {'d1': 0, 'd2': 1, 'd3': 2},
        depth=3,
    )

    assert matrix.shape == (1, 3)
    assert matrix[0, 0] == 1.0
    assert np.isclose(matrix[0, 1], 1.0 / np.log2(3.0))
    assert matrix[0, 2] == 0.0


def test_ridge_map_recovers_well_conditioned_linear_target() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(128, 6)).astype(np.float32)
    transform = rng.normal(size=(6, 4)).astype(np.float32)
    targets = features @ transform

    fitted, regularization = MODULE.ridge_map(
        features,
        targets,
        ratio=1.0e-8,
    )

    assert regularization > 0.0
    assert np.allclose(fitted, transform, atol=1.0e-5)


def test_rank_truncate_preserves_low_rank_matrix() -> None:
    rng = np.random.default_rng(8)
    left = rng.normal(size=(8, 3))
    right = rng.normal(size=(3, 7))
    matrix = (left @ right).astype(np.float32)

    truncated, _u, singular, _vt = MODULE.rank_truncate(matrix, 3)

    assert len(singular) == 3
    assert np.allclose(truncated, matrix, atol=1.0e-5)


def test_prediction_surface_accepts_locked_ranking_payload() -> None:
    teacher = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
    result = MODULE.evaluate_prediction(
        teacher,
        teacher=teacher,
        bm25_signal=np.zeros_like(teacher),
        target_rankings=[['d1', 'd2', 'd3']],
        dense_rankings_rows=[['d1', 'd2', 'd3']],
        bm25_rankings_rows=[['d2', 'd3', 'd1']],
        query_ids=['q1'],
        doc_ids=['d1', 'd2', 'd3'],
        qrels={'q1': {'d1': 1.0}},
        candidate_k=3,
    )

    assert result['target_overlap_at_100'] == 1.0
    assert result['quality']['recall_at_100'] == 1.0


def prediction_row(
    *,
    overlap: float = 0.96,
    recovery: float = 0.92,
    cosine: float = 0.80,
    cub: float = 0.98,
) -> dict[str, object]:
    return {
        'target_overlap_at_100': overlap,
        'dense_minus_bm25_recovery': recovery,
        'score_fit': {'cosine': cosine},
        'quality': {'candidate_upper_bound': cub},
        'target_quality': {'candidate_upper_bound': 1.0},
    }


def test_gate_distinguishes_lodo_failure() -> None:
    surfaces = [
        {
            'dataset': name,
            'free_rank32': prediction_row(),
            'document_projection': prediction_row(),
        }
        for name in ('a', 'b', 'c')
    ]
    lodo = [
        {'rank32_bilinear': prediction_row(overlap=0.90, recovery=0.85)}
        for _name in ('a', 'b', 'c')
    ]
    gates = MODULE.add_gates(surfaces, lodo)
    assert MODULE.decide(gates) == 'authorize_m1722_balanced_residual_source'

    lodo[0]['rank32_bilinear'] = prediction_row(
        overlap=0.50,
        recovery=0.40,
        cosine=0.20,
        cub=0.50,
    )
    lodo[1]['rank32_bilinear'] = lodo[0]['rank32_bilinear']
    gates = MODULE.add_gates(surfaces, lodo)
    assert MODULE.decide(gates) == 'stop_m1721_lodo_unobservable'
