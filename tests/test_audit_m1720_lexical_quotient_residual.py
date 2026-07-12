from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'audit_m1720_lexical_quotient_residual.py'
SPEC = importlib.util.spec_from_file_location('m1720_residual', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_hashed_tfidf_is_deterministic_and_normalized() -> None:
    texts = ['alpha alpha beta', 'beta gamma', '']
    first, diagnostics = MODULE.hashed_tfidf(texts, dimensions=32)
    second, _diagnostics = MODULE.hashed_tfidf(texts, dimensions=32)

    assert np.allclose(first.toarray(), second.toarray())
    norms = np.sqrt(np.asarray(first.multiply(first).sum(axis=1)).ravel())
    assert np.allclose(norms[:2], 1.0)
    assert norms[2] == 0.0
    assert diagnostics['mean_tokens'] == 5 / 3


def test_lexical_basis_produces_exact_orthogonal_decomposition() -> None:
    documents = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.9, 1.0],
        ],
        dtype=np.float32,
    )
    lexical, _diagnostics = MODULE.hashed_tfidf(
        ['alpha', 'alpha', 'beta', 'beta'],
        dimensions=8,
    )
    basis, basis_diagnostics = MODULE.fit_lexical_basis(
        documents,
        lexical,
        rank=2,
    )
    lexical_part, residual = MODULE.project_components(documents, basis)

    assert np.allclose(basis.T @ basis, np.eye(2), atol=1.0e-6)
    assert np.allclose(lexical_part + residual, documents, atol=1.0e-6)
    assert basis_diagnostics['orthogonality_max_error'] < 1.0e-5


def route_row(
    *,
    recovery: float,
    qrels_free: float,
    cub: float,
) -> dict[str, float]:
    return {
        'relevant_miss_recovery_micro': recovery,
        'dense_minus_bm25_recovery': qrels_free,
        'unified_candidate_upper_bound': cub,
        'posting_read_ratio_mean': 0.15,
    }


def dataset_row(name: str) -> dict[str, object]:
    quality = {'candidate_upper_bound': 0.98}
    return {
        'dataset': name,
        'structural': {
            'score_decomposition_max_error': 1.0e-7,
            'score_decomposition_overlap_at_100': 1.0,
            'raw_effective_rank': 10.0,
            'residual_effective_rank': 8.0,
            'raw_cluster_cosine': 0.50,
            'residual_cluster_cosine': 0.53,
        },
        'route_source': {
            'raw_dense': {'max_df_ratio': 0.01},
            'lexical_quotient': {'max_df_ratio': 0.01},
        },
        'routes': {
            'raw_dense_b15': route_row(
                recovery=0.80,
                qrels_free=0.80,
                cub=0.96,
            ),
            'lexical_quotient_b15': route_row(
                recovery=0.95,
                qrels_free=0.85,
                cub=0.98,
            ),
        },
        'references': {
            'exact_bge_dense': {'quality': quality},
            'reference_bm25': {
                'quality': {'candidate_upper_bound': 0.90}
            },
            'exact_lexical_quotient': {
                'relevant_miss_recovery_micro': 0.95,
                'unified_candidate_upper_bound': 0.98,
            },
        },
    }


def test_gate_requires_structure_and_complementarity() -> None:
    rows = [dataset_row(name) for name in ('a', 'b', 'c')]
    gates = MODULE.add_gates(rows)

    assert gates['evaluator_integrity']['pass']
    assert gates['residual_structure']['pass']
    assert gates['complementarity']['pass']
    assert MODULE.decide(gates) == (
        'authorize_m1720b_balanced_residual_codebook'
    )

    rows[0]['routes']['lexical_quotient_b15'][
        'relevant_miss_recovery_micro'
    ] = 0.20
    rows[1]['routes']['lexical_quotient_b15'][
        'relevant_miss_recovery_micro'
    ] = 0.20
    rows[0]['references']['exact_lexical_quotient'][
        'relevant_miss_recovery_micro'
    ] = 0.20
    rows[1]['references']['exact_lexical_quotient'][
        'relevant_miss_recovery_micro'
    ] = 0.20
    gates = MODULE.add_gates(rows)
    assert not gates['complementarity']['pass']
    assert not gates['exact_residual_capacity']['pass']
    assert MODULE.decide(gates) == (
        'stop_m1720_lexical_quotient_residual_source'
    )
