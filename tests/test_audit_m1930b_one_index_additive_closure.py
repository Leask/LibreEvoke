from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from scripts.audit_m1930b_one_index_additive_closure import (
    alignment_order,
    balanced_prune_rows,
    load_semantic_identity,
    rank_sparse_row,
    topk_rows,
    validate_bm25_replay,
)


def test_topk_rows_keeps_largest_values_per_row() -> None:
    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [0.1, 0.9, 0.3],
                [0.0, 0.2, 0.8],
            ],
            dtype=np.float32,
        )
    )
    result = topk_rows(matrix, 1).toarray()
    np.testing.assert_allclose(
        result,
        np.asarray([[0.0, 0.9, 0.0], [0.0, 0.0, 0.8]]),
    )


def test_balanced_prune_meets_exact_budget_without_starving_rows() -> None:
    matrix = sparse.csr_matrix(
        np.asarray(
            [
                [0.1, 0.9, 0.3],
                [0.7, 0.2, 0.8],
                [0.4, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    result = balanced_prune_rows(matrix, 5)
    assert result.nnz == 5
    assert np.diff(result.indptr).tolist() == [2, 2, 1]
    assert result[0, 1] == np.float32(0.9)
    assert result[1, 2] == np.float32(0.8)


def test_rank_sparse_row_uses_score_then_document_id() -> None:
    row = sparse.csr_matrix(
        np.asarray([[0.5, 0.7, 0.7, 0.0]], dtype=np.float32)
    )
    assert rank_sparse_row(row, ['d', 'c', 'b', 'a'], 3) == [
        'b',
        'c',
        'd',
    ]


def test_native_replay_treats_two_empty_rankings_as_equal() -> None:
    metrics = {
        'ndcg_at_10': 0.0,
        'map_at_100': 0.0,
        'recall_at_100': 0.0,
        'mrr_at_20': 0.0,
        'candidate_upper_bound': 0.0,
    }
    result = validate_bm25_replay(
        {'q': []},
        {'q': []},
        replay_metrics=metrics,
        native_metrics=metrics,
        query_ids=['q'],
    )
    assert result['passed'] is True
    assert result['top100_set_overlap_min'] == 1.0


def test_semantic_manifest_binds_model_and_artifacts(tmp_path: Path) -> None:
    dataset = 'sample'
    for kind in ('documents', 'queries'):
        sparse.save_npz(
            tmp_path / f'{dataset}.{kind}.npz',
            sparse.csr_matrix(np.eye(2, dtype=np.float32)),
        )
    manifest = {
        'dataset': dataset,
        'documents': {},
        'model_id': 'model',
        'model_revision': 'revision',
        'queries': {},
        'schema': 'surface_v1',
    }
    for kind in ('documents', 'queries'):
        path = tmp_path / f'{dataset}.{kind}.npz'
        manifest[kind] = {
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'size': path.stat().st_size,
        }
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    identity = load_semantic_identity(
        tmp_path,
        dataset,
        require_manifest=True,
        expected_model_id='model',
        expected_model_revision='revision',
    )
    assert identity is not None
    assert identity['model_revision'] == 'revision'


def test_semantic_manifest_rejects_artifact_drift(tmp_path: Path) -> None:
    dataset = 'sample'
    for kind in ('documents', 'queries'):
        sparse.save_npz(
            tmp_path / f'{dataset}.{kind}.npz',
            sparse.csr_matrix(np.eye(2, dtype=np.float32)),
        )
    manifest = {
        'dataset': dataset,
        'documents': {'sha256': 'wrong', 'size': 1},
        'model_id': 'model',
        'model_revision': 'revision',
        'queries': {'sha256': 'wrong', 'size': 1},
    }
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='documents size mismatch'):
        load_semantic_identity(
            tmp_path,
            dataset,
            require_manifest=True,
            expected_model_id='model',
            expected_model_revision='revision',
        )


def test_alignment_order_reorders_equal_id_sets() -> None:
    order = alignment_order(
        ['a', 'c', 'b'],
        ['a', 'b', 'c'],
        label='documents',
    )
    assert order.tolist() == [0, 2, 1]


def test_alignment_order_rejects_different_id_sets() -> None:
    with pytest.raises(ValueError, match='ID set mismatch'):
        alignment_order(
            ['a', 'b'],
            ['a', 'c'],
            label='documents',
        )
