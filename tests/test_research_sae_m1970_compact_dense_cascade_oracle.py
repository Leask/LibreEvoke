from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
SPEC = importlib.util.spec_from_file_location(
    'research_sae_m1970_compact_dense_cascade_oracle',
    SCRIPTS / 'research_sae_m1970_compact_dense_cascade_oracle.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_top_indices_is_score_then_row_stable() -> None:
    scores = np.asarray([1.0, 3.0, 3.0, 2.0], dtype=np.float32)
    assert MODULE.top_indices(scores, top_k=3).tolist() == [1, 2, 3]


def test_row_int8_preserves_candidate_order() -> None:
    documents = np.asarray(
        [[1.0, 0.0], [0.1, 0.9], [-1.0, 0.0]],
        dtype=np.float32,
    )
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    candidates = np.arange(3, dtype=np.int64)
    quantized = MODULE.quantize_rows(documents, bits=8)
    scores = MODULE.compact_scores(
        quantized,
        query,
        candidates,
        mode='int8_row',
    )
    assert MODULE.top_indices(scores, top_k=3).tolist() == [0, 1, 2]
    assert quantized.bits == 8
    assert quantized.dimensions == 2
    assert quantized.bytes_per_row == 6


def test_row_int4_reports_packed_payload_and_preserves_order() -> None:
    documents = np.asarray(
        [[1.0, 0.0, 0.0], [0.1, 0.9, 0.0], [-1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    query = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    candidates = np.arange(3, dtype=np.int64)
    quantized = MODULE.quantize_rows(documents, bits=4)
    scores = MODULE.compact_scores(
        quantized,
        query,
        candidates,
        mode='int4_row',
    )
    assert MODULE.top_indices(scores, top_k=3).tolist() == [0, 1, 2]
    assert quantized.values.dtype == np.uint8
    assert quantized.values.shape == (3, 2)
    assert quantized.bits == 4
    assert quantized.dimensions == 3
    assert quantized.bytes_per_row == 6


def test_packed_int4_scores_match_explicit_dequantization() -> None:
    documents = np.asarray(
        [[1.0, -0.5, 0.2], [-0.8, 0.4, 0.7]],
        dtype=np.float32,
    )
    query = np.asarray([0.3, -0.6, 0.9], dtype=np.float32)
    candidates = np.arange(2, dtype=np.int64)
    quantized = MODULE.quantize_rows(documents, bits=4)
    actual = MODULE.compact_scores(
        quantized,
        query,
        candidates,
        mode='int4_row',
    )
    max_code = 7
    scales = np.max(np.abs(documents), axis=1) / max_code
    codes = np.clip(
        np.rint(documents / scales[:, None]),
        -max_code,
        max_code,
    )
    expected = (codes * scales[:, None]) @ query
    assert np.allclose(actual, expected)


def test_binary_hamming_uses_packed_sign_codes() -> None:
    documents = np.asarray(
        [[1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=np.float32,
    )
    query = np.asarray([1.0, 1.0, -1.0], dtype=np.float32)
    candidates = np.arange(3, dtype=np.int64)
    binary = MODULE.binarize_rows(documents, scaled=False)
    scores = MODULE.compact_scores(
        binary,
        query,
        candidates,
        mode='binary_hamming',
    )
    assert scores.tolist() == [3.0, 1.0, -3.0]
    assert binary.bytes_per_row == 1


def test_binary_scaled_uses_continuous_query_and_row_scale() -> None:
    documents = np.asarray(
        [[2.0, 1.0], [1.0, -1.0], [-2.0, -1.0]],
        dtype=np.float32,
    )
    query = np.asarray([2.0, 1.0], dtype=np.float32)
    candidates = np.arange(3, dtype=np.int64)
    binary = MODULE.binarize_rows(documents, scaled=True)
    scores = MODULE.compact_scores(
        binary,
        query,
        candidates,
        mode='binary_scaled',
    )
    assert np.allclose(scores, [4.5, 1.0, -4.5])
    assert binary.bytes_per_row == 5


def test_metrics_and_candidate_upper_bound_are_distinct() -> None:
    rankings = [np.asarray([0, 1], dtype=np.int64)]
    candidates = [np.asarray([0, 1, 2], dtype=np.int64)]
    qrels = {'q': {'d0': 1.0, 'd2': 1.0}}
    metrics = MODULE.evaluate_rankings(
        rankings,
        query_ids=['q'],
        doc_ids=['d0', 'd1', 'd2'],
        qrels=qrels,
    )
    upper = MODULE.candidate_upper_bound(
        candidates,
        query_ids=['q'],
        doc_ids=['d0', 'd1', 'd2'],
        qrels=qrels,
    )
    assert metrics['recall@100'] == 0.5
    assert upper == 1.0


def test_gate_requires_geometry_and_all_metric_retention() -> None:
    row = {
        'overlap_vs_full_rerank@10': 0.99,
        'overlap_vs_full_rerank@100': 0.99,
        'metric_retention': {
            'ndcg@10': 0.995,
            'map@100': 0.995,
            'recall@100': 0.995,
            'mrr@20': 0.995,
        },
    }
    assert MODULE.passes_gate(row)
    row['metric_retention']['mrr@20'] = 0.98
    assert not MODULE.passes_gate(row)


def test_rank_candidates_maps_local_to_global_indices() -> None:
    candidates = [np.asarray([4, 8, 2], dtype=np.int64)]
    scores = [np.asarray([0.2, 0.9, 0.1], dtype=np.float32)]
    rankings = MODULE.rank_candidates(candidates, scores, top_k=2)
    assert rankings[0].tolist() == [8, 4]


def test_bm25_build_uses_exact_document_identity() -> None:
    index = MODULE.BM25Index.build(
        doc_ids=['d0', 'd1'],
        doc_texts=['red apple', 'blue apple apple'],
    )
    assert index.doc_ids == ('d0', 'd1')
    assert index.search_indices('blue apple', top_k=2).tolist() == [1, 0]
    indices, scores = index.search_scored('blue apple', top_k=2)
    assert indices.tolist() == [1, 0]
    assert scores[0] > scores[1] > 0.0


def test_load_shared_basis_reports_requested_energy(tmp_path: Path) -> None:
    basis = np.eye(4, dtype=np.float32)
    eigenvalues = np.asarray([4.0, 3.0, 2.0, 1.0], dtype=np.float64)
    path = tmp_path / 'basis.npz'
    np.savez(path, basis=basis, eigenvalues=eigenvalues)
    actual, energy = MODULE.load_principal_basis(
        path,
        dimensions=3,
        report_dimensions=(1, 2, 3),
    )
    assert actual.shape == (4, 3)
    assert energy == {'1': 0.4, '2': 0.7, '3': 0.9}


def test_load_shared_basis_clips_float32_roundoff(tmp_path: Path) -> None:
    basis = np.eye(4, dtype=np.float32)
    eigenvalues = np.asarray(
        [1000.0, 3.0, 1.0, -1.0e-5],
        dtype=np.float64,
    )
    path = tmp_path / 'basis.npz'
    np.savez(path, basis=basis, eigenvalues=eigenvalues)
    actual, energy = MODULE.load_principal_basis(
        path,
        dimensions=3,
        report_dimensions=(1, 2, 3),
    )
    assert actual.shape == (4, 3)
    assert energy['3'] == 1.0
