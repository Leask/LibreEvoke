from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'benchmark_m1660_official_bmp',
    SCRIPTS / 'benchmark_m1660_official_bmp.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_locked_quantization_matches_bmp_contract() -> None:
    documents = sparse.csr_matrix(
        np.asarray([[0.0, 1.0, 2.0], [4.0, 0.0, 0.01]])
    )
    actual, scale = MODULE.quantize_documents(documents)
    assert scale == 4.0 / 255.0
    assert actual.toarray().tolist() == [[0, 64, 128], [255, 0, 1]]

    query = sparse.csr_matrix(np.asarray([[0.0, 1.0, 4.0]]))
    quantized = MODULE.quantize_query(query)
    assert quantized.toarray().tolist() == [[0, 8, 32]]


def test_query_quantization_reproduces_bmp_f32_ceil_boundary() -> None:
    query = sparse.csr_matrix(
        np.asarray([[1.3203125, 3.25]], dtype=np.float32)
    )
    quantized = MODULE.quantize_query(query)
    assert quantized.toarray().tolist() == [[14, 32]]


def test_rank_indices_uses_lexical_id_for_ties() -> None:
    scores = np.asarray([2, 2, 1], dtype=np.int32)
    row_ids = ('z', 'a', 'm')
    actual = MODULE.rank_indices(scores, row_ids, 3)
    assert actual.tolist() == [1, 0, 2]


def test_topk_audit_accepts_boundary_tie_substitution() -> None:
    scores = np.asarray([9, 8, 8, 1], dtype=np.int32)
    exact_order = np.asarray([0, 1, 2, 3], dtype=np.int64)
    actual = MODULE.audit_topk(
        scores,
        exact_order,
        ['d0', 'd2'],
        [9.0, 8.0],
        {'d0': 0, 'd1': 1, 'd2': 2, 'd3': 3},
        top_k=2,
    )
    assert actual['returned_score_match'] is True
    assert actual['score_multiset_match'] is True
    assert actual['strict_boundary_match'] is True
    assert actual['set_overlap'] == 0.5


def test_topk_audit_rejects_missing_strictly_better_document() -> None:
    scores = np.asarray([9, 8, 7], dtype=np.int32)
    exact_order = np.asarray([0, 1, 2], dtype=np.int64)
    actual = MODULE.audit_topk(
        scores,
        exact_order,
        ['d1', 'd2'],
        [8.0, 7.0],
        {'d0': 0, 'd1': 1, 'd2': 2},
        top_k=2,
    )
    assert actual['score_multiset_match'] is False
    assert actual['strict_boundary_match'] is False


def test_bmp_query_keeps_float_weights_for_binding_normalization() -> None:
    query = sparse.csr_matrix(np.asarray([[0.0, 0.5, 2.0]]))
    assert MODULE.bmp_query(query) == {'t1': 0.5, 't2': 2.0}


def test_float_reference_selects_requested_dataset(tmp_path: Path) -> None:
    path = tmp_path / 'reference.json'
    path.write_text(
        json.dumps(
            {
                'datasets': [
                    {'dataset': 'fiqa', 'splade': {'quality': {'recall': 0.6}}},
                    {
                        'dataset': 'arguana',
                        'splade': {'quality': {'recall': 0.7}},
                    },
                ]
            }
        ),
        encoding='utf-8',
    )
    assert MODULE.float_reference(path)['recall'] == 0.6
    assert MODULE.float_reference(path, 'arguana')['recall'] == 0.7
