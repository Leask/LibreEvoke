from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1800_token_routed_payload.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1800_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_fixed_overlap_uses_requested_depth() -> None:
    assert MODULE.fixed_overlap([0, 1], [0, 1, 2, 3], 4) == 0.5


def test_quantize_dequantize_preserves_direction() -> None:
    values = np.asarray([[0.1, -0.4, 0.9, 0.2]], dtype=np.float32)
    restored, byte_count = MODULE.quantize_dequantize(values)
    similarity = np.sum(values * restored) / (
        np.linalg.norm(values) * np.linalg.norm(restored)
    )
    assert similarity > 0.999
    assert byte_count == 6


def test_quantize_dequantize_handles_float16_zero_padding() -> None:
    values = np.zeros((2, 3, 4), dtype=np.float16)
    restored, byte_count = MODULE.quantize_dequantize(values)
    assert np.isfinite(restored).all()
    assert np.count_nonzero(restored) == 0
    assert byte_count == 6


def test_build_posting_index_retains_token_routes() -> None:
    states = np.asarray(
        [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [0.0, 0.0]]],
        dtype=np.float32,
    )
    mask = np.asarray([[True, True], [True, False]])
    routes = MODULE.TokenRoutes(
        keys=np.asarray([[[1, 2], [3, 4]], [[1, 5], [-1, -1]]]),
        weights=np.ones((2, 2, 2), dtype=np.float32),
        mask=mask,
    )
    index = MODULE.build_posting_index(states, routes, route_topk=1)
    assert index.valid_token_count == 3
    assert index.token_documents.tolist() == [0, 0, 1]
    assert index.postings[1].tolist() == [0, 2]
    assert index.postings[3].tolist() == [1]


def test_routed_query_scores_matching_token_payloads() -> None:
    query_states = np.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    query_mask = np.asarray([[True, True]])
    query_routes = MODULE.TokenRoutes(
        keys=np.asarray([[[1], [2]]], dtype=np.int32),
        weights=np.ones((1, 2, 1), dtype=np.float32),
        mask=query_mask,
    )
    document_states = np.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.8, 0.2], [1.0, 0.0]],
        ],
        dtype=np.float32,
    )
    document_mask = np.ones((2, 2), dtype=np.bool_)
    document_routes = MODULE.TokenRoutes(
        keys=np.asarray([[[1], [2]], [[1], [1]]], dtype=np.int32),
        weights=np.ones((2, 2, 1), dtype=np.float32),
        mask=document_mask,
    )
    index = MODULE.build_posting_index(
        document_states,
        document_routes,
        route_topk=1,
    )
    ranking, candidates, reads, opened = MODULE.routed_query(
        query_states,
        query_mask,
        query_routes,
        0,
        index,
        index.token_states,
        query_route_topk=1,
        read_budget=10,
        weighted=False,
    )
    assert ranking[0] == 0
    assert candidates == {0, 1}
    assert reads == 4
    assert opened == 2


def test_exact_maxsim_prefers_two_token_match() -> None:
    query_states = np.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    query_mask = np.asarray([[True, True]])
    document_states = np.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 0.0]],
        ],
        dtype=np.float32,
    )
    document_mask = np.ones((2, 2), dtype=np.bool_)
    scores = MODULE.exact_maxsim_scores(
        query_states,
        query_mask,
        document_states,
        document_mask,
        device=MODULE.torch.device('cpu'),
        document_batch_size=2,
    )
    assert scores[0, 0] > scores[0, 1]


def test_choose_best_supports_single_payload_grid() -> None:
    rows = [
        {
            'direct_vs_maxsim': {'overlap_at_100': 0.4},
            'direct_vs_dense': {'overlap_at_100': 0.3},
            'document_equivalent_reads': 0.5,
        },
        {
            'direct_vs_maxsim': {'overlap_at_100': 0.5},
            'direct_vs_dense': {'overlap_at_100': 0.2},
            'document_equivalent_reads': 0.4,
        },
    ]
    assert MODULE.choose_best(rows) is rows[1]
