from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1811_citadel_learned_routing.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1811_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_prune_routes_applies_depth_and_threshold() -> None:
    routes = MODULE.TokenRoutes(
        keys=np.asarray([[[1, 2, 3]]], dtype=np.int32),
        weights=np.asarray([[[1.0, 0.8, 0.2]]], dtype=np.float32),
        mask=np.asarray([[True]]),
    )
    pruned = MODULE.prune_routes(
        routes,
        route_topk=2,
        threshold=0.9,
    )
    assert pruned.keys.tolist() == [[[1, -1]]]
    assert pruned.weights.tolist() == [[[1.0, 0.0]]]


def test_routed_query_uses_product_route_weights() -> None:
    query_states = np.asarray([[[1.0, 0.0]]], dtype=np.float32)
    query_mask = np.asarray([[True]])
    query_routes = MODULE.TokenRoutes(
        keys=np.asarray([[[7]]], dtype=np.int32),
        weights=np.asarray([[[2.0]]], dtype=np.float32),
        mask=query_mask,
    )
    document_states = np.asarray([[[1.0, 0.0]]], dtype=np.float32)
    document_routes = MODULE.TokenRoutes(
        keys=np.asarray([[[7]]], dtype=np.int32),
        weights=np.asarray([[[3.0]]], dtype=np.float32),
        mask=np.asarray([[True]]),
    )
    index = MODULE.build_posting_index(
        document_states,
        document_routes,
        route_topk=1,
    )
    ranking, candidates, reads, _opened, scores = (
        MODULE.routed_query_product(
            query_states,
            query_mask,
            query_routes,
            0,
            index,
            query_route_topk=1,
            read_budget=1,
        )
    )
    assert ranking == [0]
    assert candidates == {0}
    assert reads == 1
    assert scores.tolist() == [6.0]


def test_select_best_policy_prefers_cost_feasible_row() -> None:
    expensive = {
        'payload': 'int8-32',
        'candidate_upper_vs_exact': {'overlap_at_100': 0.99},
        'direct_vs_exact': {'overlap_at_100': 0.95},
        'score_retention_at_100': 0.96,
        'decoded_payload_bytes_mean': 2 * 1024 * 1024,
        'index_bytes_per_document': 8 * 1024,
    }
    feasible = {
        'payload': 'int8-32',
        'candidate_upper_vs_exact': {'overlap_at_100': 0.93},
        'direct_vs_exact': {'overlap_at_100': 0.91},
        'score_retention_at_100': 0.98,
        'decoded_payload_bytes_mean': 512 * 1024,
        'index_bytes_per_document': 8 * 1024,
    }
    assert MODULE.select_best_policy([expensive, feasible]) is feasible
