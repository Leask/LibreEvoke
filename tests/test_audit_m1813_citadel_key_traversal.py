from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1813_citadel_key_traversal.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1813_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_impact_ordered_index_sorts_by_route_weight() -> None:
    index = MODULE.PostingIndex(
        token_states=np.asarray([[1.0], [2.0]], dtype=np.float32),
        token_documents=np.asarray([0, 1], dtype=np.int32),
        token_weights=np.asarray([0.2, 0.9], dtype=np.float32),
        postings={7: np.asarray([0, 1], dtype=np.int32)},
        document_count=2,
        valid_token_count=2,
        routes_per_token=1,
    )
    ordered = MODULE.impact_ordered_index(index)
    assert ordered.postings[7].tolist() == [1, 0]


def test_impact_prefix_reads_partial_posting() -> None:
    index = MODULE.PostingIndex(
        token_states=np.asarray([[1.0], [1.0]], dtype=np.float32),
        token_documents=np.asarray([0, 1], dtype=np.int32),
        token_weights=np.asarray([0.9, 0.2], dtype=np.float32),
        postings={7: np.asarray([0, 1], dtype=np.int32)},
        document_count=2,
        valid_token_count=2,
        routes_per_token=1,
    )
    routes = MODULE.TokenRoutes(
        keys=np.asarray([[[7]]], dtype=np.int32),
        weights=np.asarray([[[1.0]]], dtype=np.float32),
        mask=np.asarray([[True]]),
    )
    ranking, candidates, reads = MODULE.routed_query_impact_prefix(
        np.asarray([[[1.0]]], dtype=np.float32),
        np.asarray([[True]]),
        routes,
        0,
        index,
        query_route_topk=1,
        read_budget=1,
    )
    assert ranking == [0]
    assert candidates == {0}
    assert reads == 1


def test_metric_fidelity_checks_all_quality_metrics() -> None:
    expected = {
        'ndcg_at_10': 0.5,
        'map_at_100': 0.5,
        'recall_at_100': 0.5,
        'mrr_at_20': 0.5,
    }
    actual = dict(expected)
    actual['recall_at_100'] = 0.47
    assert not MODULE.metric_fidelity(actual, expected, 0.02)
