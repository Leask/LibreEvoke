from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1802_token_witness_observability.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1802_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_target_rank_uses_best_target() -> None:
    logits = np.asarray([0.1, 0.9, 0.8, 0.7], dtype=np.float32)
    rank, margin = MODULE.target_rank(logits, np.asarray([2, 3]))
    assert rank == 2
    assert np.isclose(margin, -0.1)


def test_witness_metrics_find_aligned_document_token() -> None:
    query_states = np.asarray([[[1.0, 0.0]]], dtype=np.float32)
    query_mask = np.asarray([[True]])
    document_states = np.asarray(
        [[[0.0, 1.0], [1.0, 0.0]]],
        dtype=np.float32,
    )
    document_mask = np.asarray([[True, True]])
    routes = MODULE.TokenRoutes(
        keys=np.asarray([[[3], [1]]], dtype=np.int32),
        weights=np.ones((1, 2, 1), dtype=np.float32),
        mask=document_mask,
    )
    logits = np.asarray([[[0.0, 2.0, 1.0, 0.5]]], dtype=np.float32)
    witness, metrics = MODULE.witness_routes_and_metrics(
        query_states,
        query_mask,
        document_states,
        document_mask,
        routes,
        logits,
        np.asarray([0], dtype=np.int32),
    )
    assert witness.keys[0, 0, 0] == 1
    assert metrics['target_recall_at_1'] == 1.0
    assert metrics['aligned_cosine_mean'] == 1.0
