from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1810_colbert_token_routing.py'
)
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location('m1810_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_route_states_uses_nearest_centers() -> None:
    states = np.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    mask = np.asarray([[True, True]])
    centers = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    routes = MODULE.route_states(
        states,
        mask,
        centers,
        topk=1,
        device=torch.device('cpu'),
        batch_size=2,
    )
    assert routes.keys[:, :, 0].tolist() == [[0, 1]]


def test_overlap_metrics_keeps_fixed_denominator() -> None:
    rankings = [[0, 1]]
    target = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
    metrics = MODULE.overlap_metrics(rankings, target)
    assert metrics['overlap_at_10'] == 0.2


def test_select_best_compact_applies_hard_cost_envelope() -> None:
    expensive = {
        'payload': 'rp-int8-64',
        'maxsim_candidate_upper': {'overlap_at_100': 0.99},
        'direct_vs_maxsim': {'overlap_at_100': 0.90},
        'score_retention_at_100': 0.91,
        'decoded_payload_bytes_mean': 2 * 1024 * 1024,
        'index_bytes_per_document': 8 * 1024,
    }
    feasible = {
        'payload': 'rp-int8-64',
        'maxsim_candidate_upper': {'overlap_at_100': 0.92},
        'direct_vs_maxsim': {'overlap_at_100': 0.85},
        'score_retention_at_100': 0.92,
        'decoded_payload_bytes_mean': 512 * 1024,
        'index_bytes_per_document': 8 * 1024,
    }
    assert MODULE.select_best_compact([expensive, feasible]) is feasible
