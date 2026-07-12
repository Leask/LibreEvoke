from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'audit_m1620_adaptive_second_probe',
    SCRIPTS / 'audit_m1620_adaptive_second_probe.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def route(items: list[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([item[0] for item in items], dtype=np.int32),
        np.asarray([item[1] for item in items], dtype=np.float32),
    )


def test_consume_keys_respects_budget_and_order() -> None:
    postings = {
        1: np.asarray([0, 1], dtype=np.int32),
        2: np.asarray([2, 3, 4], dtype=np.int32),
        3: np.asarray([5], dtype=np.int32),
    }
    candidates, reads = MODULE.consume_keys(postings, [1, 2, 3], budget=4)
    assert candidates == {0, 1, 5}
    assert reads == 3


def test_first_probe_score_uses_only_shared_route_impacts() -> None:
    documents = [
        route([(1, 2.0), (3, 4.0)]),
        route([(1, 0.5), (2, 9.0)]),
    ]
    ranked = MODULE.score_first_probe_documents(
        route([(1, 3.0), (2, 1.0)]),
        documents,
        {0, 1},
    )
    assert ranked == [(1, 10.5), (0, 6.0)]


def test_bridge_actions_exclude_seed_and_prefer_weighted_rare_key() -> None:
    documents = [
        route([(1, 1.0), (2, 2.0)]),
        route([(1, 1.0), (3, 1.0)]),
    ]
    df = np.asarray([0, 10, 1, 8], dtype=np.int64)
    actions = MODULE.bridge_actions(
        route([(1, 1.0)]),
        documents,
        [(0, 2.0), (1, 1.0)],
        df,
        corpus_size=10,
        depth=2,
        limit=2,
        policy='rank_idf',
    )
    assert [key for key, _score in actions] == [2, 3]
    assert 1 not in {key for key, _score in actions}


def test_gap_recovery_is_relative_to_conditional_oracle() -> None:
    assert MODULE.gap_recovery(0.7, 0.5, 0.9) == pytest.approx(0.5)


def test_fixed_depth_overlap_penalizes_underfilled_ranking() -> None:
    assert MODULE.fixed_depth_overlap([1, 2], [1, 2, 3, 4], 4) == 0.5
