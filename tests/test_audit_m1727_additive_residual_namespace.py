from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'audit_m1727_additive_residual_namespace.py'
SPEC = importlib.util.spec_from_file_location('m1727_additive', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_greedy_residual_keys_respects_base_and_budget() -> None:
    dense_top = np.asarray([0, 1], dtype=np.int32)
    document_keys = np.asarray(
        [
            [[0], [0]],
            [[1], [1]],
        ],
        dtype=np.int32,
    )
    costs = np.asarray([5, 3, 5, 2], dtype=np.int32)
    selected = MODULE.greedy_residual_keys(
        dense_top,
        {0},
        document_keys,
        costs,
        {0, 2},
        keys_per_group=2,
        read_budget=2,
    )
    assert selected == [3]


def test_logit_residual_keys_skips_excluded_and_oversize() -> None:
    scores = np.asarray([4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    costs = np.asarray([2, 6, 2, 1], dtype=np.int32)
    selected = MODULE.logit_residual_keys(
        scores,
        costs,
        {0},
        read_budget=3,
    )
    assert selected == [2, 3]


def test_binary_auc_is_one_for_perfect_order() -> None:
    scores = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
    assert MODULE.binary_auc(scores, {2}) == 1.0


def test_decide_authorizes_router_for_observable_capacity() -> None:
    base = {
        'unified_overlap_at_100': 0.80,
        'unified_overlap_at_256': 0.70,
        'residual_recovery_at_100': 0.70,
        'residual_recovery_at_256': 0.60,
        'semantic_posting_read_ratio': 0.14,
        'max_df_ratio': 0.01,
    }
    oracle = {
        **base,
        'unified_overlap_at_100': 0.82,
        'unified_overlap_at_256': 0.71,
        'residual_recovery_at_100': 0.72,
        'residual_recovery_at_256': 0.61,
        'semantic_posting_read_ratio': 0.17,
    }
    observed = {
        **base,
        'unified_overlap_at_100': 0.802,
        'unified_overlap_at_256': 0.701,
    }
    result = {
        'base': base,
        'oracle': oracle,
        'frozen_logit': observed,
        'observability': {
            'oracle_key_auc': 0.70,
            'oracle_key_matched_count_recall': 0.11,
        },
    }
    decision, _gate = MODULE.decide(result, 0.18)
    assert decision == 'authorize_residual_only_router_canary'


def test_decide_does_not_authorize_over_budget_direct_policy() -> None:
    base = {
        'unified_overlap_at_100': 0.80,
        'unified_overlap_at_256': 0.70,
        'residual_recovery_at_100': 0.70,
        'residual_recovery_at_256': 0.60,
        'semantic_posting_read_ratio': 0.14,
        'max_df_ratio': 0.01,
    }
    oracle = {
        **base,
        'unified_overlap_at_100': 0.82,
        'unified_overlap_at_256': 0.71,
        'residual_recovery_at_100': 0.72,
        'residual_recovery_at_256': 0.61,
        'semantic_posting_read_ratio': 0.17,
    }
    observed = {
        **oracle,
        'semantic_posting_read_ratio': 0.181,
    }
    result = {
        'base': base,
        'oracle': oracle,
        'frozen_logit': observed,
        'observability': {
            'oracle_key_auc': 0.50,
            'oracle_key_matched_count_recall': 0.01,
        },
    }
    decision, gate = MODULE.decide(result, 0.18)
    assert not gate['frozen_logit_read']
    assert decision == 'stop_additive_same_source_unobservable'
