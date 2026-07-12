from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'audit_m1728_native_score_representability.py'
SPEC = importlib.util.spec_from_file_location('m1728_native', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_native_scores_count_and_weight_matches() -> None:
    candidates = np.asarray([0, 1], dtype=np.int32)
    document_keys = np.asarray([[0, 2], [1, 3]], dtype=np.int32)
    query_scores = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    count = MODULE.native_scores(
        candidates,
        [0, 2, 3],
        query_scores,
        document_keys,
        score_kind='key_hit_count',
    )
    weighted = MODULE.native_scores(
        candidates,
        [0, 2, 3],
        query_scores,
        document_keys,
        score_kind='query_logit_sum',
    )
    assert count.tolist() == [2.0, 1.0]
    assert weighted.tolist() == [4.0, 4.0]


def test_decide_requires_half_gain_capture() -> None:
    result = {
        'dense_upper_base': {
            'unified_overlap_at_10': 0.90,
            'unified_overlap_at_100': 0.80,
            'unified_overlap_at_256': 0.70,
        },
        'dense_upper_expanded': {
            'unified_overlap_at_10': 0.90,
            'unified_overlap_at_100': 0.82,
            'unified_overlap_at_256': 0.72,
        },
        'key_hit_count_base': {
            'unified_overlap_at_10': 0.70,
            'unified_overlap_at_100': 0.60,
            'unified_overlap_at_256': 0.50,
        },
        'key_hit_count_expanded': {
            'unified_overlap_at_10': 0.70,
            'unified_overlap_at_100': 0.611,
            'unified_overlap_at_256': 0.511,
        },
        'query_logit_sum_base': {
            'unified_overlap_at_10': 0.70,
            'unified_overlap_at_100': 0.60,
            'unified_overlap_at_256': 0.50,
        },
        'query_logit_sum_expanded': {
            'unified_overlap_at_10': 0.70,
            'unified_overlap_at_100': 0.601,
            'unified_overlap_at_256': 0.501,
        },
        'cost': {
            'expanded_mean_read_ratio': 0.18,
            'max_df_ratio': 0.01,
        },
    }
    decision, gate = MODULE.decide(result)
    assert decision == 'authorize_global_posting_score_calibration'
    assert gate['passing_scores'] == ['key_hit_count']
