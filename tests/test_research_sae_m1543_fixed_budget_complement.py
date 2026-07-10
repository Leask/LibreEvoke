from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1543_fixed_budget_complement.py'
SPEC = importlib.util.spec_from_file_location('m1543_complement', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_fixed_union_adds_only_unseen_lexical_documents() -> None:
    union, lexical_added = MODULE.fixed_union(
        [0, 1, 2], [2, 3, 1, 4, 5], total_budget=5
    )

    assert union.tolist() == [0, 1, 2, 3, 4]
    assert lexical_added == 2


def test_weighted_rrf_preserves_frozen_semantic_preference() -> None:
    candidates = np.asarray([0, 1, 2], dtype=np.int64)
    scores = MODULE.weighted_rrf_scores(
        candidates,
        semantic_ranking=[0, 1, 2],
        bm25_ranking=[2, 1, 0],
        semantic_weight=0.875,
        bm25_weight=0.125,
        rrf_k=60.0,
    )

    assert scores[0] > scores[1] > scores[2]


def metric_row(cub: float) -> dict[str, object]:
    return {
        'quality': {
            'ndcg_at_10': cub,
            'map_at_100': cub,
            'recall_at_100': cub,
            'mrr_at_20': cub,
            'candidate_upper_bound': cub,
            'touched_upper_bound': cub,
        },
        'dense_overlap_at_10': 1.0,
        'dense_overlap_at_100': 1.0,
        'posting_read_ratio_mean': 0.15,
        'raw_union_ratio_mean': 0.15,
        'rerank_ratio_mean': 0.15,
    }


def test_capacity_gate_requires_strict_gain_and_row_safety() -> None:
    datasets = []
    for name, union_cub in (('a', 0.81), ('b', 0.82), ('c', 0.795)):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'dense_equal_budget': metric_row(0.80),
                    'bm25_equal_budget': metric_row(0.79),
                    'union_dense_upper': metric_row(union_cub),
                },
            }
        )

    gate = MODULE.capacity_gate(datasets)

    assert gate['dataset_passes'] == 2
    assert gate['row_safe']
    assert gate['capacity_authorized']
