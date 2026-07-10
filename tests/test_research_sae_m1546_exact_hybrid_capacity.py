from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1546_exact_hybrid_capacity.py'
SPEC = importlib.util.spec_from_file_location('m1546_capacity', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def summary_row(cub: float) -> dict[str, object]:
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
        'candidate_count': 256.0,
    }


def test_fixed_union_fills_unique_lexical_documents() -> None:
    result = MODULE.fixed_union(
        ['d1', 'd2', 'd3'],
        ['d2', 'b1', 'b2', 'b3'],
        semantic_prefix=2,
        total_k=4,
    )

    assert result == ['d1', 'd2', 'b1', 'b2']


def test_weighted_rrf_preserves_semantic_first_policy() -> None:
    result = MODULE.weighted_rrf_ranking(
        ['d1', 'b1'],
        ['d1'],
        ['b1'],
        dense_weight=0.875,
        bm25_weight=0.125,
        rrf_k=60.0,
    )

    assert result == ['d1', 'b1']


def test_capacity_gate_accepts_safe_non_ceiling_gain() -> None:
    datasets = []
    for name, dense_cub, bm25_cub, union_cub in (
        ('a', 0.70, 0.60, 0.72),
        ('b', 0.99, 0.98, 0.99),
        ('c', 0.95, 0.90, 0.949),
    ):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'dense': summary_row(dense_cub),
                    'bm25': summary_row(bm25_cub),
                    'dense192_rrf_p1_a0125': summary_row(union_cub),
                },
            }
        )
    macro = {
        'dense': summary_row((0.70 + 0.99 + 0.95) / 3.0),
        'bm25': summary_row((0.60 + 0.98 + 0.90) / 3.0),
        'dense192_rrf_p1_a0125': summary_row(
            (0.72 + 0.99 + 0.949) / 3.0
        ),
    }

    gate = MODULE.capacity_gate(datasets, macro, [192])

    assert gate['capacity_authorized']
    assert gate['selected_semantic_prefix'] == 192
