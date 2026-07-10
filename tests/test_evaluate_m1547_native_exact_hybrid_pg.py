from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'evaluate_m1547_native_exact_hybrid_pg.py'
SPEC = importlib.util.spec_from_file_location('m1547_native', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def summary_row(cub: float) -> dict[str, object]:
    return {
        'quality': {
            'candidate_upper_bound': cub,
            'map_at_100': cub,
            'mrr_at_20': cub,
            'ndcg_at_10': cub,
            'recall_at_100': cub,
        },
        'candidate_count_mean': 256.0,
        'dense_overlap_at_10': 1.0,
        'dense_overlap_at_100': 1.0,
        'latency_ms_mean': 1.0,
        'latency_ms_p95': 2.0,
    }


def test_candidate_upper_bound_uses_unique_relevant_documents() -> None:
    result = MODULE.candidate_upper_bound(
        ['a', 'a', 'b', 'x'],
        {'a': 1.0, 'b': 2.0, 'c': 1.0},
    )

    assert result == 2.0 / 3.0


def test_capacity_gate_accepts_row_safe_official_gain() -> None:
    datasets = []
    for name, dense, bm25, union in (
        ('a', 0.70, 0.60, 0.72),
        ('b', 0.99, 0.98, 0.99),
        ('c', 0.95, 0.90, 0.949),
    ):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'dense': summary_row(dense),
                    'bm25': summary_row(bm25),
                    'rrf_equal': summary_row(union),
                    'rrf_p1_a0125': summary_row(union),
                },
            }
        )
    macro = {
        'dense': summary_row((0.70 + 0.99 + 0.95) / 3.0),
        'bm25': summary_row((0.60 + 0.98 + 0.90) / 3.0),
        'rrf_equal': summary_row((0.72 + 0.99 + 0.949) / 3.0),
        'rrf_p1_a0125': summary_row((0.72 + 0.99 + 0.949) / 3.0),
    }

    gate = MODULE.capacity_gate(datasets, macro)

    assert gate['capacity_authorized']
    assert gate['non_ceiling_wins'] == 1
