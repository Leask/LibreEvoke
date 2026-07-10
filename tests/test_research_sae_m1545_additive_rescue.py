from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1545_additive_rescue.py'
SPEC = importlib.util.spec_from_file_location('m1545_rescue', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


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
        'posting_read_ratio_mean': 0.18,
        'raw_union_ratio_mean': 0.20,
        'rerank_ratio_mean': 0.20,
    }


def test_additive_capacity_gate_requires_global_safety() -> None:
    datasets = []
    for name, union_cub in (('a', 0.91), ('b', 0.92), ('c', 0.895)):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'dense_equal_budget': metric_row(0.90),
                    'bm25_equal_budget': metric_row(0.85),
                    'union_dense_upper': metric_row(union_cub),
                },
            }
        )

    gate = MODULE.capacity_gate(datasets)

    assert gate['dataset_passes'] == 2
    assert gate['row_safe']
    assert gate['capacity_authorized']
