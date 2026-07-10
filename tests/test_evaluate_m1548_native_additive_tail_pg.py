from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'evaluate_m1548_native_additive_tail_pg.py'
SPEC = importlib.util.spec_from_file_location('m1548_tail', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_head_protected_order_keeps_dense_head() -> None:
    result = MODULE.head_protected_order(
        ['d1', 'd2', 'd3', 'd4'],
        ['b1', 'd4', 'd2', 'b2', 'd3'],
        preserve_top_k=2,
    )

    assert result == ['d1', 'd2', 'b1', 'd4', 'b2', 'd3']


def test_bm25_tail_order_keeps_dense_head_and_uses_bm25_rank() -> None:
    result = MODULE.bm25_tail_order(
        ['d1', 'd2', 'd3', 'b1'],
        ['d1', 'd2', 'd3'],
        ['b1', 'd3'],
        preserve_top_k=2,
    )

    assert result == ['d1', 'd2', 'b1', 'd3']


def test_retrieval_gate_accepts_selected_only_surface() -> None:
    def row(value: float, *, cub: float | None = None) -> dict[str, object]:
        return {
            'quality': {
                'candidate_upper_bound': value if cub is None else cub,
                'map_at_100': value,
                'mrr_at_20': value,
                'ndcg_at_10': value,
                'recall_at_100': value,
            }
        }

    datasets = [
        {
            'dataset': 'a',
            'variants': {
                'dense': row(0.5),
                'additive_append': row(0.5, cub=0.6),
                'additive_head95_bm25': row(0.6),
            },
        }
    ]
    macro = datasets[0]['variants']

    gate = MODULE.retrieval_gate(datasets, macro)

    assert gate['retrieval_authorized']
    assert gate['selected_policy'] == 'additive_head95_bm25'
