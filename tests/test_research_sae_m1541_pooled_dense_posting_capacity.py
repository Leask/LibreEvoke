from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1541_pooled_dense_posting_capacity.py'
SPEC = importlib.util.spec_from_file_location('m1541_capacity', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def make_index() -> MODULE.CoordinateIndex:
    active = np.asarray(
        [
            [2.0, 0.0],
            [1.0, 3.0],
            [0.0, -4.0],
            [-5.0, 0.0],
        ],
        dtype=np.float32,
    )
    return MODULE.CoordinateIndex(
        doc_ids=('a', 'b', 'c', 'd'),
        doc_active=active,
        doc_sketch=MODULE.QuantizedSketch(
            values=np.zeros((4, 1), dtype=np.int8),
            scales=np.ones((1,), dtype=np.float32),
        ),
        projection=np.zeros((2, 1), dtype=np.float32),
        postings={
            (0, 1): ((0, 2.0), (1, 1.0)),
            (0, -1): ((3, -5.0),),
            (1, 1): ((1, 3.0),),
            (1, -1): ((2, -4.0),),
        },
    )


def test_budgeted_candidates_respects_edge_budget_and_sign() -> None:
    indices, scores, reads = MODULE.budgeted_candidates(
        make_index(),
        np.asarray([1.0, -2.0], dtype=np.float32),
        edge_budget=2,
    )

    assert reads == 2
    assert indices.tolist() == [0, 2]
    assert scores.tolist() == [2.0, 8.0]


def test_budgeted_candidates_accumulates_repeated_document() -> None:
    indices, scores, reads = MODULE.budgeted_candidates(
        make_index(),
        np.asarray([1.0, 1.0], dtype=np.float32),
        edge_budget=3,
    )

    assert reads == 3
    assert indices.tolist() == [0, 1]
    assert scores.tolist() == [2.0, 4.0]


def metric_row(value: float, overlap: float = 1.0) -> dict[str, object]:
    return {
        'quality': {
            'ndcg_at_10': value,
            'map_at_100': value,
            'recall_at_100': value,
            'mrr_at_20': value,
            'candidate_upper_bound': value,
            'touched_upper_bound': value,
        },
        'dense_overlap_at_10': overlap,
        'dense_overlap_at_100': overlap,
        'posting_read_ratio_mean': 0.15,
        'raw_union_ratio_mean': 0.14,
        'rerank_ratio_mean': 0.14,
    }


def test_gate_requires_two_rows_and_row_safety() -> None:
    datasets = []
    for name, value in (('a', 0.96), ('b', 0.97), ('c', 0.89)):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'exact_bge_dense': metric_row(1.0),
                    'b15_dense_upper': metric_row(1.0, overlap=0.95),
                    'b15_tail256_int8': metric_row(value),
                },
            }
        )

    gate = MODULE.gate_results(datasets)

    assert gate['dataset_passes'] == 2
    assert not gate['no_catastrophic_regression']
    assert not gate['scale_authorized']
