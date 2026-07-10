from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1544_clustered_coordinate_blocks.py'
SPEC = importlib.util.spec_from_file_location('m1544_blocks', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_block_candidates_prefers_semantically_aligned_block() -> None:
    positive = MODULE.PostingBlock(
        documents=(0, 1),
        centroid=np.asarray([1.0, 0.0], dtype=np.float32),
        max_anchor_abs=1.0,
    )
    negative = MODULE.PostingBlock(
        documents=(2, 3),
        centroid=np.asarray([0.0, 1.0], dtype=np.float32),
        max_anchor_abs=2.0,
    )
    index = MODULE.BlockIndex(
        blocks={(0, 1): (negative, positive)},
        total_blocks=2,
        total_edges=4,
        summary_bytes_fp16=8,
    )

    candidates, reads, scans = MODULE.block_candidates(
        index,
        np.asarray([1.0, 0.0], dtype=np.float32),
        np.asarray([1.0, 0.0], dtype=np.float32),
        union_budget=2,
        posting_read_budget=4,
    )

    assert candidates.tolist() == [0, 1]
    assert reads == 2
    assert scans == 2


def test_block_candidates_counts_duplicate_reads() -> None:
    first = MODULE.PostingBlock(
        documents=(0, 1),
        centroid=np.asarray([1.0, 0.0], dtype=np.float32),
        max_anchor_abs=2.0,
    )
    second = MODULE.PostingBlock(
        documents=(1, 2),
        centroid=np.asarray([1.0, 0.0], dtype=np.float32),
        max_anchor_abs=1.0,
    )
    index = MODULE.BlockIndex(
        blocks={(0, 1): (first,), (1, 1): (second,)},
        total_blocks=2,
        total_edges=4,
        summary_bytes_fp16=8,
    )

    candidates, reads, _scans = MODULE.block_candidates(
        index,
        np.asarray([1.0, 1.0], dtype=np.float32),
        np.asarray([1.0, 0.0], dtype=np.float32),
        union_budget=3,
        posting_read_budget=4,
    )

    assert candidates.tolist() == [0, 1, 2]
    assert reads == 4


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
        'posting_read_ratio_mean': 0.25,
        'raw_union_ratio_mean': 0.15,
        'rerank_ratio_mean': 0.15,
    }


def test_gate_rejects_two_passes_when_third_row_is_unsafe() -> None:
    datasets = []
    for name, value in (('a', 0.96), ('b', 0.97), ('c', 0.89)):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'exact_bge_dense': metric_row(1.0),
                    'block_dense_upper': metric_row(1.0, overlap=0.95),
                    'block_tail256_int8': metric_row(value),
                },
            }
        )

    gate = MODULE.gate_results(datasets)

    assert gate['dataset_passes'] == 2
    assert not gate['no_catastrophic_regression']
    assert not gate['scale_authorized']
