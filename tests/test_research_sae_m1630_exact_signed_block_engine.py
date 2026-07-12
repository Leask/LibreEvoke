from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'research_sae_m1630_exact_signed_block_engine',
    SCRIPTS / 'research_sae_m1630_exact_signed_block_engine.py',
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def make_index(matrix: np.ndarray) -> object:
    return MODULE.build_index(
        tuple(f'd{index}' for index in range(len(matrix))),
        matrix.astype(np.float32),
        active=matrix.shape[1],
        sketch_dims=1,
    )


def test_signed_metadata_keeps_negative_channel_magnitudes() -> None:
    index = make_index(np.asarray([[1.0, -2.0], [-3.0, 4.0]]))
    metadata = MODULE.build_signed_metadata(index, block_size=2)
    assert metadata.maxes[(0, -1)][0] == 3.0
    assert metadata.maxes[(1, -1)][0] == 2.0


def test_exact_block_query_matches_full_signed_ranking() -> None:
    matrix = np.asarray(
        [
            [1.0, 0.5],
            [-1.0, 2.0],
            [0.2, -1.0],
            [0.8, 0.1],
        ],
        dtype=np.float32,
    )
    index = make_index(matrix)
    metadata = MODULE.build_signed_metadata(index, block_size=2)
    query = np.asarray([0.7, -0.4], dtype=np.float32)
    expected, _scores = MODULE.exact_sparse_ranking(index, query, limit=3)
    actual, cost, opened = MODULE.exact_block_query(
        index,
        metadata,
        query,
        top_k=3,
        block_size=2,
    )
    assert actual == expected
    assert cost['decoded_full_ratio'] <= 1.0
    assert len(opened) == cost['documents_finalized']


def test_exact_block_query_handles_negative_scores_and_partial_block() -> None:
    matrix = np.asarray(
        [
            [-1.0, 0.0],
            [-2.0, 0.0],
            [-3.0, 0.0],
            [-4.0, 0.0],
            [-5.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = make_index(matrix)
    metadata = MODULE.build_signed_metadata(index, block_size=2)
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    expected, _scores = MODULE.exact_sparse_ranking(index, query, limit=3)
    actual, cost, opened = MODULE.exact_block_query(
        index,
        metadata,
        query,
        top_k=3,
        block_size=2,
    )
    assert actual == expected
    assert cost['opened_blocks'] == 3.0
    assert opened.tolist() == [0, 1, 2, 3, 4]


def test_balanced_active_order_enables_safe_cluster_pruning() -> None:
    matrix = np.asarray(
        [
            [10.0, 0.0],
            [0.0, 10.0],
            [9.0, 0.0],
            [0.0, 9.0],
            [8.0, 0.0],
            [0.0, 8.0],
            [7.0, 0.0],
            [0.0, 7.0],
        ],
        dtype=np.float32,
    )
    source = make_index(matrix)
    order = MODULE.balanced_active_order(matrix, block_size=2)
    clustered = MODULE.reorder_index(source, order)
    metadata = MODULE.build_signed_metadata(clustered, block_size=2)
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    expected, _scores = MODULE.exact_sparse_ranking(
        clustered,
        query,
        limit=2,
    )
    actual, cost, _opened = MODULE.exact_block_query(
        clustered,
        metadata,
        query,
        top_k=2,
        block_size=2,
    )
    assert actual == expected
    assert sorted(order.tolist()) == list(range(len(matrix)))
    assert cost['skip_block_ratio'] > 0.0


def test_fixed_overlap_uses_requested_depth() -> None:
    assert MODULE.fixed_overlap(['a'], ['a', 'b'], 2) == 0.5
