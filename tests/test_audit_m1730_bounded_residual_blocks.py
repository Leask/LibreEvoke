from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'audit_m1730_bounded_residual_blocks.py'
SPEC = importlib.util.spec_from_file_location('m1730_blocks', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_projection_round_trip_has_expected_shape() -> None:
    values = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    projection = MODULE.fit_projection(values, rank=2, quantile=0.999)
    codes = MODULE.encode_projection(values.numpy(), projection)
    decoded = MODULE.decode_projection(codes, projection)
    assert codes.shape == (4, 2)
    assert decoded.shape == values.shape


def test_geometric_chunks_cover_once_and_respect_size() -> None:
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(40, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    documents = np.arange(40, dtype=np.int32)
    chunks = MODULE.geometric_chunks(
        documents,
        vectors,
        block_size=16,
        iterations=5,
    )
    assert max(len(chunk) for chunk in chunks) <= 16
    assert sorted(np.concatenate(chunks).tolist()) == documents.tolist()


def test_quantized_block_bound_covers_every_document() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.8, 0.0, 0.6],
        ],
        dtype=np.float32,
    )
    projection = MODULE.PCAProjection(
        mean=np.zeros(3, dtype=np.float32),
        basis=np.eye(3, 2, dtype=np.float32),
        scale=np.ones(2, dtype=np.float32) / 127.0,
    )
    block = MODULE.make_block(
        np.arange(3, dtype=np.int32),
        vectors,
        projection,
    )
    query = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    coefficients = block.summary_codes.astype(np.float32) * projection.scale
    upper = float(query @ projection.mean + query[:2] @ coefficients + block.radius)
    assert upper + 1.0e-6 >= float(np.max(vectors @ query))


def test_gate_rejects_compact_score_below_ratio() -> None:
    exact = {
        'unified_overlap_at_10': MODULE.EXPECTED_M1727[10],
        'unified_overlap_at_100': MODULE.EXPECTED_M1727[100],
        'unified_overlap_at_256': MODULE.EXPECTED_M1727[256],
    }
    compact = {name: value * 0.90 for name, value in exact.items()}
    result = {
        'exact_all_candidates': exact,
        'compact_all_candidates': compact,
        'exact_safe_blocks': exact,
        'compact_safe_blocks': compact,
        'cost': {
            'summary_scans': {'mean': 100.0, 'p95': 120.0},
            'decoded_unique_documents': {'mean': 300.0, 'p95': 500.0},
            'semantic_posting_read_ratio': 0.18,
            'max_df_ratio': 0.01,
        },
    }
    decision, _gate = MODULE.decide(
        result,
        assignment_parity=1.0,
        bytes_per_document=200.0,
    )
    assert decision == 'stop_m1730_bounded_residual_blocks'
