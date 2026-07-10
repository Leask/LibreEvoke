from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'research_sae_m1542_corpus_route_posting_capacity.py'
SPEC = importlib.util.spec_from_file_location('m1542_capacity', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_spherical_kmeans_is_deterministic_and_normalized() -> None:
    documents = MODULE.normalize_rows(
        np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1]],
            dtype=np.float32,
        )
    )

    first, assignments, _history = MODULE.spherical_kmeans(
        documents, clusters=2, iterations=10, seed=7
    )
    second, second_assignments, _history = MODULE.spherical_kmeans(
        documents, clusters=2, iterations=10, seed=7
    )

    assert np.allclose(first, second)
    assert np.array_equal(assignments, second_assignments)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    assert len(set(assignments.tolist())) == 2


def test_route_candidates_honors_unique_budget_and_counts_duplicates() -> None:
    index = MODULE.RouteIndex(
        centroids=np.asarray([[1.0, 0.0], [0.8, 0.2]], dtype=np.float32),
        postings=(
            ((0, 1.0), (1, 0.9)),
            ((1, 0.8), (2, 0.7), (3, 0.6)),
        ),
        assignments_per_document=2,
    )

    indices, _scores, reads, probes = MODULE.route_candidates(
        index,
        np.asarray([1.0, 0.0], dtype=np.float32),
        candidate_budget=3,
    )

    assert indices.tolist() == [0, 1, 2]
    assert reads == 4
    assert probes == 2


def metric_row(value: float, overlap: float = 1.0, reads: float = 0.15):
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
        'posting_read_ratio_mean': reads,
        'raw_union_ratio_mean': 0.15,
        'rerank_ratio_mean': 0.15,
    }


def test_dual_route_gate_allows_measured_duplicate_read_overhead() -> None:
    datasets = []
    for name, value in (('a', 0.96), ('b', 0.97), ('c', 0.91)):
        datasets.append(
            {
                'dataset': name,
                'variants': {
                    'exact_bge_dense': metric_row(1.0),
                    'a2_b15_dense_upper': metric_row(1.0, overlap=0.95),
                    'a2_b15_tail256_int8': metric_row(value, reads=0.25),
                },
            }
        )

    gate = MODULE.route_gate(datasets, assignments=2)

    assert gate['dataset_passes'] == 2
    assert gate['no_catastrophic_regression']
    assert gate['scale_authorized']
