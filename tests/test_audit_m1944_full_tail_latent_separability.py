from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import sparse

import scripts.audit_m1944_full_tail_latent_separability as audit


def test_full_tail_features_preserve_rank_information() -> None:
    documents = sparse.csr_matrix(np.asarray([
        [0.0, 1.0],
        [2.0, 0.0],
        [1.0, 3.0],
    ], dtype=np.float32))
    result = audit.full_tail_features(
        documents,
        [0, 1, 2],
        np.asarray([0, 1]),
        first_rank=96,
        candidate_k=1000,
    )
    assert result['max'].tolist() == [2.0, 3.0]
    assert np.allclose(result['presence'], [2 / 3, 2 / 3])
    assert result['first_rank_fraction'][1] == 0.096
    assert result['rank_weighted_mean'][0] > 0.0


def test_source_dimensions_exclude_existing_query_support() -> None:
    maxima = {
        'bm25': np.asarray([1.0, 0.0, 0.0]),
        'semantic': np.asarray([0.0, 2.0, 0.0]),
        'head': np.asarray([0.5, 0.0, 0.0]),
    }
    query = sparse.csr_matrix(np.asarray([[1.0, 0.0, 0.0]]))
    source, source_max, proposal = audit.source_dimensions(
        maxima=maxima,
        full_tail_max=np.asarray([0.0, 0.0, 3.0]),
        query=query,
    )
    assert source.tolist() == [1, 2]
    assert source_max[0] == 0.0
    assert proposal[0] == 0.0


def test_diagnostic_dimensions_keep_labels_and_hard_neutrals() -> None:
    dimensions, counts = audit.diagnostic_dimensions(
        source=np.asarray([0, 1, 2, 3, 4]),
        proposal_score=np.asarray([0.1, 0.2, 0.3, 0.4, 0.5]),
        targets={0},
        harms={1},
        hard_neutral_k=2,
    )
    assert dimensions.tolist() == [0, 1, 3, 4]
    assert counts == {
        'hard_neutral': 2,
        'visible_harm': 1,
        'visible_target': 1,
    }


def make_records() -> list[dict[str, object]]:
    records = []
    for dataset_offset, dataset in enumerate(('a', 'b', 'c', 'd')):
        for index in range(24):
            target = int(index % 3 == 0)
            harm = int(index % 3 == 1)
            value = float(target * 2 - 1) + dataset_offset * 0.01
            features = {name: 0.0 for name in audit.FEATURE_NAMES}
            features['full_tail_rank_weighted_mean'] = value
            records.append({
                'dataset': dataset,
                'features': features,
                'harm': harm,
                'target': target,
            })
    return records


def test_lodo_auc_handles_target_harm_and_rest() -> None:
    records = make_records()
    datasets = ('a', 'b', 'c', 'd')
    harm = audit.lodo_auc(records, datasets, mode='target_vs_harm')
    rest = audit.lodo_auc(records, datasets, mode='target_vs_rest')
    assert harm['pooled_auc'] == 1.0
    assert rest['pooled_auc'] == 1.0


def test_build_gates_requires_quality_and_cost() -> None:
    args = SimpleNamespace(
        maximum_source_dimensions_mean=20_000.0,
        maximum_source_dimensions_p95=30_000.0,
        maximum_source_postings_p95=150_000.0,
        minimum_datasets=4,
        minimum_fold_auc=0.55,
        minimum_lodo_folds=3,
        minimum_residual_queries_per_dataset=8,
        minimum_row_source_target_recall=0.90,
        minimum_source_target_recall=0.95,
        minimum_target_harm_auc=0.60,
        minimum_target_rest_auc=0.65,
    )
    rows = {
        dataset: {
            'counters': {'residual_queries': 20},
            'source_dimensions_mean': 10_000.0,
            'source_dimensions_p95': 15_000.0,
            'source_postings_p95': 100_000.0,
            'target_assignments': 100,
            'target_source_recall': 1.0,
        }
        for dataset in ('a', 'b', 'c', 'd')
    }
    result = {
        'folds': [
            {'auc': 0.70, 'heldout_dataset': dataset}
            for dataset in rows
        ],
        'pooled_auc': 0.70,
    }
    gates = audit.build_gates(
        args=args,
        datasets=tuple(rows),
        rows=rows,
        lodo={
            'target_vs_harm': result,
            'target_vs_rest': result,
        },
    )
    assert gates['authorize_selector_canary'] is True
    rows['d']['source_dimensions_p95'] = 40_000.0
    gates = audit.build_gates(
        args=args,
        datasets=tuple(rows),
        rows=rows,
        lodo={
            'target_vs_harm': result,
            'target_vs_rest': result,
        },
    )
    assert gates['authorize_selector_canary'] is False
