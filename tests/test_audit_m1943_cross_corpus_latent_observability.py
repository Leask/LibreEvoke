from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import sparse

import scripts.audit_m1943_cross_corpus_latent_observability as audit


def test_rank_row_uses_stable_document_id_ties() -> None:
    row = sparse.csr_matrix(
        ([1.0, 2.0, 2.0], ([0, 0, 0], [0, 1, 2])),
        shape=(1, 3),
    )
    ordinals, values = audit.rank_row(row, ['c', 'b', 'a'], 3)
    assert ordinals.tolist() == [2, 1, 0]
    assert values.tolist() == [2.0, 2.0, 1.0]


def test_oracle_labels_exclude_existing_query_support() -> None:
    documents = sparse.csr_matrix(np.asarray([
        [0.1, 0.9, 0.0, 0.8],
        [0.9, 0.1, 0.7, 0.2],
    ], dtype=np.float32))
    query = sparse.csr_matrix(np.asarray([[0.0, 0.0, 0.0, 1.0]]))
    targets, harms, contrast = audit.oracle_latent_labels(
        documents=documents,
        query=query,
        missed_positive_ordinals=[0],
        competitor_ordinals=[1],
        target_k=4,
    )
    assert targets.tolist() == [1]
    assert set(harms.tolist()) == {0, 2}
    assert contrast[3] == 0.0


def test_proposal_is_qrels_free_and_excludes_query_support() -> None:
    documents = sparse.csr_matrix(np.asarray([
        [0.1, 0.8, 0.0],
        [0.9, 0.1, 0.7],
        [0.2, 0.9, 0.0],
    ], dtype=np.float32))
    query = sparse.csr_matrix(np.asarray([[0.0, 1.0, 0.0]]))
    proposal, maxima = audit.proposal_dimensions(
        documents=documents,
        query=query,
        bm25_ordinals=[2],
        semantic_ordinals=[2],
        head_ordinals=[0],
        boundary_ordinals=[1, 2],
        proposal_k=3,
    )
    assert 1 not in proposal
    assert set(proposal.tolist()) == {0, 2}
    assert all(maxima['proposal_score'][proposal] > 0.0)


def test_entropy_detects_universal_latent_collapse() -> None:
    frequencies = np.asarray([9, 2, 1], dtype=np.float64)
    summary = audit.entropy_summary(
        [[0, 1], [0], [0, 2], [0]],
        frequencies,
        10,
    )
    assert summary['max_query_share'] == 1.0
    assert summary['normalized_entropy'] < 1.0
    assert summary['document_df_ratio_max'] == 0.9


def test_target_visibility_separates_source_and_ranking_failure() -> None:
    maxima = {
        'bm25': np.asarray([0.0, 0.5, 0.0]),
        'semantic': np.asarray([0.0, 0.0, 0.0]),
        'boundary': np.asarray([0.0, 0.0, 0.0]),
        'source_max': np.asarray([0.0, 0.5, 0.0]),
        'proposal_score': np.asarray([0.0, 0.4, -0.1]),
    }
    result = audit.target_visibility(
        targets={1, 2},
        proposal=set(),
        maxima=maxima,
        full_tail_max=np.asarray([0.0, 0.5, 0.7]),
    )
    assert result['source_union'] == 1
    assert result['source_full_tail'] == 2
    assert result['positive_score'] == 1
    assert result['proposal'] == 0
    assert result['proposal_ranks'] == [1]


def test_lodo_auc_finds_cross_dataset_observable_signal() -> None:
    records = []
    for dataset_offset, dataset in enumerate(('a', 'b', 'c')):
        for index in range(20):
            target = int(index % 2 == 0)
            value = float(target * 2 - 1) + dataset_offset * 0.01
            features = {name: 0.0 for name in audit.FEATURE_NAMES}
            features['proposal_score'] = value
            records.append({
                'dataset': dataset,
                'features': features,
                'harm': 1 - target,
                'target': target,
            })
    result = audit.lodo_auc(records, ('a', 'b', 'c'))
    assert result['pooled_auc'] == 1.0
    assert all(fold['auc'] == 1.0 for fold in result['folds'])


def test_build_gates_requires_every_predeclared_condition() -> None:
    args = SimpleNamespace(
        maximum_target_query_share=0.25,
        minimum_datasets=4,
        minimum_fold_auc=0.55,
        minimum_lodo_auc=0.60,
        minimum_lodo_folds=3,
        minimum_proposal_hit_rate=0.25,
        minimum_proposal_target_recall=0.50,
        minimum_row_proposal_hit_rate=0.10,
        minimum_row_proposal_target_recall=0.25,
        minimum_residual_queries_per_dataset=8,
        minimum_target_entropy=0.50,
        minimum_target_queries=64,
    )
    rows = {
        dataset: {
            'counters': {'residual_queries': 20},
            'proposal_any_target_hit_rate': 0.75,
            'proposal_target_recall': 0.75,
            'target_entropy': {
                'target_assignments': 40,
                'target_queries': 20,
            },
        }
        for dataset in ('a', 'b', 'c', 'd')
    }
    entropy = {
        'max_query_share': 0.10,
        'normalized_entropy': 0.80,
        'target_queries': 80,
    }
    lodo = {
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
        entropy=entropy,
        lodo=lodo,
    )
    assert gates['authorize_residual_training'] is True
    rows['d']['proposal_target_recall'] = 0.0
    rows['d']['proposal_any_target_hit_rate'] = 0.0
    gates = audit.build_gates(
        args=args,
        datasets=tuple(rows),
        rows=rows,
        entropy=entropy,
        lodo=lodo,
    )
    assert gates['authorize_residual_training'] is False
