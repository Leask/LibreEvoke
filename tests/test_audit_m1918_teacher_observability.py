from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import scripts.audit_m1918_teacher_observability as audit


def make_passage(doc_id: str, text: str) -> dict[str, str]:
    return {'doc_id': doc_id, 'title': '', 'text': text}


def test_select_rows_is_order_independent(tmp_path: Path) -> None:
    rows = [
        {
            'query_hash': f'hash-{index}',
            'query_id': f'q{index}',
        }
        for index in range(10)
    ]
    first = tmp_path / 'first.jsonl'
    second = tmp_path / 'second.jsonl'
    first.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    second.write_text(
        ''.join(json.dumps(row) + '\n' for row in reversed(rows)),
        encoding='utf-8',
    )
    selected_first = audit.select_rows(first, 4, 1918)
    selected_second = audit.select_rows(second, 4, 1918)
    assert [row['query_hash'] for row in selected_first] == [
        row['query_hash'] for row in selected_second
    ]


def test_build_surface_keeps_query_local_labels() -> None:
    selected = {
        'train': [
            {
                'query_id': 'q1',
                'query_hash': 'h1',
                'query': 'query one',
                'subset': 'nq',
                'positive_passages': [make_passage('d1', 'positive')],
                'negative_passages': [make_passage('d2', 'negative')],
            }
        ],
        'heldout': [
            {
                'query_id': 'q2',
                'query_hash': 'h2',
                'query': 'query two',
                'subset': 'fever',
                'positive_passages': [make_passage('d3', 'positive')],
                'negative_passages': [make_passage('d4', 'negative')],
            }
        ],
    }
    queries, documents = audit.build_surface(selected)
    assert len(queries) == 2
    assert len(documents) == 4
    assert not queries[0].positive_keys & queries[0].negative_keys


def test_rank_indices_filters_zero_sparse_scores() -> None:
    scores = np.asarray([0.0, 2.0, 1.0, 0.0], dtype=np.float32)
    keys = ['a', 'b', 'c', 'd']
    assert audit.rank_indices(scores, keys, 3, positive_only=True) == [1, 2]


def test_ranking_metrics() -> None:
    scores = {'p': 2.0, 'n1': 1.0, 'n2': 0.0}
    metrics = audit.ranking_metrics(scores, {'p'}, {'n1', 'n2'})
    assert metrics == {
        'positive_top1': 1.0,
        'positive_mrr': 1.0,
        'positive_recall_at_5': 1.0,
        'positive_recall_at_10': 1.0,
        'pairwise_accuracy': 1.0,
    }


def test_summarize_records_measures_complementarity() -> None:
    candidates = [
        {'key': 'p', 'label': 'positive'},
        {'key': 'n', 'label': 'negative'},
    ]
    perfect = audit.ranking_metrics({'p': 2.0, 'n': 1.0}, {'p'}, {'n'})
    failed = audit.ranking_metrics({'p': 1.0, 'n': 2.0}, {'p'}, {'n'})
    record = {
        'subset': 'nq',
        'candidates': candidates,
        'metrics': {
            'opensearch': perfect,
            'm1914': failed,
            'pplx': failed,
        },
        'retrieval': {
            'opensearch': ['p'],
            'm1914': ['n'],
            'pplx': ['n'],
        },
    }
    summary = audit.summarize_records([record])
    pair = summary['complementarity']['opensearch_vs_pplx']
    assert pair['left_only']['rate'] == 1.0


def test_load_m1917_gate_requires_both_parent_signals(tmp_path: Path) -> None:
    path = tmp_path / 'm1917.json'
    path.write_text(
        json.dumps(
            {
                'schema': 'm1917_parent_complementarity_v1',
                'macro': {
                    'dense_teacher_gates': {
                        parent: {
                            'dense_only_share': dense,
                            'sparse_only_share': sparse,
                            'pure_pplx_imitation_rejected': True,
                        }
                        for parent, dense, sparse in (
                            ('opensearch', 0.07, 0.06),
                            ('m1914', 0.08, 0.05),
                        )
                    }
                },
            }
        ),
        encoding='utf-8',
    )
    gate = audit.load_m1917_gate(path)
    assert gate['pplx_unique_share_floor'] == 0.07
    assert gate['sparse_unique_share_floor'] == 0.05
