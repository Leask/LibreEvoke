import argparse
import json

import numpy as np

from scripts.train_m630_dense_calibrated_scorer import FEATURES
from scripts.train_m630_dense_calibrated_scorer import evaluate_rows
from scripts.train_m630_dense_calibrated_scorer import feature_vector
from scripts.train_m630_dense_calibrated_scorer import run
from scripts.train_m630_dense_calibrated_scorer import train_dense_calibrated_scorer


def test_feature_vector_excludes_ids_bm25_fused_and_dense_labels() -> None:
    row = {
        'atom_signed_dot': 2.0,
        'bm25_score': 99.0,
        'dataset': 'must-not-be-feature',
        'dense_rank': 1,
        'dense_target_raw': 1.0,
        'doc_id': 'audit-only',
        'fused_score': 3.0,
        'p1_rank': 4,
        'p1_score': 1.5,
        'p1_zscore': 0.8,
        'query_id': 'audit-only',
    }

    for forbidden in (
        'bm25_score',
        'dataset',
        'dense_rank',
        'dense_target_raw',
        'doc_id',
        'fused_score',
        'query_id',
    ):
        assert forbidden not in FEATURES

    vector = feature_vector(row)

    assert len(vector) == len(FEATURES)
    assert vector[FEATURES.index('p1_rr')] == 0.25
    assert vector[FEATURES.index('p1_score')] == 1.5
    assert vector[FEATURES.index('atom_signed_dot')] == 2.0


def test_listwise_training_moves_dense_target_above_p1_tail() -> None:
    rows = []
    for query_id in ('q1', 'q2', 'q3'):
        rows.extend([
            {
                'atom_signed_dot': 8.0,
                'candidate_present': True,
                'dataset': 'toy',
                'dense_rank': 1,
                'dense_target_raw': 1.0,
                'doc_id': f'{query_id}_dense',
                'label': 1,
                'p1_rank': 120,
                'p1_score': 0.1,
                'p1_zscore': 0.1,
                'qrel_count_total': 1.0,
                'qrel_ideal_dcg_10': 1.0,
                'query_id': query_id,
                'rel_score': 1.0,
                'split': 'train',
            },
            {
                'atom_signed_dot': 0.0,
                'candidate_present': True,
                'dataset': 'toy',
                'dense_rank': None,
                'dense_target_raw': 0.0,
                'doc_id': f'{query_id}_head',
                'label': 0,
                'p1_rank': 1,
                'p1_score': 2.0,
                'p1_zscore': 2.0,
                'qrel_count_total': 1.0,
                'qrel_ideal_dcg_10': 1.0,
                'query_id': query_id,
                'rel_score': 0.0,
                'split': 'train',
            },
        ])

    model, stats = train_dense_calibrated_scorer(
        rows,
        epochs=30,
        baseline_anchor_weight=0.0,
        l2_weight=0.0,
        learning_rate=0.05,
        max_rows_per_query=8,
    )
    matrix = np.asarray(
        [feature_vector(rows[1]), feature_vector(rows[0])],
        dtype=np.float64,
    )
    scores = model.decision_function(matrix)

    assert stats['dense_positive_train_rows'] == 3
    assert scores[1] > scores[0]


def test_evaluate_rows_uses_full_qrels_denominator() -> None:
    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'dense_rank': 1,
            'dense_target_raw': 1.0,
            'doc_id': 'hit',
            'label': 1,
            'p1_rank': 1,
            'qrel_count_total': 2.0,
            'qrel_ideal_dcg_10': 2.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'split': 'eval',
        },
    ]

    payload = evaluate_rows(rows, model=None, split='eval')

    assert payload['macro']['recall_at_100'] == 0.5
    assert payload['macro']['candidate_upper_bound'] == 0.5


def test_run_writes_m630_dense_calibrated_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm630.jsonl'
    rows = []
    for split, query_ids in (('train', ('q1', 'q2')), ('eval', ('q3',))):
        for query_id in query_ids:
            rows.extend([
                {
                    'atom_signed_dot': 8.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': 1,
                    'dense_target_raw': 1.0,
                    'doc_id': f'{query_id}_dense',
                    'label': 1,
                    'p1_rank': 120,
                    'p1_score': 0.1,
                    'p1_zscore': 0.1,
                    'qrel_count_total': 1.0,
                    'qrel_ideal_dcg_10': 1.0,
                    'query_id': query_id,
                    'rel_score': 1.0,
                    'split': split,
                },
            ])
            negative_count = 1 if split == 'train' else 119
            for index in range(negative_count):
                rows.append({
                    'atom_signed_dot': 0.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': None,
                    'dense_target_raw': 0.0,
                    'doc_id': f'{query_id}_head_{index}',
                    'label': 0,
                    'p1_rank': index + 1,
                    'p1_score': 2.0,
                    'p1_zscore': 2.0,
                    'qrel_count_total': 1.0,
                    'qrel_ideal_dcg_10': 1.0,
                    'query_id': query_id,
                    'rel_score': 0.0,
                    'split': split,
                })
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        baseline_anchor_weight=0.0,
        epochs=30,
        hard_negatives=4,
        input_jsonl=input_path,
        l2_weight=0.0,
        learning_rate=0.05,
        loss_mode='listwise',
        max_iter=100,
        max_pairs_per_query=64,
        max_rows_per_query=8,
        min_map_delta=0.0,
        min_recall_delta=0.5,
        model_json=tmp_path / 'model.json',
        mrr_regression_tolerance=1.0,
        ndcg_regression_tolerance=1.0,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        output_root=tmp_path,
    ))

    assert payload['candidate']['macro']['recall_at_100'] == 1.0
    assert payload['gate_status'] == 'dense_calibration_gate_passed'
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.md').exists()
