import argparse
import json

from scripts.train_m632_support_aware_output_head import FEATURES
from scripts.train_m632_support_aware_output_head import failure_decomposition
from scripts.train_m632_support_aware_output_head import feature_vector
from scripts.train_m632_support_aware_output_head import load_rows
from scripts.train_m632_support_aware_output_head import run


def test_feature_vector_excludes_forbidden_training_fields() -> None:
    row = {
        'bm25_score': 9.0,
        'dataset': 'forbidden',
        'dense_rank': 1,
        'dense_target_raw': 1.0,
        'doc_id': 'forbidden',
        'fused_score': 8.0,
        'p1_rank': 4,
        'p1_score': 1.5,
        'query_id': 'forbidden',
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
    assert vector[FEATURES.index('p1_score')] == 1.5


def test_failure_decomposition_counts_dense_tail_and_false_head() -> None:
    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'dense_rank': 1,
            'doc_id': 'tail',
            'label': 1,
            'p1_rank': 150,
            'qrel_count_total': 2.0,
            'query_id': 'q1',
            'split': 'eval',
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'dense_rank': None,
            'doc_id': 'head',
            'label': 0,
            'p1_rank': 10,
            'qrel_count_total': 2.0,
            'query_id': 'q1',
            'split': 'eval',
        },
    ]

    summary = failure_decomposition(rows)['macro']

    assert summary['candidate_miss'] == 1.0
    assert summary['dense_tail_under_ranked'] == 1.0
    assert summary['false_head_negative'] == 1.0


def test_run_trains_toy_head_and_writes_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm630.jsonl'
    rows = []
    for split, query_ids in (('train', ('q1', 'q2', 'q3')), ('eval', ('q4',))):
        for query_id in query_ids:
            rows.append({
                'atom_positive_mass': 10.0,
                'atom_negative_mass': 0.0,
                'atom_signed_dot': 10.0,
                'candidate_present': True,
                'dataset': 'toy',
                'dense_rank': 1,
                'dense_target_raw': 1.0,
                'doc_id': f'{query_id}_dense_tail',
                'label': 1,
                'p1_rank': 120,
                'p1_score': 0.1,
                'p1_zscore': 0.1,
                'qrel_count_total': 1.0,
                'qrel_ideal_dcg_10': 1.0,
                'query_id': query_id,
                'rel_score': 1.0,
                'split': split,
            })
            for index in range(1, 120):
                rows.append({
                    'atom_positive_mass': 0.0,
                    'atom_negative_mass': 10.0 if index <= 100 else 1.0,
                    'atom_signed_dot': -10.0 if index <= 100 else -1.0,
                    'candidate_present': True,
                    'dataset': 'toy',
                    'dense_rank': None,
                    'dense_target_raw': 0.0,
                    'doc_id': f'{query_id}_head_{index}',
                    'label': 0,
                    'p1_rank': index,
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
        anchor_weight=0.0,
        epochs=10,
        hidden_dim=8,
        input_jsonl=input_path,
        l2_weight=0.0,
        learning_rate=0.05,
        listwise_weight=1.0,
        max_pairs_per_query=64,
        max_rows_per_query=128,
        membership_weight=0.5,
        min_recall_delta=0.0,
        mrr_regression_tolerance=1.0,
        ndcg_regression_tolerance=1.0,
        output_root=tmp_path / 'out',
        pairwise_weight=1.0,
        preserve_top_k=20,
        surface='toy_surface',
        swap_budgets='10',
    ))

    assert payload['decision']['status'] == 'smoke_gate_passed'
    assert (tmp_path / 'out/m632_output_head_smoke.json').exists()
    assert (tmp_path / 'out/m632_linear_model.json').exists()


def test_load_rows_enriches_query_local_features(tmp_path) -> None:
    path = tmp_path / 'rows.jsonl'
    rows = [
        {
            'dataset': 'toy',
            'doc_id': 'd1',
            'p1_rank': 1,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'dataset': 'toy',
            'doc_id': 'd2',
            'p1_rank': 101,
            'query_id': 'q1',
            'split': 'train',
        },
    ]
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    loaded = load_rows(path)

    assert 'signed_margin_qz' in loaded[0]
    assert 'support_energy_minus_top100_mean' in loaded[1]
