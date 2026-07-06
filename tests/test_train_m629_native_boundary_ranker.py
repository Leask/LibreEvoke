import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import FEATURES
from scripts.train_m629_native_boundary_ranker import evaluate_rows
from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m629_native_boundary_ranker import ranked_rows
from scripts.train_m629_native_boundary_ranker import run
from scripts.train_m629_native_boundary_ranker import train_pairwise_ranker


def test_feature_vector_excludes_ids_dataset_and_dense_reference() -> None:
    row = {
        'atom_signed_dot': 2.0,
        'boundary_distance_to_100': 40.0,
        'category': 'audit-only',
        'dataset': 'must-not-be-feature',
        'dense_hit_at_k': True,
        'dense_rank': 3,
        'doc_id': 'audit-only',
        'fused_rank': 140,
        'fused_score': 2.5,
        'fused_zscore': 1.5,
        'label': 1,
        'p1_rank': 5,
        'p1_score': 1.0,
        'p1_zscore': 0.5,
        'query_id': 'audit-only',
        'source_count': 2,
    }

    assert 'dataset' not in FEATURES
    assert 'dense_rank' not in FEATURES
    assert 'dense_hit_at_k' not in FEATURES
    assert 'category' not in FEATURES
    assert 'query_id' not in FEATURES
    assert 'doc_id' not in FEATURES

    vector = feature_vector(row)

    assert len(vector) == len(FEATURES)
    assert vector[FEATURES.index('p1_rr')] == 0.2
    assert vector[FEATURES.index('fused_rr')] == 1.0 / 140.0
    assert vector[FEATURES.index('has_p1')] == 1.0
    assert vector[FEATURES.index('atom_signed_dot')] == 2.0
    assert vector[FEATURES.index('boundary_distance_to_100')] == 40.0


def test_pairwise_ranker_prefers_under_ranked_positive_signal() -> None:
    rows = [
        {
            'atom_signed_dot': 4.0,
            'boundary_category': 'candidate_present_positive',
            'dataset': 'toy',
            'doc_id': 'p1',
            'fused_rank': 150,
            'label': 1,
            'p1_score': 4.0,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'atom_signed_dot': 0.0,
            'boundary_category': 'top100_negative',
            'dataset': 'toy',
            'doc_id': 'n1',
            'fused_rank': 1,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'split': 'train',
        },
        {
            'atom_signed_dot': 3.0,
            'boundary_category': 'candidate_present_positive',
            'dataset': 'toy',
            'doc_id': 'p2',
            'fused_rank': 140,
            'label': 1,
            'p1_score': 3.0,
            'query_id': 'q2',
            'split': 'train',
        },
        {
            'atom_signed_dot': 0.1,
            'boundary_category': 'top100_negative',
            'dataset': 'toy',
            'doc_id': 'n2',
            'fused_rank': 2,
            'label': 0,
            'p1_score': 0.1,
            'query_id': 'q2',
            'split': 'train',
        },
    ]

    model, stats = train_pairwise_ranker(
        rows,
        boundary_hard_rank=300,
        features=FEATURES,
        hard_negatives=4,
        max_iter=100,
        max_pairs_per_query=8,
        regularization_c=1.0,
        tail_positive_weight=6.0,
        under_ranked_positive_weight=4.0,
    )
    scores = model.decision_function(np.asarray([
        feature_vector(rows[1]),
        feature_vector(rows[0]),
    ], dtype=np.float64))

    assert stats['pair_count'] == 2
    assert stats['under_ranked_positive_count'] == 2
    assert scores[1] > scores[0]


def test_evaluate_rows_counts_promotions_and_displacements() -> None:
    class ScoreByP1:
        def decision_function(self, matrix):
            return matrix[:, FEATURES.index('p1_score')]

    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'old_positive',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 100,
            'p1_score': 0.0,
            'split': 'eval',
        },
        {
            'candidate_present': True,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'new_positive',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 101,
            'p1_score': 10.0,
            'split': 'eval',
        },
    ]
    for rank in range(1, 100):
        rows.append({
            'candidate_present': True,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': f'n{rank}',
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': rank,
            'p1_score': 0.1,
            'split': 'eval',
        })

    payload = evaluate_rows(
        rows,
        model=ScoreByP1(),
        model_blend_alpha=1.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )

    counts = payload['promotion_counts']
    assert counts['baseline_positive_top100'] == 1
    assert counts['candidate_positive_top100'] == 1
    assert counts['under_ranked_positive_promoted'] == 1
    assert counts['top100_positive_displaced'] == 1


def test_run_writes_m629_guarded_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm629.jsonl'
    rows = [
        {
            'atom_signed_dot': 4.0,
            'boundary_distance_to_100': 20.0,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'p1',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 120,
            'p1_score': 4.0,
            'split': 'train',
        },
        {
            'atom_signed_dot': 0.0,
            'boundary_distance_to_100': -99.0,
            'dataset': 'toy',
            'query_id': 'q1',
            'doc_id': 'n1',
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': 1,
            'p1_score': 0.0,
            'split': 'train',
        },
        {
            'atom_signed_dot': 4.0,
            'boundary_distance_to_100': 20.0,
            'dataset': 'toy',
            'query_id': 'q2',
            'doc_id': 'p2',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 120,
            'p1_score': 4.0,
            'split': 'eval',
        },
    ]
    for rank in range(1, 112):
        rows.append({
            'atom_signed_dot': 0.0,
            'boundary_distance_to_100': float(rank - 100),
            'dataset': 'toy',
            'query_id': 'q2',
            'doc_id': f'n2_{rank:03d}',
            'label': 0,
            'rel_score': 0.0,
            'fused_rank': rank,
            'p1_score': 0.0,
            'split': 'eval',
        })
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        boundary_hard_rank=300,
        hard_negatives=4,
        input_jsonl=input_path,
        max_iter=100,
        max_pairs_per_query=8,
        model_blend_alpha_grid=[1.0],
        model_json=tmp_path / 'model.json',
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        output_root=tmp_path,
        preserve_top_k_grid=[0],
        regularization_c=1.0,
        rerank_max_rank_grid=[0],
        tail_positive_weight=6.0,
        under_ranked_positive_weight=4.0,
    ))

    assert payload['best_result']['candidate']['macro']['mrr_at_20'] == 1.0
    assert payload['best_result']['gate_status'] == 'offline_gate_passed'
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.md').exists()


def test_ranked_rows_preserves_head_and_window() -> None:
    class ScoreByP1:
        def decision_function(self, matrix):
            return matrix[:, FEATURES.index('p1_score')]

    rows = [
        {'doc_id': 'd1', 'fused_rank': 1, 'p1_score': 0.0},
        {'doc_id': 'd2', 'fused_rank': 50, 'p1_score': 0.0},
        {'doc_id': 'd3', 'fused_rank': 500, 'p1_score': 999.0},
    ]

    ranked = ranked_rows(
        rows,
        model=ScoreByP1(),
        model_blend_alpha=1.0,
        preserve_top_k=1,
        rerank_max_rank=100,
    )

    assert [row['doc_id'] for row in ranked] == ['d1', 'd2', 'd3']
