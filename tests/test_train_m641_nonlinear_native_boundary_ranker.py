import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import features_for_set
from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m641_nonlinear_native_boundary_ranker import M641TreeRanker
from scripts.train_m641_nonlinear_native_boundary_ranker import run
from scripts.train_m641_nonlinear_native_boundary_ranker import sample_training_rows
from scripts.train_m641_nonlinear_native_boundary_ranker import train_tree_ranker


def test_m641_uses_auditable_m629_feature_sets_only() -> None:
    features = features_for_set('cross')

    for forbidden in (
        'category',
        'dataset',
        'dense_hit_at_k',
        'dense_rank',
        'doc_id',
        'query_id',
    ):
        assert forbidden not in features

    row = {
        'atom_signed_dot': 2.0,
        'boundary_distance_to_100': 40.0,
        'dataset': 'audit-only',
        'dense_hit_at_k': True,
        'dense_rank': 1,
        'doc_id': 'audit-only',
        'fused_rank': 140,
        'label': 1,
        'p1_score': 1.0,
        'p1_score_qz': 0.5,
        'query_id': 'audit-only',
    }
    vector = feature_vector(row, features=features)

    assert len(vector) == len(features)
    assert vector[features.index('atom_x_boundary_distance')] == 80.0
    assert vector[features.index('atom_x_p1_qz')] == 1.0


def test_sample_training_rows_preserves_positive_and_boundary_groups() -> None:
    rows = []
    for index in range(10):
        rows.append({
            'dataset': 'toy',
            'query_id': f'q{index}',
            'doc_id': f'p{index}',
            'fused_rank': 150,
            'label': 1,
            'split': 'train',
        })
        rows.append({
            'dataset': 'toy',
            'query_id': f'q{index}',
            'doc_id': f'n{index}',
            'fused_rank': 120,
            'label': 0,
            'split': 'train',
        })

    sampled, stats = sample_training_rows(
        rows,
        max_train_rows=12,
        rng=np.random.default_rng(6411),
    )

    assert len(sampled) == 12
    assert stats['train_positive_rows'] == 10
    assert stats['train_boundary_negative_rows'] == 10
    assert any(int(row['label']) > 0 for row in sampled)
    assert any(int(row['label']) == 0 for row in sampled)


def test_train_tree_ranker_prefers_under_ranked_positive_signal() -> None:
    rows = []
    for query_index in range(24):
        rows.append({
            'atom_signed_dot': 4.0,
            'boundary_distance_to_100': 40.0,
            'dataset': 'toy',
            'doc_id': f'p{query_index}',
            'fused_rank': 140,
            'label': 1,
            'p1_score': 4.0,
            'query_id': f'q{query_index}',
            'split': 'train',
        })
        rows.append({
            'atom_signed_dot': 0.0,
            'boundary_distance_to_100': -80.0,
            'dataset': 'toy',
            'doc_id': f'n{query_index}',
            'fused_rank': 20,
            'label': 0,
            'p1_score': 0.0,
            'query_id': f'q{query_index}',
            'split': 'train',
        })

    args = argparse.Namespace(
        boundary_negative_weight=1.25,
        l2_regularization=0.0,
        learning_rate=0.1,
        max_iter=30,
        max_leaf_nodes=7,
        max_train_rows=100,
        min_samples_leaf=1,
        positive_weight=2.0,
        random_seed=6411,
        tail_negative_weight=0.75,
        tail_positive_weight=8.0,
        top100_negative_weight=2.0,
        under_ranked_positive_weight=6.0,
    )
    features = features_for_set('base')
    model, stats = train_tree_ranker(rows, args=args, features=features)
    scores = model.decision_function(np.asarray([
        feature_vector(rows[1], features=features),
        feature_vector(rows[0], features=features),
    ], dtype=np.float64))

    assert isinstance(model, M641TreeRanker)
    assert stats['label_positive_rows'] == 24
    assert stats['label_negative_rows'] == 24
    assert scores[1] > scores[0]


def test_run_writes_m641_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm641.jsonl'
    rows = []
    for query_index in range(16):
        split = 'train' if query_index < 12 else 'eval'
        rows.append({
            'atom_signed_dot': 4.0,
            'boundary_distance_to_100': 20.0,
            'candidate_present': True,
            'dataset': 'toy',
            'query_id': f'q{query_index}',
            'doc_id': f'p{query_index}',
            'label': 1,
            'rel_score': 1.0,
            'fused_rank': 120,
            'p1_score': 4.0,
            'split': split,
        })
        for rank in range(1, 121):
            rows.append({
                'atom_signed_dot': 0.0,
                'boundary_distance_to_100': float(rank - 100),
                'candidate_present': True,
                'dataset': 'toy',
                'query_id': f'q{query_index}',
                'doc_id': f'n{query_index}_{rank:03d}',
                'label': 0,
                'rel_score': 0.0,
                'fused_rank': rank,
                'p1_score': 0.0,
                'split': split,
            })
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        boundary_negative_weight=1.25,
        feature_set='base',
        input_jsonl=input_path,
        l2_regularization=0.0,
        learning_rate=0.1,
        m629_reference_map_delta=0.0,
        m629_reference_recall_delta=0.0,
        max_iter=30,
        max_leaf_nodes=7,
        max_train_rows=2000,
        min_samples_leaf=1,
        model_blend_alpha_grid=[1.0],
        model_json=tmp_path / 'model.json',
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        output_root=tmp_path,
        positive_weight=2.0,
        preserve_top_k_grid=[0],
        random_seed=6411,
        rerank_max_rank_grid=[0],
        tail_negative_weight=0.75,
        tail_positive_weight=8.0,
        top100_negative_weight=2.0,
        under_ranked_positive_weight=6.0,
    ))

    assert payload['best_result']['deltas']['recall_at_100'] > 0.0
    assert payload['promotion_status'] == 'nonlinear_breakthrough_candidate'
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.json').exists()
    assert (tmp_path / 'out.md').exists()
