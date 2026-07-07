import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m629_native_boundary_ranker import features_for_set
from scripts.train_m646_query_local_swap_ranker import attach_eval_swap_scores
from scripts.train_m646_query_local_swap_ranker import build_swap_pairs
from scripts.train_m646_query_local_swap_ranker import run
from scripts.train_m646_query_local_swap_ranker import train_m646_ranker


def args_for_test(tmp_path=None):
    return argparse.Namespace(
        dataset_balance_exponent=0.0,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        feature_set='base',
        input_jsonl=None,
        l2_regularization=0.0,
        learning_rate=0.1,
        m629_reference_map_delta=0.0,
        m629_reference_recall_delta=0.0,
        max_iter=50,
        max_leaf_nodes=7,
        max_pair_rows=4000,
        max_pairs_per_query=256,
        max_positive_dataset_share=0.75,
        max_under_positives_per_query=8,
        min_samples_leaf=1,
        model_blend_alpha_grid=[1.0],
        model_json=tmp_path / 'model.json' if tmp_path else None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=tmp_path / 'out.json' if tmp_path else None,
        output_md=tmp_path / 'out.md' if tmp_path else None,
        output_root=tmp_path,
        pair_feature_mode='diff_abs',
        positive_max_rank=1000,
        preserve_top_k_grid=[0],
        promotion_pair_weight=5.0,
        promotion_recall_threshold=0.0,
        protected_positives_per_positive=8,
        protection_pair_weight=5.0,
        random_seed=6461,
        rerank_max_rank_grid=[0],
        score_aggregation='topk_mean',
        score_batch_size=16,
        score_opponent_max_rank=140,
        score_opponent_min_rank=80,
        score_top_k=8,
        swap_negative_max_rank=140,
        swap_negative_min_rank=80,
        swap_negatives_per_positive=16,
        top_positive_negative_pairs_per_query=16,
        top_positive_negative_weight=1.5,
    )


def toy_rows(split='train'):
    rows = [
        {
            'atom_signed_dot': 8.0,
            'dataset': 'toy',
            'doc_id': 'protected',
            'fused_rank': 10,
            'label': 1,
            'p1_score': 8.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'split': split,
        },
        {
            'atom_signed_dot': 5.0,
            'dataset': 'toy',
            'doc_id': 'under',
            'fused_rank': 120,
            'label': 1,
            'p1_score': 5.0,
            'query_id': 'q1',
            'rel_score': 1.0,
            'split': split,
        },
    ]
    for rank in range(1, 130):
        rows.append({
            'atom_signed_dot': 0.0,
            'dataset': 'toy',
            'doc_id': f'n{rank:03d}',
            'fused_rank': rank,
            'label': 0,
            'p1_score': 0.0,
            'query_id': 'q1',
            'rel_score': 0.0,
            'split': split,
        })
    return rows


def test_build_swap_pairs_has_boundary_swap_surface() -> None:
    args = args_for_test()
    features = features_for_set('base')

    pair_rows, pair_labels, pair_weights, metadata = build_swap_pairs(
        toy_rows(),
        args=args,
        features=features,
    )

    stats = metadata['stats']
    assert pair_rows.shape[0] == pair_labels.shape[0]
    assert pair_rows.shape[0] == pair_weights.shape[0]
    assert stats['pair_type_counts']['promotion_swap'] > 0
    assert stats['pair_type_counts']['protected_over_under'] > 0
    assert stats['pair_type_counts']['protected_over_boundary'] > 0


def test_train_m646_ranker_orders_query_local_rows() -> None:
    args = args_for_test()
    features = features_for_set('base')
    model, stats = train_m646_ranker(toy_rows(), args=args, features=features)
    rows = toy_rows()
    matrix = np.asarray([
        feature_vector(rows[0], features=features),
        feature_vector(rows[1], features=features),
        feature_vector(rows[2], features=features),
    ], dtype=np.float64)
    scaled = model.scale_matrix(matrix)
    protected_vs_under = model.pair_decision_function(
        scaled[0:1],
        scaled[1:2],
    )[0]
    under_vs_negative = model.pair_decision_function(
        scaled[1:2],
        scaled[2:3],
    )[0]

    assert stats['pair_type_counts']['promotion_swap'] > 0
    assert protected_vs_under > 0.0
    assert under_vs_negative > 0.0


def test_attach_eval_swap_scores_marks_under_positive_high() -> None:
    args = args_for_test()
    features = features_for_set('base')
    model, _stats = train_m646_ranker(
        toy_rows(),
        args=args,
        features=features,
    )
    eval_rows = toy_rows(split='eval')
    scored = attach_eval_swap_scores(
        eval_rows,
        args=args,
        features=features,
        model=model,
    )
    scores = {row['doc_id']: row.get('_m641_model_score') for row in eval_rows}

    assert scored == len(eval_rows)
    assert scores['under'] > scores['n100']


def test_run_writes_m646_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm646.jsonl'
    rows = toy_rows(split='train')
    eval_rows = []
    for row in toy_rows(split='eval'):
        row = dict(row)
        row['query_id'] = 'q2'
        eval_rows.append(row)
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows + eval_rows),
        encoding='utf-8',
    )

    args = args_for_test(tmp_path)
    args.input_jsonl = input_path
    payload = run(args)

    assert payload['best_result']['deltas']['recall_at_100'] > 0.0
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.json').exists()
    assert (tmp_path / 'out.md').exists()
