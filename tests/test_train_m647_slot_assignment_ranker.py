import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m629_native_boundary_ranker import features_for_set
from scripts.train_m647_slot_assignment_ranker import build_slot_pairs
from scripts.train_m647_slot_assignment_ranker import evaluate_rows_assignment
from scripts.train_m647_slot_assignment_ranker import ranked_rows_with_assignment
from scripts.train_m647_slot_assignment_ranker import run
from scripts.train_m647_slot_assignment_ranker import train_m647_ranker


def args_for_test(tmp_path=None):
    return argparse.Namespace(
        assignment_threshold_grid=[0.0],
        candidate_max_rank_grid=[200],
        candidate_min_rank=101,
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
        max_positive_dataset_share=0.75,
        max_swaps_per_query_grid=[1],
        max_under_positives_per_query=8,
        min_samples_leaf=1,
        model_json=tmp_path / 'model.json' if tmp_path else None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        negatives_per_slot=16,
        output_json=tmp_path / 'out.json' if tmp_path else None,
        output_md=tmp_path / 'out.md' if tmp_path else None,
        output_root=tmp_path,
        pair_feature_mode='diff_abs_slot',
        positive_max_rank=1000,
        promotion_pair_weight=8.0,
        promotion_recall_threshold=0.0,
        protected_regularization_weight=1.0,
        random_seed=6471,
        slot_max_rank=100,
        slot_min_rank=96,
        slot_negative_rejection_weight=2.0,
        slot_positive_protection_weight=8.0,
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
        if rank == 10:
            continue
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


def test_build_slot_pairs_has_slot_specific_surface() -> None:
    args = args_for_test()
    features = features_for_set('base')

    pair_rows, pair_labels, pair_weights, metadata = build_slot_pairs(
        toy_rows(),
        args=args,
        features=features,
    )

    stats = metadata['stats']
    assert pair_rows.shape[0] == pair_labels.shape[0]
    assert pair_rows.shape[0] == pair_weights.shape[0]
    assert stats['pair_type_counts']['promotion_slot'] > 0
    assert stats['pair_type_counts']['slot_over_under_negative'] > 0


def test_train_m647_ranker_prefers_under_positive_over_slot() -> None:
    args = args_for_test()
    features = features_for_set('base')
    model, stats = train_m647_ranker(toy_rows(), args=args, features=features)
    rows = toy_rows()
    matrix = np.asarray([
        feature_vector(rows[1], features=features),
        feature_vector(rows[97], features=features),
    ], dtype=np.float64)
    scaled = model.scale_matrix(matrix)
    score = model.decision_function(
        scaled[0:1],
        scaled[1:2],
        slot_ranks=np.asarray([96.0]),
    )[0]

    assert stats['pair_type_counts']['promotion_slot'] > 0
    assert score > 0.0


def test_assignment_moves_under_positive_into_top100() -> None:
    args = args_for_test()
    features = features_for_set('base')
    model, _stats = train_m647_ranker(
        toy_rows(),
        args=args,
        features=features,
    )
    eval_rows = toy_rows(split='eval')
    ranked = ranked_rows_with_assignment(
        eval_rows,
        args=args,
        candidate_max_rank=200,
        features=features,
        max_swaps=1,
        model=model,
        threshold=0.0,
    )
    top100 = {row['doc_id'] for row in ranked[:100]}

    assert 'under' in top100


def test_evaluate_and_run_write_m647_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm647.jsonl'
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
    features = features_for_set('base')
    model, _stats = train_m647_ranker(rows, args=args, features=features)
    metrics = evaluate_rows_assignment(
        rows + eval_rows,
        args=args,
        candidate_max_rank=200,
        features=features,
        max_swaps=1,
        model=model,
        split='eval',
        threshold=0.0,
    )
    payload = run(args)

    assert metrics['promotion_counts']['under_ranked_positive_promoted'] > 0
    assert payload['best_result']['deltas']['recall_at_100'] > 0.0
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.json').exists()
    assert (tmp_path / 'out.md').exists()
