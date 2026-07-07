import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m629_native_boundary_ranker import features_for_set
from scripts.train_m646_query_local_swap_ranker import train_m646_ranker
from scripts.train_m648_soft_risk_penalty_ranker import run
from scripts.train_m648_soft_risk_penalty_ranker import score_query_rows
from scripts.train_m648_soft_risk_penalty_ranker import train_risk_ranker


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
        promotion_pair_weight=8.0,
        promotion_recall_threshold=0.0,
        protected_positives_per_positive=8,
        protection_pair_weight=4.0,
        random_seed=6481,
        rerank_max_rank_grid=[0],
        risk_aggregation='weighted_mean',
        risk_negative_weight=1.0,
        risk_penalty_grid=[0.0, 1.0],
        risk_positive_weight=8.0,
        score_aggregation='mean',
        score_batch_size=16,
        score_opponent_max_rank=100,
        score_opponent_min_rank=96,
        score_top_k=5,
        swap_negative_max_rank=100,
        swap_negative_min_rank=96,
        swap_negatives_per_positive=16,
        top_positive_negative_pairs_per_query=16,
        top_positive_negative_weight=1.0,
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
            'atom_signed_dot': 7.0,
            'dataset': 'toy',
            'doc_id': 'slot_positive',
            'fused_rank': 98,
            'label': 1,
            'p1_score': 7.0,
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
        if rank in {10, 98}:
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


def test_risk_ranker_scores_positive_slot_higher() -> None:
    args = args_for_test()
    features = features_for_set('base')
    risk_model, stats = train_risk_ranker(
        toy_rows(),
        args=args,
        features=features,
    )
    rows = {row['doc_id']: row for row in toy_rows()}
    matrix = np.asarray([
        feature_vector(rows['slot_positive'], features=features),
        feature_vector(rows['n096'], features=features),
    ], dtype=np.float64)
    risks = risk_model.risk_probability(matrix)

    assert stats['risk_positive_slots'] == 1
    assert risks[0] > risks[1]


def test_risk_penalty_reduces_candidate_score() -> None:
    args = args_for_test()
    features = features_for_set('base')
    rows = toy_rows()
    promotion_model, _promotion_stats = train_m646_ranker(
        rows,
        args=args,
        features=features,
    )
    risk_model, _risk_stats = train_risk_ranker(
        rows,
        args=args,
        features=features,
    )
    eval_rows_no_penalty = toy_rows(split='eval')
    score_query_rows(
        eval_rows_no_penalty,
        args=args,
        features=features,
        promotion_model=promotion_model,
        risk_lambda=0.0,
        risk_model=risk_model,
    )
    eval_rows_with_penalty = toy_rows(split='eval')
    score_query_rows(
        eval_rows_with_penalty,
        args=args,
        features=features,
        promotion_model=promotion_model,
        risk_lambda=1.0,
        risk_model=risk_model,
    )
    no_penalty = {
        row['doc_id']: row['_m641_model_score']
        for row in eval_rows_no_penalty
    }
    with_penalty = {
        row['doc_id']: row['_m641_model_score']
        for row in eval_rows_with_penalty
    }

    assert with_penalty['under'] < no_penalty['under']


def test_run_writes_m648_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm648.jsonl'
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

    assert payload['best_result']['deltas']['recall_at_100'] >= 0.0
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.json').exists()
    assert (tmp_path / 'out.md').exists()
