import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import features_for_set
from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m644_query_local_replacement_ranker import M644PairwiseRanker
from scripts.train_m644_query_local_replacement_ranker import (
    build_replacement_pairs,
)
from scripts.train_m644_query_local_replacement_ranker import run
from scripts.train_m644_query_local_replacement_ranker import train_m644_ranker


def args_for_test(tmp_path=None):
    return argparse.Namespace(
        dataset_balance_exponent=0.0,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        feature_set='base',
        input_jsonl=None,
        m629_reference_map_delta=0.0,
        m629_reference_recall_delta=0.0,
        max_iter=200,
        max_pairs_per_query=128,
        max_positive_dataset_share=0.75,
        max_under_positives_per_query=8,
        model_blend_alpha_grid=[1.0],
        model_json=tmp_path / 'model.json' if tmp_path else None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        negative_max_rank=100,
        output_json=tmp_path / 'out.json' if tmp_path else None,
        output_md=tmp_path / 'out.md' if tmp_path else None,
        output_root=tmp_path,
        positive_max_rank=1000,
        preserve_top_k_grid=[0],
        promotion_pair_weight=4.0,
        promotion_recall_threshold=0.0,
        protected_positives_per_positive=8,
        regularization_c=1.0,
        rerank_max_rank_grid=[0],
        safe_negatives_per_positive=8,
        top_positive_negative_pairs_per_query=16,
        top_positive_negative_weight=1.5,
        protection_pair_weight=5.0,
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
    for rank in range(1, 120):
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


def test_build_replacement_pairs_has_promotion_and_protection() -> None:
    args = args_for_test()
    features = features_for_set('base')

    pair_rows, pair_labels, pair_weights, metadata = build_replacement_pairs(
        toy_rows(),
        args=args,
        features=features,
    )

    stats = metadata['stats']
    assert pair_rows.shape[0] == pair_labels.shape[0]
    assert pair_rows.shape[0] == pair_weights.shape[0]
    assert stats['pair_type_counts']['promotion'] > 0
    assert stats['pair_type_counts']['protection'] > 0
    assert stats['pair_type_counts']['top_positive_negative'] > 0


def test_train_m644_ranker_orders_protected_under_negative() -> None:
    args = args_for_test()
    features = features_for_set('base')

    model, stats = train_m644_ranker(toy_rows(), args=args, features=features)
    matrix = np.asarray([
        feature_vector(toy_rows()[2], features=features),
        feature_vector(toy_rows()[1], features=features),
        feature_vector(toy_rows()[0], features=features),
    ], dtype=np.float64)
    scores = model.decision_function(matrix)

    assert isinstance(model, M644PairwiseRanker)
    assert stats['pair_type_counts']['protection'] > 0
    assert scores[2] > scores[1] > scores[0]


def test_run_writes_m644_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm644.jsonl'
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
