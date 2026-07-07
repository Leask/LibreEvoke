import argparse
import json

import numpy as np

from scripts.train_m629_native_boundary_ranker import features_for_set
from scripts.train_m629_native_boundary_ranker import feature_vector
from scripts.train_m645_replacement_target_ranker import build_replacement_target_rows
from scripts.train_m645_replacement_target_ranker import row_role
from scripts.train_m645_replacement_target_ranker import run
from scripts.train_m645_replacement_target_ranker import target_for_role
from scripts.train_m645_replacement_target_ranker import train_m645_ranker


def args_for_test(tmp_path=None):
    return argparse.Namespace(
        boundary_negative_max_rank=300,
        boundary_negative_target=0.2,
        boundary_negative_weight=1.0,
        boundary_negatives_per_query=8,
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
        max_iter=40,
        max_leaf_nodes=7,
        max_positive_dataset_share=0.75,
        max_train_rows=2000,
        max_under_positives_per_query=8,
        min_samples_leaf=1,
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
        promotion_recall_threshold=0.0,
        protected_positives_per_positive=8,
        protected_target=2.0,
        protected_weight=5.0,
        random_seed=6451,
        rerank_max_rank_grid=[0],
        safe_negative_target=0.0,
        safe_negative_weight=2.0,
        safe_negatives_per_positive=8,
        tail_negative_target=-0.05,
        tail_negative_weight=0.75,
        tail_negatives_per_query=8,
        tail_positive_target=1.15,
        tail_positive_weight=3.0,
        under_positive_target=1.35,
        under_positive_weight=4.0,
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


def test_role_targets_preserve_replacement_order() -> None:
    args = args_for_test()

    assert row_role({'label': 1, 'fused_rank': 10}) == 'protected_positive'
    assert row_role({'label': 1, 'fused_rank': 120}) == 'under_positive'
    assert row_role({'label': 0, 'fused_rank': 10}) == 'safe_negative'
    assert target_for_role('protected_positive', args) > target_for_role(
        'under_positive',
        args,
    )
    assert target_for_role('under_positive', args) > target_for_role(
        'safe_negative',
        args,
    )


def test_build_replacement_target_rows_contains_expected_roles() -> None:
    args = args_for_test()
    selected, stats = build_replacement_target_rows(toy_rows(), args=args)
    roles = {row_role(row) for row in selected}

    assert 'protected_positive' in roles
    assert 'under_positive' in roles
    assert 'safe_negative' in roles
    assert stats['query_count_with_under_positive'] == 1
    assert stats['role_counts']['under_positive'] == 1


def test_train_m645_ranker_orders_role_targets() -> None:
    args = args_for_test()
    features = features_for_set('base')
    model, stats = train_m645_ranker(toy_rows(), args=args, features=features)
    rows = toy_rows()
    matrix = np.asarray([
        feature_vector(rows[2], features=features),
        feature_vector(rows[1], features=features),
        feature_vector(rows[0], features=features),
    ], dtype=np.float64)
    scores = model.decision_function(matrix)

    assert stats['role_counts']['protected_positive'] == 1
    assert scores[2] > scores[1] > scores[0]


def test_run_writes_m645_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm645.jsonl'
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
