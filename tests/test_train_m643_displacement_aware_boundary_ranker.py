import argparse
import json

from scripts.train_m643_displacement_aware_boundary_ranker import base_row_weight
from scripts.train_m643_displacement_aware_boundary_ranker import dataset_weight_map
from scripts.train_m643_displacement_aware_boundary_ranker import row_category
from scripts.train_m643_displacement_aware_boundary_ranker import run
from scripts.train_m643_displacement_aware_boundary_ranker import (
    sample_dataset_balanced_rows,
)


def test_m643_row_category_and_weights_protect_top100_positive() -> None:
    args = argparse.Namespace(
        boundary_negative_weight=1.25,
        tail_negative_weight=0.75,
        tail_positive_weight=6.0,
        top100_negative_weight=2.25,
        top100_positive_weight=8.0,
        under_ranked_positive_weight=5.0,
    )
    top_positive = {'fused_rank': 20, 'label': 1}
    boundary_positive = {'fused_rank': 140, 'label': 1}
    top_negative = {'fused_rank': 20, 'label': 0}

    assert row_category(top_positive) == 'top100_positive'
    assert row_category(boundary_positive) == 'boundary_positive'
    assert row_category(top_negative) == 'top100_negative'
    assert base_row_weight(top_positive, args) > base_row_weight(
        boundary_positive,
        args,
    )
    assert base_row_weight(top_positive, args) > base_row_weight(
        top_negative,
        args,
    )


def test_dataset_balanced_sampling_limits_large_dataset_dominance() -> None:
    rows = []
    for index in range(60):
        rows.append({
            'dataset': 'large',
            'doc_id': f'large_{index}',
            'fused_rank': index + 1,
            'label': 1 if index % 10 == 0 else 0,
            'query_id': f'ql{index}',
            'split': 'train',
        })
    for index in range(10):
        rows.append({
            'dataset': 'small',
            'doc_id': f'small_{index}',
            'fused_rank': index + 1,
            'label': 1 if index % 5 == 0 else 0,
            'query_id': f'qs{index}',
            'split': 'train',
        })

    sampled, stats = sample_dataset_balanced_rows(
        rows,
        max_train_rows=20,
        rng=__import__('numpy').random.default_rng(6431),
    )
    sampled_counts = stats['dataset_selected_rows']

    assert len(sampled) == 20
    assert sampled_counts['large'] <= 10
    assert sampled_counts['small'] <= 10
    assert any(row['dataset'] == 'small' for row in sampled)


def test_dataset_weight_map_upweights_smaller_selected_dataset() -> None:
    rows = [{'dataset': 'large'} for _ in range(8)]
    rows.extend({'dataset': 'small'} for _ in range(2))

    weights = dataset_weight_map(
        rows,
        exponent=0.5,
        weight_min=0.5,
        weight_max=2.0,
    )

    assert weights['small'] > weights['large']


def test_run_writes_m643_outputs(tmp_path) -> None:
    input_path = tmp_path / 'm643.jsonl'
    rows = []
    for dataset in ('toy_a', 'toy_b'):
        for query_index in range(8):
            split = 'train' if query_index < 6 else 'eval'
            rows.append({
                'atom_signed_dot': 4.0,
                'boundary_distance_to_100': 20.0,
                'candidate_present': True,
                'dataset': dataset,
                'query_id': f'{dataset}_q{query_index}',
                'doc_id': f'{dataset}_p{query_index}',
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
                    'dataset': dataset,
                    'query_id': f'{dataset}_q{query_index}',
                    'doc_id': f'{dataset}_n{query_index}_{rank:03d}',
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
        dataset_balance_exponent=0.5,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        feature_set='base',
        input_jsonl=input_path,
        l2_regularization=0.0,
        learning_rate=0.1,
        m629_reference_map_delta=0.0,
        m629_reference_recall_delta=0.0,
        max_iter=30,
        max_leaf_nodes=7,
        max_positive_dataset_share=0.75,
        max_train_rows=1000,
        min_samples_leaf=1,
        model_blend_alpha_grid=[1.0],
        model_json=tmp_path / 'model.json',
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        output_root=tmp_path,
        preserve_top_k_grid=[0],
        promotion_recall_threshold=0.0,
        random_seed=6431,
        rerank_max_rank_grid=[0],
        tail_negative_weight=0.75,
        tail_positive_weight=6.0,
        top100_negative_weight=2.25,
        top100_positive_weight=8.0,
        under_ranked_positive_weight=5.0,
    ))

    assert payload['best_result']['deltas']['recall_at_100'] > 0.0
    assert (tmp_path / 'model.json').exists()
    assert (tmp_path / 'out.json').exists()
    assert (tmp_path / 'out.md').exists()
