import argparse

import numpy as np

from scripts.train_m650_candidate_slot_swap_scorer import build_replacement_pairs
from scripts.train_m650_candidate_slot_swap_scorer import score_candidate_slot_pairs
from scripts.train_m650_candidate_slot_swap_scorer import train_m650_model


def args_for_test(tmp_path=None):
    return argparse.Namespace(
        assignment_threshold_grid=[0.0],
        candidate_min_rank=101,
        dataset_balance_exponent=0.0,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        eval_candidate_max_rank_grid=[150],
        feature_set='base',
        input_jsonl=None,
        max_iter=200,
        max_neutral_pairs_per_query=32,
        max_pair_rows=1000,
        max_positive_dataset_share=0.75,
        max_swaps_per_query_grid=[1],
        model_json=tmp_path / 'model.json' if tmp_path else None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        neutral_negative_weight=1.0,
        output_json=tmp_path / 'out.json' if tmp_path else None,
        output_md=tmp_path / 'out.md' if tmp_path else None,
        output_root=tmp_path,
        random_seed=6501,
        regularization_c=10.0,
        safe_positive_weight=8.0,
        destructive_weight=8.0,
        slot_max_rank=100,
        slot_min_rank=96,
        train_candidate_max_rank=150,
    )


def row(doc_id, rank, label=0, score=0.0, split='train'):
    return {
        '_m641_model_score': score,
        'atom_signed_dot': score,
        'bm25_score': score,
        'dataset': 'toy',
        'doc_id': doc_id,
        'fused_rank': rank,
        'fused_score': score,
        'label': label,
        'lexical_idf_overlap': score,
        'p1_score': score,
        'query_id': 'q1',
        'rel_score': float(label),
        'split': split,
        'term_coverage': score,
    }


def toy_rows():
    rows = [
        row('safe_slot', 96, 0, 0.0),
        row('danger_slot', 97, 1, 0.1),
        row('good_candidate', 120, 1, 5.0),
        row('bad_candidate', 121, 0, -5.0),
    ]
    rows.extend(row(f'n{i}', i, 0, -1.0) for i in range(101, 116))
    return rows


def test_build_replacement_pairs_has_expected_classes() -> None:
    args = args_for_test()
    matrix, labels, _weights, stats = build_replacement_pairs(
        toy_rows(),
        args=args,
        features=('p1_score', 'bm25_score', 'atom_signed_dot'),
    )

    assert matrix.shape[0] == len(labels)
    assert stats['pair_type_counts']['safe_positive_replacement'] >= 1
    assert stats['pair_type_counts']['destructive_positive_displacement'] >= 1
    assert set(labels.tolist()) == {0, 1}


def test_model_scores_safe_pair_above_destructive_pair() -> None:
    args = args_for_test()
    features = ('p1_score', 'bm25_score', 'atom_signed_dot')
    model, _stats = train_m650_model(toy_rows(), args=args, features=features)
    rows = {item['doc_id']: item for item in toy_rows()}
    scores = score_candidate_slot_pairs(
        [rows['good_candidate'], rows['bad_candidate']],
        [rows['safe_slot'], rows['danger_slot']],
        features=features,
        model=model,
    )

    assert np.isfinite(scores).all()
    assert scores[0, 0] > scores[1, 1]
