#!/usr/bin/env python3
"""Audit counterfactual replacement separability for M646/M647.

M649 does not train a new scorer.  It replays the fixed best M646 and M647
operating points, extracts top100 entrants/exits, and asks whether the current
native feature surface can distinguish safe replacements from destructive
ones.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import row_key
from train_m641_nonlinear_native_boundary_ranker import ranked_rows_cached
from train_m646_query_local_swap_ranker import attach_eval_swap_scores
from train_m646_query_local_swap_ranker import train_m646_ranker
from train_m647_slot_assignment_ranker import build_eval_cache
from train_m647_slot_assignment_ranker import ranked_rows_from_cache
from train_m647_slot_assignment_ranker import train_m647_ranker


DEFAULT_OUTPUT_ROOT = Path('runs/m649_counterfactual_displacement_audit_v1')

PAIR_SCORE_FIELDS = (
    'm646_score_delta',
    'p1_score_delta',
    'bm25_score_delta',
    'fused_score_delta',
    'atom_signed_dot_delta',
    'lexical_idf_overlap_delta',
    'term_coverage_delta',
    'rank_margin',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M646/M647 counterfactual displacement separability.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--random-seed', type=int, default=6491)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    return parser.parse_args()


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


def numeric(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def make_m646_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        dataset_balance_exponent=0.25,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        feature_set=args.feature_set,
        input_jsonl=args.input_jsonl,
        l2_regularization=0.05,
        learning_rate=0.04,
        m629_reference_map_delta=0.000078,
        m629_reference_recall_delta=0.001923,
        max_iter=120,
        max_leaf_nodes=31,
        max_pair_rows=240_000,
        max_pairs_per_query=512,
        max_positive_dataset_share=0.75,
        max_under_positives_per_query=16,
        min_samples_leaf=20,
        model_blend_alpha_grid=[0.12],
        model_json=None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        output_json=None,
        output_md=None,
        output_root=args.output_root,
        pair_feature_mode='diff_abs',
        positive_max_rank=1000,
        preserve_top_k_grid=[95],
        promotion_pair_weight=8.0,
        promotion_recall_threshold=0.005,
        protected_positives_per_positive=16,
        protection_pair_weight=4.0,
        random_seed=6461,
        rerank_max_rank_grid=[250],
        score_aggregation='mean',
        score_batch_size=256,
        score_opponent_max_rank=100,
        score_opponent_min_rank=96,
        score_top_k=16,
        swap_negative_max_rank=100,
        swap_negative_min_rank=96,
        swap_negatives_per_positive=32,
        top_positive_negative_pairs_per_query=64,
        top_positive_negative_weight=1.0,
    )


def make_m647_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        assignment_threshold_grid=[2.0],
        candidate_max_rank_grid=[350],
        candidate_min_rank=101,
        dataset_balance_exponent=0.25,
        dataset_regression_threshold=0.001,
        dataset_weight_max=2.0,
        dataset_weight_min=0.5,
        feature_set=args.feature_set,
        input_jsonl=args.input_jsonl,
        l2_regularization=0.05,
        learning_rate=0.04,
        m629_reference_map_delta=0.000078,
        m629_reference_recall_delta=0.001923,
        max_iter=120,
        max_leaf_nodes=31,
        max_pair_rows=240_000,
        max_positive_dataset_share=0.75,
        max_swaps_per_query_grid=[5],
        max_under_positives_per_query=16,
        min_samples_leaf=20,
        model_json=None,
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        negatives_per_slot=16,
        output_json=None,
        output_md=None,
        output_root=args.output_root,
        pair_feature_mode='diff_abs_slot',
        positive_max_rank=1000,
        promotion_pair_weight=8.0,
        promotion_recall_threshold=0.005,
        protected_regularization_weight=1.0,
        random_seed=6471,
        slot_max_rank=100,
        slot_min_rank=96,
        slot_negative_rejection_weight=2.0,
        slot_positive_protection_weight=8.0,
    )


def group_eval_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] == 'eval' and row.get('candidate_present') is not False:
            grouped[row_key(row)].append(row)
    return grouped


def baseline_rankings(
    grouped: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        key: sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))
        for key, rows in grouped.items()
    }


def m646_rankings(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    m646_args = make_m646_args(args)
    model, stats = train_m646_ranker(rows, args=m646_args, features=features)
    attach_eval_swap_scores(rows, args=m646_args, features=features, model=model)
    grouped = group_eval_rows(rows)
    rankings = {}
    for key, query_rows in grouped.items():
        rankings[key] = ranked_rows_cached(
            query_rows,
            model_blend_alpha=0.12,
            preserve_top_k=95,
            rerank_max_rank=250,
        )
    return rankings, stats


def m647_rankings(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    m647_args = make_m647_args(args)
    model, stats = train_m647_ranker(rows, args=m647_args, features=features)
    cache = build_eval_cache(
        rows,
        args=m647_args,
        features=features,
        model=model,
        split='eval',
    )
    rankings = {}
    for entry in cache:
        key = f"{entry['dataset']}\0{entry['query_id']}"
        rankings[key] = ranked_rows_from_cache(
            entry,
            candidate_max_rank=350,
            max_swaps=5,
            threshold=2.0,
        )
    return rankings, stats


def rank_maps(
    ranked: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    ranks = {str(row['doc_id']): index + 1 for index, row in enumerate(ranked)}
    rows = {str(row['doc_id']): row for row in ranked}
    return ranks, rows


def event_type(
    row: dict[str, Any],
    *,
    baseline_top100: set[str],
    candidate_top100: set[str],
) -> str:
    doc_id = str(row['doc_id'])
    was_top100 = doc_id in baseline_top100
    is_top100 = doc_id in candidate_top100
    positive = is_positive(row)
    if positive and not was_top100 and is_top100:
        return 'promoted_positive'
    if positive and was_top100 and not is_top100:
        return 'displaced_positive'
    if positive and was_top100 and is_top100:
        return 'retained_positive_top100'
    if positive and not was_top100 and not is_top100 and fused_rank(row) <= 1000:
        return 'missed_under_positive'
    if not positive and not was_top100 and is_top100:
        return 'promoted_nonpositive'
    if not positive and was_top100 and not is_top100:
        return 'displaced_nonpositive'
    return 'unchanged_or_irrelevant'


def pair_feature_vector(
    candidate: dict[str, Any],
    slot: dict[str, Any],
    *,
    features: tuple[str, ...],
) -> np.ndarray:
    candidate_features = np.asarray(
        feature_vector(candidate, features=features),
        dtype=np.float64,
    )
    slot_features = np.asarray(
        feature_vector(slot, features=features),
        dtype=np.float64,
    )
    diff = candidate_features - slot_features
    rank_features = np.asarray([
        float(fused_rank(candidate)),
        float(fused_rank(slot)),
        float(fused_rank(slot) - fused_rank(candidate)),
        numeric(candidate, '_m641_model_score'),
        numeric(slot, '_m641_model_score'),
        numeric(candidate, '_m641_model_score') - numeric(
            slot,
            '_m641_model_score',
        ),
    ], dtype=np.float64)
    return np.concatenate([
        candidate_features,
        slot_features,
        diff,
        np.abs(diff),
        rank_features,
    ])


def pair_score_fields(
    candidate: dict[str, Any],
    slot: dict[str, Any],
) -> dict[str, float]:
    return {
        'atom_signed_dot_delta': (
            numeric(candidate, 'atom_signed_dot')
            - numeric(slot, 'atom_signed_dot')
        ),
        'bm25_score_delta': (
            numeric(candidate, 'bm25_score') - numeric(slot, 'bm25_score')
        ),
        'fused_score_delta': (
            numeric(candidate, 'fused_score') - numeric(slot, 'fused_score')
        ),
        'lexical_idf_overlap_delta': (
            numeric(candidate, 'lexical_idf_overlap')
            - numeric(slot, 'lexical_idf_overlap')
        ),
        'm646_score_delta': (
            numeric(candidate, '_m641_model_score')
            - numeric(slot, '_m641_model_score')
        ),
        'p1_score_delta': (
            numeric(candidate, 'p1_score') - numeric(slot, 'p1_score')
        ),
        'rank_margin': float(fused_rank(slot) - fused_rank(candidate)),
        'term_coverage_delta': (
            numeric(candidate, 'term_coverage')
            - numeric(slot, 'term_coverage')
        ),
    }


def extract_run_audit(
    *,
    baseline: dict[str, list[dict[str, Any]]],
    features: tuple[str, ...],
    run_name: str,
    run_rankings: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    event_counts: Counter[str] = Counter()
    dataset_event_counts: dict[str, Counter[str]] = defaultdict(Counter)
    pair_counts: Counter[str] = Counter()
    pair_vectors = []
    pair_labels = []
    pair_scores: dict[str, list[float]] = defaultdict(list)

    for key, base_ranked in baseline.items():
        ranked = run_rankings.get(key, base_ranked)
        dataset, query_id = key.split('\0', 1)
        base_ranks, base_rows = rank_maps(base_ranked)
        run_ranks, run_rows = rank_maps(ranked)
        baseline_top100 = set(list(base_ranks)[:100])
        candidate_top100 = set(list(run_ranks)[:100])
        entrants = [
            run_rows[doc_id]
            for doc_id in candidate_top100 - baseline_top100
        ]
        exits = [
            base_rows[doc_id]
            for doc_id in baseline_top100 - candidate_top100
        ]
        all_doc_ids = set(base_rows) | set(run_rows)
        for doc_id in all_doc_ids:
            row = run_rows.get(doc_id) or base_rows[doc_id]
            event = event_type(
                row,
                baseline_top100=baseline_top100,
                candidate_top100=candidate_top100,
            )
            event_counts[event] += 1
            dataset_event_counts[dataset][event] += 1
        for candidate in entrants:
            for slot in exits:
                candidate_positive = is_positive(candidate)
                slot_positive = is_positive(slot)
                if candidate_positive and not slot_positive:
                    label = 1
                    pair_type = 'safe_positive_replacement'
                elif not candidate_positive and slot_positive:
                    label = 0
                    pair_type = 'destructive_positive_displacement'
                else:
                    pair_counts['neutral_replacement_pairs'] += 1
                    continue
                pair_counts[pair_type] += 1
                pair_vectors.append(pair_feature_vector(
                    candidate,
                    slot,
                    features=features,
                ))
                pair_labels.append(label)
                scores = pair_score_fields(candidate, slot)
                for name, value in scores.items():
                    pair_scores[name].append(value)
        _ = query_id

    return {
        'dataset_event_counts': {
            dataset: dict(sorted(counts.items()))
            for dataset, counts in sorted(dataset_event_counts.items())
        },
        'event_counts': dict(sorted(event_counts.items())),
        'pair_counts': dict(sorted(pair_counts.items())),
        'pair_labels': pair_labels,
        'pair_score_fields': {
            name: values for name, values in sorted(pair_scores.items())
        },
        'pair_vectors': pair_vectors,
        'run_name': run_name,
    }


def oriented_auc(labels: list[int], scores: list[float]) -> dict[str, Any] | None:
    if len(labels) < 2 or len(set(labels)) < 2:
        return None
    auc = float(roc_auc_score(labels, scores))
    return {
        'auc': auc,
        'oriented_auc': max(auc, 1.0 - auc),
        'reverse_direction': auc < 0.5,
    }


def logistic_cv_auc(
    matrix: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any] | None:
    if len(labels) < 4 or len(set(labels.tolist())) < 2:
        return None
    class_counts = Counter(labels.tolist())
    folds = min(5, min(class_counts.values()))
    if folds < 2:
        return None
    predictions = np.zeros(len(labels), dtype=np.float64)
    splitter = StratifiedKFold(
        n_splits=folds,
        random_state=seed,
        shuffle=True,
    )
    for train_idx, test_idx in splitter.split(matrix, labels):
        scaler = StandardScaler()
        train_matrix = scaler.fit_transform(matrix[train_idx])
        test_matrix = scaler.transform(matrix[test_idx])
        model = LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=seed,
            solver='liblinear',
        )
        model.fit(train_matrix, labels[train_idx])
        predictions[test_idx] = model.predict_proba(test_matrix)[:, 1]
    auc = float(roc_auc_score(labels, predictions))
    return {
        'auc': auc,
        'folds': folds,
        'oriented_auc': max(auc, 1.0 - auc),
        'reverse_direction': auc < 0.5,
    }


def summarize_separability(
    audit: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    labels = np.asarray(audit['pair_labels'], dtype=np.int64)
    if audit['pair_vectors']:
        matrix = np.asarray(audit['pair_vectors'], dtype=np.float64)
    else:
        matrix = np.zeros((0, 0), dtype=np.float64)
    univariate = {}
    for name in PAIR_SCORE_FIELDS:
        univariate[name] = oriented_auc(
            labels.tolist(),
            audit['pair_score_fields'].get(name, []),
        )
    return {
        'class_counts': dict(sorted(Counter(labels.tolist()).items())),
        'logistic_cv': logistic_cv_auc(matrix, labels, seed=seed),
        'pair_count': int(len(labels)),
        'univariate': univariate,
    }


def strip_internal_vectors(audit: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in audit.items()
        if key not in {'pair_labels', 'pair_vectors'}
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M649 / Counterfactual Displacement Audit',
        '',
        '## Status',
        '',
        payload['conclusion'],
        '',
        '## Event Counts',
        '',
        '| Run | promoted positive | displaced positive | promoted nonpositive | displaced nonpositive | missed under positive |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for run_name, audit in payload['runs'].items():
        counts = audit['event_counts']
        lines.append(
            f"| `{run_name}` | "
            f"{counts.get('promoted_positive', 0)} | "
            f"{counts.get('displaced_positive', 0)} | "
            f"{counts.get('promoted_nonpositive', 0)} | "
            f"{counts.get('displaced_nonpositive', 0)} | "
            f"{counts.get('missed_under_positive', 0)} |"
        )
    lines.extend([
        '',
        '## Replacement Pair Separability',
        '',
        '| Run | safe pairs | destructive pairs | neutral pairs | logistic CV AUC | best univariate |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ])
    for run_name, audit in payload['runs'].items():
        counts = audit['pair_counts']
        sep = payload['separability'][run_name]
        logistic = sep['logistic_cv']
        logistic_auc = 'n/a'
        if logistic is not None:
            logistic_auc = f"{logistic['oriented_auc']:.3f}"
        best_name = 'n/a'
        best_auc = -1.0
        for name, value in sep['univariate'].items():
            if value and value['oriented_auc'] > best_auc:
                best_name = name
                best_auc = value['oriented_auc']
        best = 'n/a' if best_auc < 0 else f'{best_name} {best_auc:.3f}'
        lines.append(
            f"| `{run_name}` | "
            f"{counts.get('safe_positive_replacement', 0)} | "
            f"{counts.get('destructive_positive_displacement', 0)} | "
            f"{counts.get('neutral_replacement_pairs', 0)} | "
            f"{logistic_auc} | {best} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Next Step',
        '',
        payload['next_step'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_root / 'm649_audit.json'
    output_md = args.output_md or args.output_root / 'm649_audit.md'
    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    grouped = group_eval_rows(rows)
    baseline = baseline_rankings(grouped)
    m646, m646_stats = m646_rankings(rows, args=args, features=features)
    m647, m647_stats = m647_rankings(rows, args=args, features=features)
    audits = {
        'm646_promote': extract_run_audit(
            baseline=baseline,
            features=features,
            run_name='m646_promote',
            run_rankings=m646,
        ),
        'm647_assignment': extract_run_audit(
            baseline=baseline,
            features=features,
            run_name='m647_assignment',
            run_rankings=m647,
        ),
    }
    separability = {
        name: summarize_separability(audit, seed=args.random_seed)
        for name, audit in audits.items()
    }
    max_auc = max(
        (
            (sep['logistic_cv'] or {}).get('oriented_auc', 0.0)
            for sep in separability.values()
        ),
        default=0.0,
    )
    if max_auc >= 0.75:
        conclusion = (
            'M649 finds a potentially usable counterfactual swap signal.  The '
            'next stage may train a candidate-slot replacement model, but only '
            'with strict cross-run validation.'
        )
        next_step = (
            'Proceed to M650 candidate-slot swap scorer using pair labels from '
            'safe vs destructive replacements, with M646 as the safety floor.'
        )
    else:
        conclusion = (
            'M649 does not find strong separability in the current native '
            'replacement surface.  This weakens the case for another row-level '
            'reranker iteration.'
        )
        next_step = (
            'Prefer returning to retrieval-constrained generated-posting '
            'objectives unless a richer pair feature surface is introduced.'
        )
    payload = {
        'conclusion': conclusion,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'input_jsonl': str(args.input_jsonl),
        'interpretation': (
            'The audit measures whether observed top100 changes contain enough '
            'signal to separate safe positive replacements from destructive '
            'positive displacements.  This is a diagnostic for whether the '
            'M646/M647 second-stage family should continue.'
        ),
        'm646_training_stats': m646_stats,
        'm647_training_stats': m647_stats,
        'next_step': next_step,
        'runs': {
            name: strip_internal_vectors(audit)
            for name, audit in audits.items()
        },
        'schema': 'm649_counterfactual_displacement_audit_v1',
        'separability': separability,
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'conclusion': payload['conclusion'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'separability': payload['separability'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
