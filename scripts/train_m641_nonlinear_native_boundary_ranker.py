#!/usr/bin/env python3
"""Train M641 nonlinear P1.3 native-boundary second-stage scorer.

M641 intentionally reuses the M629 native-boundary row contract and replay
evaluator.  The only new hypothesis is capacity: if a nonlinear global scorer
cannot materially beat M629-B on the same native rows, the current native
feature family is likely exhausted.

The model is still auditable:

- no dataset/query/doc identifiers as features
- no dense rank or dense hit flags as inference features
- no per-dataset thresholds
- frozen P1 candidate pool and native replay
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_m628_top100_promotion_ranker import dataset_recall_deltas
from train_m628_top100_promotion_ranker import gate_status
from train_m628_top100_promotion_ranker import mean_metric
from train_m628_top100_promotion_ranker import metrics_for_query
from train_m628_top100_promotion_ranker import metric_delta
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m628_top100_promotion_ranker import positive_gain_dominance
from train_m628_top100_promotion_ranker import zscores
from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import result_sort_key
from train_m629_native_boundary_ranker import row_key


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m641_p1p3_nonlinear_native_boundary_ranker_v1',
)


@dataclass
class M641TreeRanker:
    """Small adapter exposing M629's ``decision_function`` contract."""

    classifier: HistGradientBoostingClassifier
    features: tuple[str, ...]

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        probabilities = self.classifier.predict_proba(matrix)[:, 1]
        clipped = np.clip(probabilities, 1.0e-6, 1.0 - 1.0e-6)
        return np.log(clipped / (1.0 - clipped))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M641 nonlinear native-boundary scorer.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--max-train-rows', type=int, default=240_000)
    parser.add_argument('--random-seed', type=int, default=6411)
    parser.add_argument('--max-iter', type=int, default=140)
    parser.add_argument('--learning-rate', type=float, default=0.04)
    parser.add_argument('--max-leaf-nodes', type=int, default=31)
    parser.add_argument('--l2-regularization', type=float, default=0.05)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--positive-weight', type=float, default=2.0)
    parser.add_argument('--under-ranked-positive-weight', type=float,
                        default=6.0)
    parser.add_argument('--tail-positive-weight', type=float, default=8.0)
    parser.add_argument('--top100-negative-weight', type=float, default=2.0)
    parser.add_argument('--boundary-negative-weight', type=float, default=1.25)
    parser.add_argument('--tail-negative-weight', type=float, default=0.75)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.10,0.20,0.35,0.50'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('90,95,98,99'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('150,200,300,500'))
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--m629-reference-recall-delta', type=float,
                        default=0.001923)
    parser.add_argument('--m629-reference-map-delta', type=float,
                        default=0.000078)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    if args.max_train_rows <= 0:
        raise ValueError('--max-train-rows must be positive')
    if args.max_iter <= 0:
        raise ValueError('--max-iter must be positive')
    if args.learning_rate <= 0.0:
        raise ValueError('--learning-rate must be positive')
    if args.max_leaf_nodes <= 1:
        raise ValueError('--max-leaf-nodes must be greater than 1')
    if args.l2_regularization < 0.0:
        raise ValueError('--l2-regularization must be non-negative')
    if args.min_samples_leaf <= 0:
        raise ValueError('--min-samples-leaf must be positive')
    for name in (
        'positive_weight',
        'under_ranked_positive_weight',
        'tail_positive_weight',
        'top100_negative_weight',
        'boundary_negative_weight',
        'tail_negative_weight',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for alpha in args.model_blend_alpha_grid:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('--model-blend-alpha-grid values must be in [0, 1]')


def split_training_groups(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    groups = {
        'positive': [],
        'top100_negative': [],
        'boundary_negative': [],
        'tail_negative': [],
    }
    for row in rows:
        if row['split'] != 'train':
            continue
        if row.get('candidate_present') is False:
            continue
        rank = fused_rank(row)
        if int(row.get('label') or 0) > 0:
            groups['positive'].append(row)
        elif rank <= 100:
            groups['top100_negative'].append(row)
        elif rank <= 300:
            groups['boundary_negative'].append(row)
        else:
            groups['tail_negative'].append(row)
    return groups


def sample_without_replacement(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    if len(rows) <= limit:
        return list(rows)
    indices = rng.choice(len(rows), size=limit, replace=False)
    return [rows[int(index)] for index in indices]


def sample_training_rows(
    rows: list[dict[str, Any]],
    *,
    max_train_rows: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    groups = split_training_groups(rows)
    if sum(len(value) for value in groups.values()) <= max_train_rows:
        selected = [row for value in groups.values() for row in value]
    else:
        positives = sample_without_replacement(
            groups['positive'],
            limit=min(len(groups['positive']), max_train_rows // 3),
            rng=rng,
        )
        remaining = max_train_rows - len(positives)
        quotas = {
            'top100_negative': math.floor(remaining * 0.30),
            'boundary_negative': math.floor(remaining * 0.50),
        }
        quotas['tail_negative'] = remaining - sum(quotas.values())
        selected = list(positives)
        for key, limit in quotas.items():
            selected.extend(sample_without_replacement(
                groups[key],
                limit=limit,
                rng=rng,
            ))
        if len(selected) < max_train_rows:
            selected_ids = {id(row) for row in selected}
            remaining_rows = [
                row for value in groups.values() for row in value
                if id(row) not in selected_ids
            ]
            selected.extend(sample_without_replacement(
                remaining_rows,
                limit=max_train_rows - len(selected),
                rng=rng,
            ))

    rng.shuffle(selected)
    stats = {f'train_{key}_rows': len(value) for key, value in groups.items()}
    stats['sampled_train_rows'] = len(selected)
    return selected, stats


def row_weight(row: dict[str, Any], args: argparse.Namespace) -> float:
    rank = fused_rank(row)
    if int(row.get('label') or 0) > 0:
        if rank > 300:
            return args.tail_positive_weight
        if rank > 100:
            return args.under_ranked_positive_weight
        return args.positive_weight
    if rank <= 100:
        return args.top100_negative_weight
    if rank <= 300:
        return args.boundary_negative_weight
    return args.tail_negative_weight


def train_tree_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M641TreeRanker, dict[str, Any]]:
    rng = np.random.default_rng(args.random_seed)
    train_rows, stats = sample_training_rows(
        rows,
        max_train_rows=args.max_train_rows,
        rng=rng,
    )
    if not train_rows:
        raise ValueError('no train rows')

    labels = np.asarray(
        [1 if int(row.get('label') or 0) > 0 else 0 for row in train_rows],
        dtype=np.int64,
    )
    if len(set(labels.tolist())) < 2:
        raise ValueError('train rows must include positive and negative labels')

    matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
    weights = np.asarray([row_weight(row, args) for row in train_rows],
                         dtype=np.float64)

    classifier = HistGradientBoostingClassifier(
        early_stopping=False,
        l2_regularization=args.l2_regularization,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_seed,
    )
    classifier.fit(matrix, labels, sample_weight=weights)
    stats.update({
        'feature_count': len(features),
        'label_negative_rows': int((labels == 0).sum()),
        'label_positive_rows': int((labels == 1).sum()),
        'max_iter': args.max_iter,
        'model_n_iter': int(getattr(classifier, 'n_iter_', args.max_iter)),
        'sample_weight_sum': float(weights.sum()),
    })
    return M641TreeRanker(classifier=classifier, features=features), stats


def attach_eval_model_scores(
    rows: list[dict[str, Any]],
    *,
    model: M641TreeRanker,
) -> int:
    eval_rows = [
        row for row in rows
        if row['split'] == 'eval' and row.get('candidate_present') is not False
    ]
    if not eval_rows:
        return 0
    matrix = np.asarray(
        [feature_vector(row, features=model.features) for row in eval_rows],
        dtype=np.float64,
    )
    scores = model.decision_function(matrix)
    for row, score in zip(eval_rows, scores, strict=True):
        row['_m641_model_score'] = float(score)
    return len(eval_rows)


def baseline_scores(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([-float(fused_rank(row)) for row in rows], dtype=np.float64)


def cached_model_scores(
    rows: list[dict[str, Any]],
    *,
    model_blend_alpha: float,
) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    baseline = baseline_scores(rows)
    if model_blend_alpha <= 0.0:
        return baseline
    raw = np.asarray(
        [float(row.get('_m641_model_score', 0.0)) for row in rows],
        dtype=np.float64,
    )
    if model_blend_alpha >= 1.0:
        return raw
    return (
        model_blend_alpha * zscores(raw)
        + (1.0 - model_blend_alpha) * zscores(baseline)
    )


def ranked_rows_cached(
    rows: list[dict[str, Any]],
    *,
    model_blend_alpha: float,
    preserve_top_k: int,
    rerank_max_rank: int,
) -> list[dict[str, Any]]:
    baseline = sorted(rows, key=lambda row: (fused_rank(row), str(row['doc_id'])))
    if preserve_top_k >= len(baseline):
        return baseline
    preserved = baseline[:preserve_top_k]
    preserved_ids = {str(row['doc_id']) for row in preserved}
    if rerank_max_rank > 0:
        eligible_ids = {
            str(row['doc_id'])
            for row in baseline
            if fused_rank(row) <= rerank_max_rank
        }
    else:
        eligible_ids = {str(row['doc_id']) for row in baseline}
    rerankable = [
        row for row in rows
        if (
            str(row['doc_id']) not in preserved_ids
            and str(row['doc_id']) in eligible_ids
        )
    ]
    tail = [
        row for row in baseline
        if (
            str(row['doc_id']) not in preserved_ids
            and str(row['doc_id']) not in eligible_ids
        )
    ]
    scores = cached_model_scores(
        rerankable,
        model_blend_alpha=model_blend_alpha,
    )
    reranked = [
        row for _score, row in sorted(
            zip(scores, rerankable, strict=True),
            key=lambda item: (
                -float(item[0]),
                fused_rank(item[1]),
                str(item[1]['doc_id']),
            ),
        )
    ]
    return preserved + reranked + tail


def evaluate_rows_cached(
    rows: list[dict[str, Any]],
    *,
    model_blend_alpha: float,
    preserve_top_k: int,
    rerank_max_rank: int,
    split: str,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row['split'] != split:
            continue
        grouped.setdefault(row_key(row), []).append(row)

    per_query = []
    promotions = {
        'baseline_positive_top100': 0,
        'candidate_positive_top100': 0,
        'top100_positive_displaced': 0,
        'under_ranked_positive_promoted': 0,
        'under_ranked_positive_total': 0,
    }
    dataset_promotions: dict[str, dict[str, int]] = {}
    for key, query_rows in grouped.items():
        qrels = {
            str(row['doc_id']): float(row.get('rel_score') or 1.0)
            for row in query_rows
            if int(row.get('label') or 0) > 0
        }
        candidate_rows = [
            row for row in query_rows
            if row.get('candidate_present') is not False
        ]
        candidate_doc_ids = {str(row['doc_id']) for row in candidate_rows}
        baseline_ranked = ranked_rows_cached(
            candidate_rows,
            model_blend_alpha=0.0,
            preserve_top_k=0,
            rerank_max_rank=0,
        )
        ranked = ranked_rows_cached(
            candidate_rows,
            model_blend_alpha=model_blend_alpha,
            preserve_top_k=preserve_top_k,
            rerank_max_rank=rerank_max_rank,
        )
        ranked_ids = [str(row['doc_id']) for row in ranked]
        baseline_top100 = {str(row['doc_id']) for row in baseline_ranked[:100]}
        candidate_top100 = set(ranked_ids[:100])
        metrics = metrics_for_query(ranked_ids, qrels, candidate_doc_ids)
        dataset, query_id = key.split('\0', 1)
        dataset_counts = dataset_promotions.setdefault(dataset, {
            'baseline_positive_top100': 0,
            'candidate_positive_top100': 0,
            'top100_positive_displaced': 0,
            'under_ranked_positive_promoted': 0,
            'under_ranked_positive_total': 0,
        })
        for row in query_rows:
            doc_id = str(row['doc_id'])
            if int(row.get('label') or 0) <= 0:
                continue
            was_top100 = doc_id in baseline_top100
            is_top100 = doc_id in candidate_top100
            if was_top100:
                promotions['baseline_positive_top100'] += 1
                dataset_counts['baseline_positive_top100'] += 1
                if not is_top100:
                    promotions['top100_positive_displaced'] += 1
                    dataset_counts['top100_positive_displaced'] += 1
            if is_top100:
                promotions['candidate_positive_top100'] += 1
                dataset_counts['candidate_positive_top100'] += 1
            if not was_top100:
                promotions['under_ranked_positive_total'] += 1
                dataset_counts['under_ranked_positive_total'] += 1
                if is_top100:
                    promotions['under_ranked_positive_promoted'] += 1
                    dataset_counts['under_ranked_positive_promoted'] += 1
        per_query.append({
            'dataset': dataset,
            'metrics': metrics,
            'query_id': query_id,
        })

    metric_keys = (
        'candidate_upper_bound',
        'map_at_100',
        'mrr_at_20',
        'ndcg_at_10',
        'recall_at_100',
    )
    macro = {
        key: mean_metric([row['metrics'] for row in per_query], key)
        for key in metric_keys
    }
    by_dataset: dict[str, list[dict[str, float]]] = {}
    for row in per_query:
        by_dataset.setdefault(row['dataset'], []).append(row['metrics'])
    return {
        'dataset_macro': {
            dataset: {
                key: mean_metric(metrics, key)
                for key in macro
            }
            for dataset, metrics in sorted(by_dataset.items())
        },
        'dataset_promotion_counts': dict(sorted(dataset_promotions.items())),
        'macro': macro,
        'promotion_counts': promotions,
        'query_count': len(per_query),
    }


def evaluate_grid_cached(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    results = []
    for preserve_top_k in args.preserve_top_k_grid:
        for rerank_max_rank in args.rerank_max_rank_grid:
            for alpha in args.model_blend_alpha_grid:
                candidate = evaluate_rows_cached(
                    rows,
                    model_blend_alpha=alpha,
                    preserve_top_k=preserve_top_k,
                    rerank_max_rank=rerank_max_rank,
                    split='eval',
                )
                deltas = {
                    key: metric_delta(candidate, baseline, key)
                    for key in (
                        'ndcg_at_10',
                        'map_at_100',
                        'recall_at_100',
                        'mrr_at_20',
                    )
                }
                recall_deltas = dataset_recall_deltas(
                    baseline=baseline,
                    candidate=candidate,
                )
                results.append({
                    'candidate': candidate,
                    'dataset_recall_deltas': recall_deltas,
                    'deltas': deltas,
                    'dominance': positive_gain_dominance(recall_deltas),
                    'gate_status': gate_status(
                        baseline=baseline,
                        candidate=candidate,
                        ndcg_tolerance=args.ndcg_regression_tolerance,
                        mrr_tolerance=args.mrr_regression_tolerance,
                    ),
                    'model_blend_alpha': alpha,
                    'preserve_top_k': preserve_top_k,
                    'rerank_max_rank': rerank_max_rank,
                })
    return results


def json_safe_grid_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = []
    for result in results:
        safe.append({
            'candidate': result['candidate'],
            'dataset_recall_deltas': result['dataset_recall_deltas'],
            'deltas': result['deltas'],
            'dominance': result['dominance'],
            'gate_status': result['gate_status'],
            'model_blend_alpha': result['model_blend_alpha'],
            'preserve_top_k': result['preserve_top_k'],
            'rerank_max_rank': result['rerank_max_rank'],
        })
    return safe


def classify_breakthrough(
    best: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> str:
    deltas = best['deltas']
    if best['gate_status'] != 'offline_gate_passed':
        return 'not_promoted_gate_failed'
    if deltas['map_at_100'] < 0.0:
        return 'not_promoted_map_regressed'
    if deltas['recall_at_100'] <= args.m629_reference_recall_delta:
        return 'not_promoted_below_m629_recall'
    if deltas['map_at_100'] <= args.m629_reference_map_delta:
        return 'guarded_recall_only_above_m629'
    return 'nonlinear_breakthrough_candidate'


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M641TreeRanker,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'feature_set': args.feature_set,
        'features': list(model.features),
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm641_hist_gradient_boosting_native_boundary',
        'preserve_top_k': best['preserve_top_k'],
        'rerank_max_rank': best['rerank_max_rank'],
        'sklearn_params': model.classifier.get_params(),
        'training_stats': training_stats,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['macro']
    best = payload['best_result']
    candidate = best['candidate']['macro']
    status = payload['promotion_status']
    deltas = best['deltas']
    counts = best['candidate']['promotion_counts']
    reference = payload['m629_reference']
    lines = [
        '# M641 / P1.3 Nonlinear Native-Boundary Ranker',
        '',
        f'Status: `{status}`',
        '',
        '## Goal',
        '',
        (
            'M641 tests whether the M629 native-boundary scorer was limited by '
            'linear model capacity.  It reuses the same frozen P1 candidate '
            'pool, row contract, native replay evaluator, and feature audit '
            'rules, but replaces the linear pairwise scorer with a global '
            'HistGradientBoosting classifier.'
        ),
        '',
        'This is not a dataset-specific tuner and does not use query ids, doc '
        'ids, dataset ids, dense rank, or dense hit flags as model features.',
        '',
        '## Best Native Replay',
        '',
        f"- Gate: `{best['gate_status']}`",
        f"- Model blend alpha: `{best['model_blend_alpha']}`",
        f"- Preserve top-k: `{best['preserve_top_k']}`",
        f"- Rerank max rank: `{best['rerank_max_rank']}`",
        f"- Sampled train rows: `{payload['training_stats']['sampled_train_rows']}`",
        f"- Eval queries: `{payload['baseline']['query_count']}`",
        '',
        '| Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | Cand UB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        (
            f"| `P1.3-a010 proxy` | {baseline['ndcg_at_10']:.6f} | "
            f"{baseline['map_at_100']:.6f} | "
            f"{baseline['recall_at_100']:.6f} | "
            f"{baseline['mrr_at_20']:.6f} | "
            f"{baseline['candidate_upper_bound']:.6f} |"
        ),
        (
            f"| `P1.3-a010+M641` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas',
        '',
        '| Metric | M641 Delta | M629-B Reference Delta |',
        '| --- | ---: | ---: |',
        (
            f"| `recall_at_100` | {deltas['recall_at_100']:+.6f} | "
            f"{reference['recall_at_100']:+.6f} |"
        ),
        (
            f"| `map_at_100` | {deltas['map_at_100']:+.6f} | "
            f"{reference['map_at_100']:+.6f} |"
        ),
        f"| `ndcg_at_10` | {deltas['ndcg_at_10']:+.6f} | +0.000000 |",
        f"| `mrr_at_20` | {deltas['mrr_at_20']:+.6f} | +0.000000 |",
        '',
        '## Promotion Counts',
        '',
        '| Counter | Value |',
        '| --- | ---: |',
    ]
    for key, value in sorted(counts.items()):
        lines.append(f'| `{key}` | {value} |')

    lines.extend([
        '',
        '## Per-Dataset Recall Deltas',
        '',
        '| Dataset | dRecall@100 |',
        '| --- | ---: |',
    ])
    for dataset, delta in sorted(best['dataset_recall_deltas'].items()):
        lines.append(f"| `{dataset}` | {delta:+.6f} |")

    lines.extend([
        '',
        '## Top Grid Results',
        '',
        '| Status | alpha | preserve | window | dNDCG | dMAP | dRecall | dMRR |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for result in sorted(
        payload['grid_results'],
        key=result_sort_key,
        reverse=True,
    )[:12]:
        delta = result['deltas']
        lines.append(
            f"| `{result['gate_status']}` | "
            f"{result['model_blend_alpha']:.3f} | "
            f"{result['preserve_top_k']} | "
            f"{result['rerank_max_rank']} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} |"
        )

    lines.extend([
        '',
        '## Interpretation',
        '',
    ])
    if status == 'nonlinear_breakthrough_candidate':
        lines.append(
            'M641 beats the guarded M629-B reference on both Recall@100 and '
            'MAP@100 while passing the NDCG/MRR guard.  This suggests the '
            'native-boundary scorer was at least partly capacity-limited.'
        )
    else:
        lines.append(
            'M641 does not establish a promotion-grade nonlinear scorer.  If '
            'this result holds on the full native dataset, the current M629 '
            'feature family should be treated as close to exhausted rather '
            'than fixed by more scorer micro-tuning.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm641_p1p3_nonlinear_native_boundary_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm641_p1p3_nonlinear_native_boundary_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm641_p1p3_nonlinear_native_boundary_model.json'
    )

    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_tree_ranker(
        rows,
        args=args,
        features=features,
    )
    scored_eval_rows = attach_eval_model_scores(rows, model=model)
    training_stats['scored_eval_rows'] = scored_eval_rows
    baseline = evaluate_rows_cached(
        rows,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    grid_results = evaluate_grid_cached(
        rows,
        args=args,
        baseline=baseline,
    )
    best = max(grid_results, key=result_sort_key)
    promotion_status = classify_breakthrough(best, args=args)
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'features': list(features),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'm629_reference': {
            'map_at_100': args.m629_reference_map_delta,
            'recall_at_100': args.m629_reference_recall_delta,
        },
        'model_json': str(model_json),
        'promotion_status': promotion_status,
        'schema': 'm641_nonlinear_native_boundary_ranker_v1',
        'training_stats': training_stats,
    }
    write_model_json(
        model_json,
        args=args,
        best=best,
        model=model,
        training_stats=training_stats,
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    best = payload['best_result']
    print(json.dumps({
        'best_status': best['gate_status'],
        'deltas': best['deltas'],
        'model_json': payload['model_json'],
        'promotion_status': payload['promotion_status'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
