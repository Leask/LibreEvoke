#!/usr/bin/env python3
"""Train M648 soft slot-promotion scorer with protected-slot risk penalty.

M648 combines the two useful partial signals:

- M646 soft 96-100 slot promotion score preserves MAP/Recall balance.
- M647 slot assignment exposes protected-positive displacement risk.

Unlike M647, this script does not hard-swap documents.  It computes a soft row
score:

    promotion_score - risk_lambda * protected_slot_risk

The final score is replayed through the same native-boundary row reranker used
by M641-M646.
"""

from __future__ import annotations

import argparse
import json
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

from audit_m642_m641_dominance import analyze_run
from train_m628_top100_promotion_ranker import parse_float_grid
from train_m628_top100_promotion_ranker import parse_int_grid
from train_m629_native_boundary_ranker import DEFAULT_INPUT
from train_m629_native_boundary_ranker import feature_vector
from train_m629_native_boundary_ranker import features_for_set
from train_m629_native_boundary_ranker import fused_rank
from train_m629_native_boundary_ranker import load_rows
from train_m629_native_boundary_ranker import result_sort_key
from train_m629_native_boundary_ranker import row_key
from train_m641_nonlinear_native_boundary_ranker import evaluate_grid_cached
from train_m641_nonlinear_native_boundary_ranker import evaluate_rows_cached
from train_m646_query_local_swap_ranker import aggregate_scores
from train_m646_query_local_swap_ranker import train_m646_ranker


DEFAULT_OUTPUT_ROOT = Path('runs/m648_p1p3_soft_risk_penalty_ranker_v1')


@dataclass
class M648RiskRanker:
    classifier: HistGradientBoostingClassifier
    features: tuple[str, ...]

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        probabilities = self.classifier.predict_proba(matrix)[:, 1]
        clipped = np.clip(probabilities, 1.0e-6, 1.0 - 1.0e-6)
        return np.log(clipped / (1.0 - clipped))

    def risk_probability(self, matrix: np.ndarray) -> np.ndarray:
        return np.asarray(self.classifier.predict_proba(matrix)[:, 1],
                          dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M648 soft slot-risk penalty ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--pair-feature-mode',
                        choices=('diff', 'diff_abs', 'diff_abs_concat'),
                        default='diff_abs')
    parser.add_argument('--random-seed', type=int, default=6481)
    parser.add_argument('--max-pair-rows', type=int, default=240_000)
    parser.add_argument('--max-iter', type=int, default=120)
    parser.add_argument('--learning-rate', type=float, default=0.04)
    parser.add_argument('--max-leaf-nodes', type=int, default=31)
    parser.add_argument('--l2-regularization', type=float, default=0.05)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--positive-max-rank', type=int, default=1000)
    parser.add_argument('--max-under-positives-per-query', type=int, default=16)
    parser.add_argument('--swap-negative-min-rank', type=int, default=96)
    parser.add_argument('--swap-negative-max-rank', type=int, default=100)
    parser.add_argument('--swap-negatives-per-positive', type=int, default=32)
    parser.add_argument('--protected-positives-per-positive', type=int,
                        default=16)
    parser.add_argument('--top-positive-negative-pairs-per-query', type=int,
                        default=64)
    parser.add_argument('--max-pairs-per-query', type=int, default=512)
    parser.add_argument('--promotion-pair-weight', type=float, default=8.0)
    parser.add_argument('--protection-pair-weight', type=float, default=4.0)
    parser.add_argument('--top-positive-negative-weight', type=float,
                        default=1.0)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.25)
    parser.add_argument('--dataset-weight-min', type=float, default=0.5)
    parser.add_argument('--dataset-weight-max', type=float, default=2.0)
    parser.add_argument('--score-opponent-min-rank', type=int, default=96)
    parser.add_argument('--score-opponent-max-rank', type=int, default=100)
    parser.add_argument('--score-batch-size', type=int, default=256)
    parser.add_argument('--score-aggregation',
                        choices=('mean', 'topk_mean'),
                        default='mean')
    parser.add_argument('--score-top-k', type=int, default=5)
    parser.add_argument('--risk-penalty-grid', type=parse_float_grid,
                        default=parse_float_grid('0.0,0.25,0.50,0.75,1.0'))
    parser.add_argument('--risk-aggregation',
                        choices=('mean', 'max', 'weighted_mean'),
                        default='weighted_mean')
    parser.add_argument('--risk-positive-weight', type=float, default=8.0)
    parser.add_argument('--risk-negative-weight', type=float, default=1.0)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.08,0.10,0.12,0.15,0.20'))
    parser.add_argument('--preserve-top-k-grid', type=parse_int_grid,
                        default=parse_int_grid('95,98,99'))
    parser.add_argument('--rerank-max-rank-grid', type=parse_int_grid,
                        default=parse_int_grid('250,300,350'))
    parser.add_argument('--ndcg-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--mrr-regression-tolerance', type=float, default=0.001)
    parser.add_argument('--promotion-recall-threshold', type=float, default=0.005)
    parser.add_argument('--dataset-regression-threshold', type=float,
                        default=0.001)
    parser.add_argument('--max-positive-dataset-share', type=float,
                        default=0.75)
    parser.add_argument('--m629-reference-recall-delta', type=float,
                        default=0.001923)
    parser.add_argument('--m629-reference-map-delta', type=float,
                        default=0.000078)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_jsonl.exists():
        raise FileNotFoundError(args.input_jsonl)
    for name in (
        'max_pair_rows',
        'max_iter',
        'max_leaf_nodes',
        'min_samples_leaf',
        'positive_max_rank',
        'max_under_positives_per_query',
        'swap_negative_min_rank',
        'swap_negative_max_rank',
        'swap_negatives_per_positive',
        'protected_positives_per_positive',
        'top_positive_negative_pairs_per_query',
        'max_pairs_per_query',
        'score_opponent_min_rank',
        'score_opponent_max_rank',
        'score_batch_size',
        'score_top_k',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in (
        'learning_rate',
        'promotion_pair_weight',
        'protection_pair_weight',
        'top_positive_negative_weight',
        'dataset_weight_min',
        'dataset_weight_max',
        'risk_positive_weight',
        'risk_negative_weight',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if args.l2_regularization < 0.0:
        raise ValueError('--l2-regularization must be non-negative')
    if args.swap_negative_max_rank < args.swap_negative_min_rank:
        raise ValueError('--swap-negative-max-rank must be >= min')
    if args.score_opponent_max_rank < args.score_opponent_min_rank:
        raise ValueError('--score-opponent-max-rank must be >= min')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


def train_risk_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M648RiskRanker, dict[str, Any]]:
    train_slots = [
        row for row in rows
        if (
            row['split'] == 'train'
            and row.get('candidate_present') is not False
            and args.score_opponent_min_rank
            <= fused_rank(row)
            <= args.score_opponent_max_rank
        )
    ]
    if not train_slots:
        raise ValueError('no risk training slots')
    labels = np.asarray([1 if is_positive(row) else 0 for row in train_slots],
                        dtype=np.int64)
    if len(set(labels.tolist())) < 2:
        raise ValueError('risk slots must include positive and negative labels')
    matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_slots],
        dtype=np.float64,
    )
    weights = np.asarray([
        args.risk_positive_weight if label else args.risk_negative_weight
        for label in labels
    ], dtype=np.float64)
    classifier = HistGradientBoostingClassifier(
        early_stopping=False,
        l2_regularization=args.l2_regularization,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_seed + 17,
    )
    classifier.fit(matrix, labels, sample_weight=weights)
    stats = {
        'risk_negative_slots': int((labels == 0).sum()),
        'risk_positive_slots': int((labels == 1).sum()),
        'risk_sample_weight_sum': float(weights.sum()),
        'risk_train_slots': len(train_slots),
    }
    return M648RiskRanker(classifier=classifier, features=features), stats


def score_candidate_slot_pairs(
    candidates: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    *,
    features: tuple[str, ...],
    promotion_model: Any,
) -> np.ndarray:
    if not candidates or not slots:
        return np.zeros((len(candidates), len(slots)), dtype=np.float64)
    candidate_matrix = np.asarray(
        [feature_vector(row, features=features) for row in candidates],
        dtype=np.float64,
    )
    slot_matrix = np.asarray(
        [feature_vector(row, features=features) for row in slots],
        dtype=np.float64,
    )
    candidate_scaled = promotion_model.scale_matrix(candidate_matrix)
    slot_scaled = promotion_model.scale_matrix(slot_matrix)
    candidate_count = len(candidates)
    slot_count = len(slots)
    better = np.repeat(candidate_scaled, slot_count, axis=0)
    worse = np.tile(slot_scaled, (candidate_count, 1))
    scores = promotion_model.pair_decision_function(better, worse)
    return scores.reshape(candidate_count, slot_count)


def aggregate_risk(
    scores: np.ndarray,
    risks: np.ndarray,
    *,
    args: argparse.Namespace,
) -> np.ndarray:
    if scores.size == 0:
        return np.asarray([], dtype=np.float64)
    if args.risk_aggregation == 'mean':
        return np.tile(risks.mean(), scores.shape[0])
    if args.risk_aggregation == 'max':
        return np.tile(risks.max(), scores.shape[0])
    if args.risk_aggregation == 'weighted_mean':
        shifted = scores - scores.max(axis=1, keepdims=True)
        weights = np.exp(shifted)
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
        return (weights * risks[None, :]).sum(axis=1)
    raise ValueError(f'unknown risk aggregation: {args.risk_aggregation}')


def score_query_rows(
    query_rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
    promotion_model: Any,
    risk_lambda: float,
    risk_model: M648RiskRanker,
) -> int:
    candidate_rows = [
        row for row in query_rows
        if row.get('candidate_present') is not False
    ]
    if not candidate_rows:
        return 0
    slots = [
        row for row in candidate_rows
        if (
            args.score_opponent_min_rank
            <= fused_rank(row)
            <= args.score_opponent_max_rank
        )
    ]
    if not slots:
        baseline = sorted(
            candidate_rows,
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )
        slots = baseline[:min(100, len(baseline))]
    if not slots:
        return 0
    promotion_scores = score_candidate_slot_pairs(
        candidate_rows,
        slots,
        features=features,
        promotion_model=promotion_model,
    )
    promotion = aggregate_scores(promotion_scores, args=args)
    slot_matrix = np.asarray(
        [feature_vector(row, features=features) for row in slots],
        dtype=np.float64,
    )
    slot_risks = risk_model.risk_probability(slot_matrix)
    risk = aggregate_risk(promotion_scores, slot_risks, args=args)
    final_scores = promotion - risk_lambda * risk
    for row, score in zip(candidate_rows, final_scores, strict=True):
        row['_m641_model_score'] = float(score)
    return len(candidate_rows)


def attach_eval_scores(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
    promotion_model: Any,
    risk_lambda: float,
    risk_model: M648RiskRanker,
) -> int:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row['split'] != 'eval':
            continue
        grouped.setdefault(row_key(row), []).append(row)
    scored = 0
    for query_rows in grouped.values():
        scored += score_query_rows(
            query_rows,
            args=args,
            features=features,
            promotion_model=promotion_model,
            risk_lambda=risk_lambda,
            risk_model=risk_model,
        )
    return scored


def evaluate_risk_grid(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    baseline: dict[str, Any],
    features: tuple[str, ...],
    promotion_model: Any,
    risk_model: M648RiskRanker,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    results = []
    scored_by_lambda: dict[str, int] = {}
    for risk_lambda in args.risk_penalty_grid:
        scored = attach_eval_scores(
            rows,
            args=args,
            features=features,
            promotion_model=promotion_model,
            risk_lambda=risk_lambda,
            risk_model=risk_model,
        )
        scored_by_lambda[str(risk_lambda)] = scored
        for result in evaluate_grid_cached(rows, args=args, baseline=baseline):
            cloned = dict(result)
            cloned['risk_penalty_lambda'] = risk_lambda
            results.append(cloned)
    return results, scored_by_lambda


def classify_m648(audit: dict[str, Any]) -> str:
    if audit['promotion_ready']:
        return 'promotion_ready'
    if audit['beats_m629_reference']:
        if audit['dominance_passed']:
            return 'capacity_breakthrough_dominance_passed'
        return 'capacity_breakthrough_dominance_limited'
    return 'not_promoted'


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
            'risk_penalty_lambda': result['risk_penalty_lambda'],
        })
    return safe


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    promotion_stats: dict[str, Any],
    risk_stats: dict[str, Any],
) -> None:
    payload = {
        'feature_set': args.feature_set,
        'features': list(features_for_set(args.feature_set)),
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm648_soft_promotion_with_slot_risk_penalty',
        'preserve_top_k': best['preserve_top_k'],
        'rerank_max_rank': best['rerank_max_rank'],
        'risk_aggregation': args.risk_aggregation,
        'risk_penalty_lambda': best['risk_penalty_lambda'],
        'risk_stats': risk_stats,
        'promotion_stats': promotion_stats,
        'score_opponent_max_rank': args.score_opponent_max_rank,
        'score_opponent_min_rank': args.score_opponent_min_rank,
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
    audit = payload['dominance_audit']
    counts = best['candidate']['promotion_counts']
    deltas = best['deltas']
    lines = [
        '# M648 / P1.3 Soft Slot-Risk Penalty Ranker',
        '',
        f"Status: `{payload['promotion_status']}`",
        '',
        '## Goal',
        '',
        (
            'M648 keeps M646 soft promotion scoring and subtracts a learned '
            'protected-slot risk penalty before native row reranking.'
        ),
        '',
        '## Training Surface',
        '',
        f"- promotion pairs: `{payload['promotion_stats']['pair_count']}`",
        f"- risk train slots: `{payload['risk_stats']['risk_train_slots']}`",
        f"- risk positive slots: `{payload['risk_stats']['risk_positive_slots']}`",
        f"- risk negative slots: `{payload['risk_stats']['risk_negative_slots']}`",
        '',
        '## Best Replay',
        '',
        f"- risk lambda: `{best['risk_penalty_lambda']}`",
        f"- alpha: `{best['model_blend_alpha']}`",
        f"- preserve top-k: `{best['preserve_top_k']}`",
        f"- window: `{best['rerank_max_rank']}`",
        f"- gate: `{best['gate_status']}`",
        f"- dominance passed: `{audit['dominance_passed']}`",
        f"- promotion ready: `{audit['promotion_ready']}`",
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
            f"| `P1.3-a010+M648` | {candidate['ndcg_at_10']:.6f} | "
            f"{candidate['map_at_100']:.6f} | "
            f"{candidate['recall_at_100']:.6f} | "
            f"{candidate['mrr_at_20']:.6f} | "
            f"{candidate['candidate_upper_bound']:.6f} |"
        ),
        '',
        '## Deltas And Audit',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
        f"| dNDCG@10 | {deltas['ndcg_at_10']:+.6f} |",
        f"| dMAP@100 | {deltas['map_at_100']:+.6f} |",
        f"| dRecall@100 | {deltas['recall_at_100']:+.6f} |",
        f"| dMRR@20 | {deltas['mrr_at_20']:+.6f} |",
        f"| net top100 positives | {audit['net_top100_positives']} |",
        f"| positive gain efficiency | {audit['positive_gain_efficiency']:.3f} |",
        (
            f"| max positive dataset share | "
            f"{audit['positive_share']['max_positive_share']:.3f} |"
        ),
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
        '## Dataset Recall Deltas',
        '',
        '| Dataset | dRecall@100 |',
        '| --- | ---: |',
    ])
    for dataset, delta in sorted(best['dataset_recall_deltas'].items()):
        lines.append(f'| `{dataset}` | {delta:+.6f} |')
    regressions = ', '.join(sorted(audit['major_regressions'])) or 'none'
    lines.extend([
        '',
        '## Interpretation',
        '',
        f'- Major regressions: `{regressions}`',
    ])
    if payload['promotion_status'] == 'promotion_ready':
        lines.append('- M648 passes the current offline promotion gates.')
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_passed':
        lines.append('- M648 beats M629 and passes dominance but misses Recall.')
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_limited':
        lines.append(
            '- M648 keeps a capacity breakthrough but fails dominance or '
            'promotion readiness.'
        )
    else:
        lines.append('- M648 is not strong enough in this form.')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm648_soft_risk_penalty_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm648_soft_risk_penalty_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm648_soft_risk_penalty_model.json'
    )
    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    promotion_model, promotion_stats = train_m646_ranker(
        rows,
        args=args,
        features=features,
    )
    risk_model, risk_stats = train_risk_ranker(
        rows,
        args=args,
        features=features,
    )
    baseline = evaluate_rows_cached(
        rows,
        model_blend_alpha=0.0,
        preserve_top_k=0,
        rerank_max_rank=0,
        split='eval',
    )
    grid_results, scored_by_lambda = evaluate_risk_grid(
        rows,
        args=args,
        baseline=baseline,
        features=features,
        promotion_model=promotion_model,
        risk_model=risk_model,
    )
    best = max(grid_results, key=result_sort_key)
    audit = analyze_run('m648', output_json, {'best_result': best}, args)
    promotion_status = classify_m648(audit)
    payload = {
        'baseline': baseline,
        'best_result': best,
        'created_at_unix': time.time(),
        'dominance_audit': audit,
        'elapsed_seconds': time.monotonic() - started,
        'feature_set': args.feature_set,
        'features': list(features),
        'grid_results': json_safe_grid_results(grid_results),
        'input_jsonl': str(args.input_jsonl),
        'model_json': str(model_json),
        'promotion_stats': promotion_stats,
        'promotion_status': promotion_status,
        'risk_stats': risk_stats,
        'schema': 'm648_soft_risk_penalty_ranker_v1',
        'scored_by_lambda': scored_by_lambda,
    }
    write_model_json(
        model_json,
        args=args,
        best=best,
        promotion_stats=promotion_stats,
        risk_stats=risk_stats,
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
        'risk_penalty_lambda': best['risk_penalty_lambda'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
