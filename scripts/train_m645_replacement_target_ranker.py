#!/usr/bin/env python3
"""Train M645 nonlinear replacement-target native-boundary scorer.

M645 converts M644's query-local replacement supervision into row targets for a
nonlinear scorer:

- protected top100 positives get the highest target
- under-ranked positives get a middle-high target
- safe top100 negatives get the lowest target

This keeps M641's nonlinear capacity while injecting M644's protection signal.
Dataset/query/doc identifiers are used only for grouping and reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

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
from train_m641_nonlinear_native_boundary_ranker import attach_eval_model_scores
from train_m641_nonlinear_native_boundary_ranker import evaluate_grid_cached
from train_m641_nonlinear_native_boundary_ranker import evaluate_rows_cached
from train_m641_nonlinear_native_boundary_ranker import json_safe_grid_results


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m645_p1p3_replacement_target_ranker_v1',
)


@dataclass
class M645RegressorRanker:
    regressor: HistGradientBoostingRegressor
    features: tuple[str, ...]

    def decision_function(self, matrix: np.ndarray) -> np.ndarray:
        return self.regressor.predict(matrix)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M645 nonlinear replacement-target ranker.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--max-train-rows', type=int, default=180_000)
    parser.add_argument('--random-seed', type=int, default=6451)
    parser.add_argument('--max-iter', type=int, default=120)
    parser.add_argument('--learning-rate', type=float, default=0.04)
    parser.add_argument('--max-leaf-nodes', type=int, default=31)
    parser.add_argument('--l2-regularization', type=float, default=0.05)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--positive-max-rank', type=int, default=1000)
    parser.add_argument('--negative-max-rank', type=int, default=100)
    parser.add_argument('--boundary-negative-max-rank', type=int, default=300)
    parser.add_argument('--max-under-positives-per-query', type=int, default=16)
    parser.add_argument('--safe-negatives-per-positive', type=int, default=16)
    parser.add_argument('--protected-positives-per-positive', type=int,
                        default=16)
    parser.add_argument('--boundary-negatives-per-query', type=int, default=32)
    parser.add_argument('--tail-negatives-per-query', type=int, default=32)
    parser.add_argument('--protected-target', type=float, default=2.0)
    parser.add_argument('--under-positive-target', type=float, default=1.35)
    parser.add_argument('--tail-positive-target', type=float, default=1.15)
    parser.add_argument('--safe-negative-target', type=float, default=0.0)
    parser.add_argument('--boundary-negative-target', type=float, default=0.20)
    parser.add_argument('--tail-negative-target', type=float, default=-0.05)
    parser.add_argument('--protected-weight', type=float, default=5.0)
    parser.add_argument('--under-positive-weight', type=float, default=4.0)
    parser.add_argument('--tail-positive-weight', type=float, default=3.0)
    parser.add_argument('--safe-negative-weight', type=float, default=2.0)
    parser.add_argument('--boundary-negative-weight', type=float, default=1.0)
    parser.add_argument('--tail-negative-weight', type=float, default=0.75)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.25)
    parser.add_argument('--dataset-weight-min', type=float, default=0.5)
    parser.add_argument('--dataset-weight-max', type=float, default=2.0)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.05,0.08,0.10,0.12,0.15'))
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
        'max_train_rows',
        'max_iter',
        'max_leaf_nodes',
        'min_samples_leaf',
        'positive_max_rank',
        'negative_max_rank',
        'boundary_negative_max_rank',
        'max_under_positives_per_query',
        'safe_negatives_per_positive',
        'protected_positives_per_positive',
        'boundary_negatives_per_query',
        'tail_negatives_per_query',
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    for name in (
        'learning_rate',
        'protected_weight',
        'under_positive_weight',
        'tail_positive_weight',
        'safe_negative_weight',
        'boundary_negative_weight',
        'tail_negative_weight',
        'dataset_weight_min',
        'dataset_weight_max',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')
    if args.l2_regularization < 0.0:
        raise ValueError('--l2-regularization must be non-negative')
    if not 0.0 <= args.dataset_balance_exponent <= 2.0:
        raise ValueError('--dataset-balance-exponent must be in [0, 2]')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')
    if not args.protected_target > args.under_positive_target:
        raise ValueError('--protected-target must exceed under-positive target')
    if not args.under_positive_target > args.safe_negative_target:
        raise ValueError('--under-positive-target must exceed safe negative')


def is_positive(row: dict[str, Any]) -> bool:
    return int(row.get('label') or 0) > 0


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


def train_rows_by_query(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row['split'] != 'train':
            continue
        if row.get('candidate_present') is False:
            continue
        grouped[row_key(row)].append(row)
    return grouped


def row_role(row: dict[str, Any]) -> str:
    rank = fused_rank(row)
    if is_positive(row):
        if rank <= 100:
            return 'protected_positive'
        if rank <= 300:
            return 'under_positive'
        return 'tail_positive'
    if rank <= 100:
        return 'safe_negative'
    if rank <= 300:
        return 'boundary_negative'
    return 'tail_negative'


def target_for_role(role: str, args: argparse.Namespace) -> float:
    return {
        'boundary_negative': args.boundary_negative_target,
        'protected_positive': args.protected_target,
        'safe_negative': args.safe_negative_target,
        'tail_negative': args.tail_negative_target,
        'tail_positive': args.tail_positive_target,
        'under_positive': args.under_positive_target,
    }[role]


def weight_for_role(role: str, args: argparse.Namespace) -> float:
    return {
        'boundary_negative': args.boundary_negative_weight,
        'protected_positive': args.protected_weight,
        'safe_negative': args.safe_negative_weight,
        'tail_negative': args.tail_negative_weight,
        'tail_positive': args.tail_positive_weight,
        'under_positive': args.under_positive_weight,
    }[role]


def dataset_weights(
    rows: list[dict[str, Any]],
    *,
    exponent: float,
    weight_min: float,
    weight_max: float,
) -> dict[str, float]:
    counts = Counter(str(row['dataset']) for row in rows)
    if not counts:
        return {}
    mean_count = sum(counts.values()) / len(counts)
    return {
        dataset: min(
            weight_max,
            max(weight_min, (mean_count / max(count, 1)) ** exponent),
        )
        for dataset, count in counts.items()
    }


def build_replacement_target_rows(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(args.random_seed)
    grouped = train_rows_by_query(rows)
    selected: list[dict[str, Any]] = []
    role_counts: Counter[str] = Counter()
    query_count_with_under_positive = 0
    for query_rows in grouped.values():
        positives = [row for row in query_rows if is_positive(row)]
        negatives = [row for row in query_rows if not is_positive(row)]
        protected = sorted(
            [row for row in positives if fused_rank(row) <= 100],
            key=lambda row: (-fused_rank(row), str(row['doc_id'])),
        )
        under = sorted(
            [
                row for row in positives
                if 100 < fused_rank(row) <= args.positive_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )[:args.max_under_positives_per_query]
        if under:
            query_count_with_under_positive += 1
        safe_negatives = sorted(
            [
                row for row in negatives
                if fused_rank(row) <= args.negative_max_rank
            ],
            key=lambda row: (-fused_rank(row), str(row['doc_id'])),
        )
        boundary_negatives = sorted(
            [
                row for row in negatives
                if 100 < fused_rank(row) <= args.boundary_negative_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )
        tail_negatives = sorted(
            [
                row for row in negatives
                if fused_rank(row) > args.boundary_negative_max_rank
            ],
            key=lambda row: (fused_rank(row), str(row['doc_id'])),
        )

        query_selection = []
        query_selection.extend(under)
        for positive in under:
            query_selection.extend(protected[:args.protected_positives_per_positive])
            query_selection.extend(safe_negatives[:args.safe_negatives_per_positive])
        if not under:
            query_selection.extend(protected[:args.protected_positives_per_positive])
            query_selection.extend(safe_negatives[:args.safe_negatives_per_positive])
        query_selection.extend(sample_without_replacement(
            boundary_negatives,
            limit=args.boundary_negatives_per_query,
            rng=rng,
        ))
        query_selection.extend(sample_without_replacement(
            tail_negatives,
            limit=args.tail_negatives_per_query,
            rng=rng,
        ))

        seen: set[int] = set()
        for row in query_selection:
            row_id = id(row)
            if row_id in seen:
                continue
            seen.add(row_id)
            selected.append(row)
            role_counts[row_role(row)] += 1

    if len(selected) > args.max_train_rows:
        selected = sample_without_replacement(
            selected,
            limit=args.max_train_rows,
            rng=rng,
        )
        role_counts = Counter(row_role(row) for row in selected)

    stats = {
        'query_count': len(grouped),
        'query_count_with_under_positive': query_count_with_under_positive,
        'role_counts': dict(sorted(role_counts.items())),
        'sampled_train_rows': len(selected),
    }
    return selected, stats


def train_m645_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M645RegressorRanker, dict[str, Any]]:
    train_rows, stats = build_replacement_target_rows(rows, args=args)
    if not train_rows:
        raise ValueError('no replacement target rows')
    dataset_weight_map = dataset_weights(
        train_rows,
        exponent=args.dataset_balance_exponent,
        weight_min=args.dataset_weight_min,
        weight_max=args.dataset_weight_max,
    )
    matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
    targets = np.asarray(
        [target_for_role(row_role(row), args) for row in train_rows],
        dtype=np.float64,
    )
    weights = np.asarray([
        weight_for_role(row_role(row), args)
        * dataset_weight_map[str(row['dataset'])]
        for row in train_rows
    ], dtype=np.float64)
    regressor = HistGradientBoostingRegressor(
        early_stopping=False,
        l2_regularization=args.l2_regularization,
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_seed,
    )
    regressor.fit(matrix, targets, sample_weight=weights)
    stats.update({
        'dataset_weight_map': dict(sorted(dataset_weight_map.items())),
        'feature_count': len(features),
        'max_iter': args.max_iter,
        'model_n_iter': int(getattr(regressor, 'n_iter_', args.max_iter)),
        'sample_weight_sum': float(weights.sum()),
        'target_mean': float(targets.mean()),
        'target_std': float(targets.std()),
    })
    return M645RegressorRanker(regressor=regressor, features=features), stats


def classify_m645(audit: dict[str, Any]) -> str:
    if audit['promotion_ready']:
        return 'promotion_ready'
    if audit['beats_m629_reference']:
        if audit['dominance_passed']:
            return 'capacity_breakthrough_dominance_passed'
        return 'capacity_breakthrough_dominance_limited'
    return 'not_promoted'


def write_model_json(
    path: Path,
    *,
    args: argparse.Namespace,
    best: dict[str, Any],
    model: M645RegressorRanker,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'feature_set': args.feature_set,
        'features': list(model.features),
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm645_hist_gradient_boosting_replacement_target',
        'preserve_top_k': best['preserve_top_k'],
        'rerank_max_rank': best['rerank_max_rank'],
        'sklearn_params': model.regressor.get_params(),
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
    audit = payload['dominance_audit']
    counts = best['candidate']['promotion_counts']
    deltas = best['deltas']
    lines = [
        '# M645 / P1.3 Nonlinear Replacement-Target Ranker',
        '',
        f"Status: `{payload['promotion_status']}`",
        '',
        '## Goal',
        '',
        (
            'M645 converts M644 query-local replacement supervision into '
            'graded row targets and trains a nonlinear regressor.  It is meant '
            'to combine M641 capacity with M644 protected-positive constraints.'
        ),
        '',
        '## Training Surface',
        '',
        '| Role | Count |',
        '| --- | ---: |',
    ]
    for role, count in payload['training_stats']['role_counts'].items():
        lines.append(f'| `{role}` | {count} |')
    lines.extend([
        '',
        '## Best Replay',
        '',
        f"- Gate: `{best['gate_status']}`",
        f"- alpha: `{best['model_blend_alpha']}`",
        f"- preserve top-k: `{best['preserve_top_k']}`",
        f"- window: `{best['rerank_max_rank']}`",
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
            f"| `P1.3-a010+M645` | {candidate['ndcg_at_10']:.6f} | "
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
    ])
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
        lines.append(
            '- M645 passes offline promotion and dominance gates; next step is '
            'native DB/plugin replay.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_passed':
        lines.append(
            '- M645 beats M629 and passes dominance but misses the Recall gate.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_limited':
        lines.append(
            '- M645 preserves a capacity breakthrough but still fails dominance '
            'or per-dataset regression checks.'
        )
    else:
        lines.append(
            '- M645 does not beat the M629 reference; replacement-target '
            'regression in this form is not enough.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm645_replacement_target_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm645_replacement_target_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm645_replacement_target_model.json'
    )

    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_m645_ranker(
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
    audit = analyze_run('m645', output_json, {'best_result': best}, args)
    promotion_status = classify_m645(audit)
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
        'promotion_status': promotion_status,
        'schema': 'm645_replacement_target_ranker_v1',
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
