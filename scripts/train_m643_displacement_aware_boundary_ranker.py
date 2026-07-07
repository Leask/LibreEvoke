#!/usr/bin/env python3
"""Train M643 displacement-aware nonlinear native-boundary scorer.

M643 keeps the M641 nonlinear scorer architecture and cached native replay, but
changes the training distribution and row weights:

- dataset-balanced row sampling
- dataset-balanced sample weights
- stronger top100-positive protection
- explicit promotion-readiness classification with dominance constraints

It is still a global scorer.  Dataset ids are used only for balancing the
training surface and reporting; they are not inference features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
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
from train_m641_nonlinear_native_boundary_ranker import M641TreeRanker
from train_m641_nonlinear_native_boundary_ranker import attach_eval_model_scores
from train_m641_nonlinear_native_boundary_ranker import evaluate_grid_cached
from train_m641_nonlinear_native_boundary_ranker import evaluate_rows_cached
from train_m641_nonlinear_native_boundary_ranker import json_safe_grid_results


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m643_p1p3_displacement_aware_boundary_ranker_v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train M643 displacement-aware native-boundary scorer.',
    )
    parser.add_argument('--input-jsonl', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--model-json', type=Path)
    parser.add_argument('--feature-set', choices=('base', 'cross'),
                        default='cross')
    parser.add_argument('--max-train-rows', type=int, default=160_000)
    parser.add_argument('--random-seed', type=int, default=6431)
    parser.add_argument('--max-iter', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=0.04)
    parser.add_argument('--max-leaf-nodes', type=int, default=31)
    parser.add_argument('--l2-regularization', type=float, default=0.05)
    parser.add_argument('--min-samples-leaf', type=int, default=20)
    parser.add_argument('--top100-positive-weight', type=float, default=8.0)
    parser.add_argument('--under-ranked-positive-weight', type=float,
                        default=5.0)
    parser.add_argument('--tail-positive-weight', type=float, default=6.0)
    parser.add_argument('--top100-negative-weight', type=float, default=2.25)
    parser.add_argument('--boundary-negative-weight', type=float, default=1.25)
    parser.add_argument('--tail-negative-weight', type=float, default=0.75)
    parser.add_argument('--dataset-balance-exponent', type=float, default=0.5)
    parser.add_argument('--dataset-weight-min', type=float, default=0.50)
    parser.add_argument('--dataset-weight-max', type=float, default=2.00)
    parser.add_argument('--model-blend-alpha-grid', type=parse_float_grid,
                        default=parse_float_grid('0.08,0.10,0.12,0.15'))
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
    if not 0.0 <= args.dataset_balance_exponent <= 2.0:
        raise ValueError('--dataset-balance-exponent must be in [0, 2]')
    if args.dataset_weight_min <= 0.0:
        raise ValueError('--dataset-weight-min must be positive')
    if args.dataset_weight_max < args.dataset_weight_min:
        raise ValueError('--dataset-weight-max must be >= min')
    for name in (
        'top100_positive_weight',
        'under_ranked_positive_weight',
        'tail_positive_weight',
        'top100_negative_weight',
        'boundary_negative_weight',
        'tail_negative_weight',
    ):
        if getattr(args, name) <= 0.0:
            raise ValueError(f'--{name.replace("_", "-")} must be positive')


def train_candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if row['split'] == 'train' and row.get('candidate_present') is not False
    ]


def row_category(row: dict[str, Any]) -> str:
    rank = fused_rank(row)
    if int(row.get('label') or 0) > 0:
        if rank <= 100:
            return 'top100_positive'
        if rank <= 300:
            return 'boundary_positive'
        return 'tail_positive'
    if rank <= 100:
        return 'top100_negative'
    if rank <= 300:
        return 'boundary_negative'
    return 'tail_negative'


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


def sample_dataset_balanced_rows(
    rows: list[dict[str, Any]],
    *,
    max_train_rows: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = train_candidate_rows(rows)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_dataset[str(row['dataset'])].append(row)
    if not by_dataset:
        raise ValueError('no train rows')

    per_dataset_limit = math.ceil(max_train_rows / len(by_dataset))
    selected: list[dict[str, Any]] = []
    dataset_selected: dict[str, int] = {}
    for dataset, dataset_rows in sorted(by_dataset.items()):
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in dataset_rows:
            by_category[row_category(row)].append(row)

        dataset_selection: list[dict[str, Any]] = []
        positives = (
            by_category['top100_positive']
            + by_category['boundary_positive']
            + by_category['tail_positive']
        )
        positive_limit = min(len(positives), max(1, per_dataset_limit // 3))
        dataset_selection.extend(sample_without_replacement(
            positives,
            limit=positive_limit,
            rng=rng,
        ))
        remaining = per_dataset_limit - len(dataset_selection)
        quotas = {
            'top100_negative': math.floor(remaining * 0.30),
            'boundary_negative': math.floor(remaining * 0.50),
        }
        quotas['tail_negative'] = remaining - sum(quotas.values())
        for category, limit in quotas.items():
            dataset_selection.extend(sample_without_replacement(
                by_category[category],
                limit=limit,
                rng=rng,
            ))
        if len(dataset_selection) < per_dataset_limit:
            selected_ids = {id(row) for row in dataset_selection}
            remainder = [
                row for row in dataset_rows
                if id(row) not in selected_ids
            ]
            dataset_selection.extend(sample_without_replacement(
                remainder,
                limit=per_dataset_limit - len(dataset_selection),
                rng=rng,
            ))
        selected.extend(dataset_selection[:per_dataset_limit])
        dataset_selected[dataset] = len(dataset_selection[:per_dataset_limit])

    if len(selected) > max_train_rows:
        selected = sample_without_replacement(
            selected,
            limit=max_train_rows,
            rng=rng,
        )
    rng.shuffle(selected)
    return selected, {
        'dataset_selected_rows': dataset_selected,
        'dataset_source_rows': {
            dataset: len(dataset_rows)
            for dataset, dataset_rows in sorted(by_dataset.items())
        },
        'sampled_train_rows': len(selected),
        'source_train_rows': len(candidates),
    }


def dataset_weight_map(
    selected_rows: list[dict[str, Any]],
    *,
    exponent: float,
    weight_min: float,
    weight_max: float,
) -> dict[str, float]:
    counts = Counter(str(row['dataset']) for row in selected_rows)
    if not counts:
        return {}
    mean_count = sum(counts.values()) / len(counts)
    weights = {}
    for dataset, count in counts.items():
        raw = (mean_count / max(count, 1)) ** exponent
        weights[dataset] = min(weight_max, max(weight_min, raw))
    return weights


def base_row_weight(row: dict[str, Any], args: argparse.Namespace) -> float:
    category = row_category(row)
    if category == 'top100_positive':
        return args.top100_positive_weight
    if category == 'boundary_positive':
        return args.under_ranked_positive_weight
    if category == 'tail_positive':
        return args.tail_positive_weight
    if category == 'top100_negative':
        return args.top100_negative_weight
    if category == 'boundary_negative':
        return args.boundary_negative_weight
    return args.tail_negative_weight


def train_m643_ranker(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    features: tuple[str, ...],
) -> tuple[M641TreeRanker, dict[str, Any]]:
    rng = np.random.default_rng(args.random_seed)
    train_rows, stats = sample_dataset_balanced_rows(
        rows,
        max_train_rows=args.max_train_rows,
        rng=rng,
    )
    labels = np.asarray(
        [1 if int(row.get('label') or 0) > 0 else 0 for row in train_rows],
        dtype=np.int64,
    )
    if len(set(labels.tolist())) < 2:
        raise ValueError('train rows must include positive and negative labels')

    dataset_weights = dataset_weight_map(
        train_rows,
        exponent=args.dataset_balance_exponent,
        weight_min=args.dataset_weight_min,
        weight_max=args.dataset_weight_max,
    )
    weights = np.asarray([
        base_row_weight(row, args) * dataset_weights[str(row['dataset'])]
        for row in train_rows
    ], dtype=np.float64)
    matrix = np.asarray(
        [feature_vector(row, features=features) for row in train_rows],
        dtype=np.float64,
    )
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
    category_counts = Counter(row_category(row) for row in train_rows)
    stats.update({
        'category_counts': dict(sorted(category_counts.items())),
        'dataset_weight_map': dict(sorted(dataset_weights.items())),
        'feature_count': len(features),
        'label_negative_rows': int((labels == 0).sum()),
        'label_positive_rows': int((labels == 1).sum()),
        'max_iter': args.max_iter,
        'model_n_iter': int(getattr(classifier, 'n_iter_', args.max_iter)),
        'sample_weight_sum': float(weights.sum()),
    })
    return M641TreeRanker(classifier=classifier, features=features), stats


def classify_m643(audit: dict[str, Any]) -> str:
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
    model: M641TreeRanker,
    training_stats: dict[str, Any],
) -> None:
    payload = {
        'feature_set': args.feature_set,
        'features': list(model.features),
        'model_blend_alpha': best['model_blend_alpha'],
        'model_type': 'm643_displacement_aware_hist_gradient_boosting',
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
    audit = payload['dominance_audit']
    counts = best['candidate']['promotion_counts']
    deltas = best['deltas']
    lines = [
        '# M643 / P1.3 Displacement-Aware Boundary Ranker',
        '',
        f"Status: `{payload['promotion_status']}`",
        '',
        '## Goal',
        '',
        (
            'M643 keeps the M641 nonlinear scorer but adds dataset-balanced '
            'sampling/weights and stronger top100-positive protection.  The '
            'goal is to reduce displacement and dominance while preserving the '
            'M641 Recall@100 gain.'
        ),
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
            f"| `P1.3-a010+M643` | {candidate['ndcg_at_10']:.6f} | "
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
        lines.append(
            '- M643 passes the offline promotion and dominance gates; the next '
            'step is native DB/plugin replay.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_passed':
        lines.append(
            '- M643 improves over M629 and passes dominance, but still misses '
            'the +0.005 Recall@100 promotion gate.'
        )
    elif payload['promotion_status'] == 'capacity_breakthrough_dominance_limited':
        lines.append(
            '- M643 preserves a capacity breakthrough but still fails '
            'dominance or per-dataset regression checks.'
        )
    else:
        lines.append(
            '- M643 does not beat the M629 reference; this scorer objective '
            'should stop rather than expand.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started = time.monotonic()
    args.output_root.mkdir(parents=True, exist_ok=True)
    output_json = (
        args.output_json
        or args.output_root / 'm643_displacement_aware_replay.json'
    )
    output_md = (
        args.output_md
        or args.output_root / 'm643_displacement_aware_replay.md'
    )
    model_json = (
        args.model_json
        or args.output_root / 'm643_displacement_aware_model.json'
    )

    rows = load_rows(args.input_jsonl)
    features = features_for_set(args.feature_set)
    model, training_stats = train_m643_ranker(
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
    provisional_payload = {'best_result': best}
    audit = analyze_run(
        'm643',
        output_json,
        provisional_payload,
        args,
    )
    promotion_status = classify_m643(audit)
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
        'schema': 'm643_displacement_aware_boundary_ranker_v1',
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
