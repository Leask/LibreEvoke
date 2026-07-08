#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import METRIC_KEYS, paired_bootstrap, summarize_metric_rows, write_csv, write_json


RUNTIME_FEATURES = (
    'score_top1_original_rank',
    'score_top3_min_original_rank',
    'score_top5_original_rank_mean',
    'promoted_to_top20_count',
    'promoted_21_50_count',
    'promoted_51_100_count',
    'promoted_to_top10_count',
    'max_promoted_original_rank',
    'original_top20_retained_count',
    'b800_rank1_rerank_rank',
    'b800_rank20_rerank_rank',
    'score_margin_1_2',
    'score_margin_1_20',
    'score_margin_20_21',
    'score_mean_top20',
    'score_mean_21_100',
    'score_std_top100',
    'score_range_top100',
    'dense_mean_top20',
    'dense_mean_top100',
    'dense_max_top100',
    'dense_margin_1_2',
    'bm25_mean_top20',
    'bm25_mean_top100',
    'bm25_max_top100',
    'bm25_zero_frac_top100',
    'bm25_margin_1_2',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Search validation-only runtime-visible combo gates for depth100 vs local20.'
    )
    parser.add_argument('--validation-features', type=Path, required=True)
    parser.add_argument('--validation-depth-per-query', type=Path, required=True)
    parser.add_argument('--validation-fallback-per-query', type=Path, required=True)
    parser.add_argument('--validation-baseline-per-query', type=Path, required=True)
    parser.add_argument('--test-features', type=Path, required=True)
    parser.add_argument('--test-depth-per-query', type=Path, required=True)
    parser.add_argument('--test-fallback-per-query', type=Path, required=True)
    parser.add_argument('--test-baseline-per-query', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--min-coverage', type=float, default=0.02)
    parser.add_argument('--max-single-candidates', type=int, default=80)
    parser.add_argument('--top-k', type=int, default=30)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--fixed-gate', action='append', default=[])
    return parser.parse_args()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get('surface') or ''), str(row.get('query_id') or '')


def read_csv_by_key(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return {key(row): row for row in csv.DictReader(handle)}


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return float(ordered[index])


def thresholds(values: Sequence[float]) -> list[float]:
    qs = (0.01, 0.02, 0.05, 0.10, 0.20, 0.25, 0.33, 0.50, 0.67, 0.75, 0.80, 0.90, 0.95, 0.98, 0.99)
    return sorted({quantile(values, q) for q in qs if values})


def parse_condition(spec: str) -> dict[str, Any]:
    for op in ('>=', '<='):
        if op in spec:
            feature, threshold = spec.split(op, 1)
            return {
                'type': 'single',
                'feature': feature.strip(),
                'op': op,
                'threshold': float(threshold.strip()),
                'label': f'{feature.strip()}{op}{float(threshold.strip()):g}',
            }
    raise ValueError(f'Invalid condition: {spec}')


def condition_label(condition: dict[str, Any]) -> str:
    if condition['type'] == 'single':
        return condition['label']
    return f"({condition_label(condition['left'])}) {condition['type'].upper()} ({condition_label(condition['right'])})"


def load_bundle(features_path: Path, depth_path: Path, fallback_path: Path, baseline_path: Path) -> list[dict[str, Any]]:
    features = read_csv_by_key(features_path)
    depth = read_csv_by_key(depth_path)
    fallback = read_csv_by_key(fallback_path)
    baseline = read_csv_by_key(baseline_path)
    rows: list[dict[str, Any]] = []
    for row_key in sorted(set(features) & set(depth) & set(fallback) & set(baseline)):
        row = dict(features[row_key])
        row['_key'] = row_key
        row['_depth'] = metric_subset(depth[row_key], label='depth100')
        row['_fallback'] = metric_subset(fallback[row_key], label='local20')
        row['_baseline'] = metric_subset(baseline[row_key], label='b800')
        rows.append(row)
    return rows


def metric_subset(row: dict[str, Any], *, label: str) -> dict[str, Any]:
    output = {
        'surface': str(row.get('surface') or ''),
        'query_id': str(row.get('query_id') or ''),
        'label': label,
    }
    for metric in METRIC_KEYS:
        output[metric] = safe_float(row.get(metric))
    return output


def eval_condition(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    if condition['type'] == 'and':
        return eval_condition(row, condition['left']) and eval_condition(row, condition['right'])
    if condition['type'] == 'or':
        return eval_condition(row, condition['left']) or eval_condition(row, condition['right'])
    value = safe_float(row.get(condition['feature']), default=float('nan'))
    if not math.isfinite(value):
        return False
    threshold = float(condition['threshold'])
    return value >= threshold if condition['op'] == '>=' else value <= threshold


def combine_metrics(
    rows: Sequence[dict[str, Any]],
    condition: dict[str, Any],
    *,
    bootstrap_samples: int = 0,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    candidate_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for row in rows:
        use_depth = eval_condition(row, condition)
        candidate = row['_depth'] if use_depth else row['_fallback']
        candidate_rows.append(candidate)
        baseline_rows.append(row['_baseline'])
        if use_depth:
            selected_rows.append(row)
    candidate_summary = summarize_metric_rows(candidate_rows)
    baseline_summary = summarize_metric_rows(baseline_rows)
    deltas = {metric: candidate_summary[metric] - baseline_summary[metric] for metric in METRIC_KEYS}
    selected_counts = Counter(str(row.get('depth_win_loss_ndcg@20')) for row in selected_rows)
    result = {
        'label': condition_label(condition),
        'condition': condition,
        'queries': len(rows),
        'selected_queries': len(selected_rows),
        'fallback_queries': len(rows) - len(selected_rows),
        'coverage': len(selected_rows) / len(rows) if rows else 0.0,
        'metrics': candidate_summary,
        'baseline_metrics': baseline_summary,
        'deltas': deltas,
        'lost_hit@20': sum(
            1 for base, candidate in zip(baseline_rows, candidate_rows)
            if float(base['hit@20']) > float(candidate['hit@20'])
        ),
        'lost_hit@50': sum(
            1 for base, candidate in zip(baseline_rows, candidate_rows)
            if float(base['hit@50']) > float(candidate['hit@50'])
        ),
        'selected_depth_lost_hit@20': sum(int(row.get('depth_lost_hit@20') or 0) for row in selected_rows),
        'selected_win': selected_counts.get('win', 0),
        'selected_loss': selected_counts.get('loss', 0),
        'selected_tie': selected_counts.get('tie', 0),
    }
    if bootstrap_samples > 0:
        result['bootstrap'] = paired_bootstrap(
            baseline_rows,
            candidate_rows,
            metrics=METRIC_KEYS,
            samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
    else:
        result['bootstrap'] = {}
    return result


def compact(row: dict[str, Any], *, split: str) -> dict[str, Any]:
    boot = row.get('bootstrap', {}).get('ndcg@20', {})
    return {
        'split': split,
        'label': row.get('label'),
        'queries': row.get('queries'),
        'selected_queries': row.get('selected_queries'),
        'fallback_queries': row.get('fallback_queries'),
        'coverage': row.get('coverage'),
        'delta_ndcg@20': row.get('deltas', {}).get('ndcg@20'),
        'delta_ndcg@20_ci95_low': boot.get('ci95_low'),
        'delta_ndcg@20_ci95_high': boot.get('ci95_high'),
        'delta_ndcg@10': row.get('deltas', {}).get('ndcg@10'),
        'delta_mrr@20': row.get('deltas', {}).get('mrr@20'),
        'delta_hit@20': row.get('deltas', {}).get('hit@20'),
        'lost_hit@20': row.get('lost_hit@20'),
        'lost_hit@50': row.get('lost_hit@50'),
        'selected_depth_lost_hit@20': row.get('selected_depth_lost_hit@20'),
        'selected_win': row.get('selected_win'),
        'selected_loss': row.get('selected_loss'),
        'selected_tie': row.get('selected_tie'),
    }


def generate_single_conditions(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    for feature in RUNTIME_FEATURES:
        values = [
            safe_float(row.get(feature), default=float('nan'))
            for row in rows
        ]
        values = [value for value in values if math.isfinite(value)]
        if len(set(values)) < 2:
            continue
        for threshold in thresholds(values):
            for op in ('>=', '<='):
                conditions.append({
                    'type': 'single',
                    'feature': feature,
                    'op': op,
                    'threshold': threshold,
                    'label': f'{feature}{op}{threshold:g}',
                })
    return conditions


def dedupe_results(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    output = []
    for result in results:
        label = result['label']
        if label in seen:
            continue
        seen.add(label)
        output.append(result)
    return output


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str], limit: int = 20) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---:' if column != columns[0] else '---' for column in columns) + ' |',
    ]
    for row in rows[:limit]:
        values = []
        for column in columns:
            value = row.get(column, '')
            values.append(f'{value:.6f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    columns = [
        'label',
        'coverage',
        'delta_ndcg@20',
        'delta_ndcg@20_ci95_low',
        'delta_ndcg@20_ci95_high',
        'delta_hit@20',
        'lost_hit@20',
        'selected_queries',
        'selected_loss',
    ]
    lines = [
        f"# RankStage-L P14 Depth Gate Combo Search: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        '- validation selects candidates; test only evaluates fixed validation winners.',
        '',
        '## Validation Winners',
        '',
        *render_table(summary['validation_winners'], columns, limit=30),
        '',
        '## Fixed Test Evaluation',
        '',
        *render_table(summary['test_fixed_results'], columns, limit=30),
        '',
        '## Fixed Reference Gates',
        '',
        *render_table(summary['fixed_reference_results'], columns, limit=20),
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    validation_rows = load_bundle(
        args.validation_features,
        args.validation_depth_per_query,
        args.validation_fallback_per_query,
        args.validation_baseline_per_query,
    )
    test_rows = load_bundle(
        args.test_features,
        args.test_depth_per_query,
        args.test_fallback_per_query,
        args.test_baseline_per_query,
    )
    fallback_condition = {'type': 'single', 'feature': 'score_top1_original_rank', 'op': '>=', 'threshold': float('inf'), 'label': 'always_fallback_local20'}
    depth_condition = {'type': 'single', 'feature': 'score_top1_original_rank', 'op': '>=', 'threshold': -float('inf'), 'label': 'always_depth100'}
    fixed_conditions = [parse_condition(spec) for spec in args.fixed_gate]
    fixed_conditions.extend([fallback_condition, depth_condition])

    single_results = []
    for condition in generate_single_conditions(validation_rows):
        result = combine_metrics(validation_rows, condition)
        if result['coverage'] >= args.min_coverage:
            single_results.append(result)
    single_results.sort(
        key=lambda row: (
            int(row['lost_hit@20']),
            -float(row['deltas']['ndcg@20']),
            -float(row['deltas']['hit@20']),
            -float(row['coverage']),
        )
    )
    single_candidates = [
        row for row in single_results
        if int(row['lost_hit@20']) == 0 and row['coverage'] >= args.min_coverage
    ][: args.max_single_candidates]

    combo_results = []
    conditions = [row['condition'] for row in single_candidates]
    for index, left in enumerate(conditions):
        for right in conditions[index + 1 :]:
            for mode in ('and', 'or'):
                condition = {'type': mode, 'left': left, 'right': right}
                result = combine_metrics(validation_rows, condition)
                if result['coverage'] >= args.min_coverage:
                    combo_results.append(result)

    candidate_results = dedupe_results(single_candidates + combo_results)
    candidate_results = [
        row for row in candidate_results
        if int(row['lost_hit@20']) == 0 and row['coverage'] >= args.min_coverage
    ]
    candidate_results.sort(
        key=lambda row: (
            -float(row['deltas']['ndcg@20']),
            -float(row['deltas']['hit@20']),
            -float(row['coverage']),
        )
    )
    validation_winners_full = [
        combine_metrics(
            validation_rows,
            row['condition'],
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        for row in candidate_results[: args.top_k]
    ]
    test_results_full = [
        combine_metrics(
            test_rows,
            row['condition'],
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        for row in candidate_results[: args.top_k]
    ]

    fixed_validation = [
        combine_metrics(
            validation_rows,
            condition,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        for condition in fixed_conditions
    ]
    fixed_test = [
        combine_metrics(
            test_rows,
            condition,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        for condition in fixed_conditions
    ]
    fixed_reference = [
        {
            **compact(val, split='validation'),
            'test_delta_ndcg@20': compact(test, split='test')['delta_ndcg@20'],
            'test_delta_hit@20': compact(test, split='test')['delta_hit@20'],
            'test_lost_hit@20': compact(test, split='test')['lost_hit@20'],
        }
        for val, test in zip(fixed_validation, fixed_test)
    ]

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'inputs': {
            'validation_features': str(args.validation_features),
            'test_features': str(args.test_features),
        },
        'query_counts': {
            'validation': len(validation_rows),
            'test': len(test_rows),
        },
        'validation_winners': [compact(row, split='validation') for row in validation_winners_full],
        'test_fixed_results': [compact(row, split='test') for row in test_results_full],
        'fixed_reference_results': fixed_reference,
        'single_candidate_count': len(single_candidates),
        'combo_candidate_count': len(combo_results),
        'outputs': {
            'summary': str(args.output_root / f'{args.label}_combo_gate_summary.json'),
            'report': str(args.output_root / f'{args.label}_combo_gate_report.md'),
            'validation_winners_csv': str(args.output_root / f'{args.label}_validation_winners.csv'),
            'test_fixed_csv': str(args.output_root / f'{args.label}_test_fixed.csv'),
        },
    }
    write_csv(Path(summary['outputs']['validation_winners_csv']), summary['validation_winners'])
    write_csv(Path(summary['outputs']['test_fixed_csv']), summary['test_fixed_results'])
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
