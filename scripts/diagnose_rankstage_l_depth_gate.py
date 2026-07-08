#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import (
    METRIC_KEYS,
    paired_bootstrap,
    read_jsonl,
    sort_with_scores,
    summarize_metric_rows,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Diagnose runtime-visible gates for depth100 vs local20 RankStage-L rerank.'
    )
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--candidate-scores', type=Path, required=True)
    parser.add_argument('--depth-per-query', type=Path, required=True)
    parser.add_argument('--fallback-per-query', type=Path, required=True)
    parser.add_argument('--baseline-per-query', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--rerank-depth', type=int, default=100)
    parser.add_argument('--fallback-label', default='local20')
    parser.add_argument(
        '--fixed-gate',
        action='append',
        default=[],
        help='Evaluate a fixed runtime-visible gate, for example max_promoted_original_rank>=78.',
    )
    parser.add_argument('--min-coverage', type=float, default=0.02)
    parser.add_argument('--bootstrap-samples', type=int, default=1000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    return parser.parse_args()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get('surface') or ''), str(row.get('query_id') or '')


def load_csv_by_key(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return {key(row): row for row in csv.DictReader(handle)}


def load_score_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    return {key(row): row for row in read_jsonl(path)}


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == '':
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def safe_mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def safe_stdev(values: Sequence[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def numeric_head(values: Any, depth: int) -> list[float]:
    if not isinstance(values, list):
        return []
    output: list[float] = []
    for value in values[:depth]:
        try:
            output.append(float(value))
        except (TypeError, ValueError):
            output.append(0.0)
    return output


def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return float(ordered[index])


def thresholds(values: Sequence[float]) -> list[float]:
    qs = (0.01, 0.02, 0.05, 0.10, 0.20, 0.25, 0.33, 0.50, 0.67, 0.75, 0.80, 0.90, 0.95, 0.98, 0.99)
    return sorted({quantile(values, q) for q in qs})


def parse_fixed_gate(spec: str) -> tuple[str, str, float]:
    for op in ('>=', '<='):
        if op in spec:
            feature, threshold = spec.split(op, 1)
            feature = feature.strip()
            threshold = threshold.strip()
            if not feature or not threshold:
                break
            return feature, op, float(threshold)
    raise ValueError(f'Invalid fixed gate {spec!r}; expected FEATURE>=VALUE or FEATURE<=VALUE.')


def metric_subset(source: dict[str, Any], *, label: str) -> dict[str, Any]:
    row = {
        'surface': str(source.get('surface') or ''),
        'query_id': str(source.get('query_id') or ''),
        'label': label,
        'split': str(source.get('split') or ''),
        'dataset': str(source.get('dataset') or ''),
        'source_family': str(source.get('source_family') or ''),
        'baseline_cohort': str(source.get('baseline_cohort') or ''),
        'first_positive_rank': source.get('first_positive_rank'),
        'baseline_first_positive_rank': source.get('baseline_first_positive_rank'),
        'candidate_depth': safe_int(source.get('candidate_depth')),
    }
    for metric in METRIC_KEYS:
        row[metric] = safe_float(source.get(metric))
    return row


def sort_order(scores: Sequence[float], depth: int) -> list[int]:
    indexes = list(range(min(depth, len(scores))))
    indexes.sort(key=lambda index: (-scores[index], index))
    return indexes


def build_feature_row(
    *,
    surface: str,
    source_row: dict[str, Any],
    score_row: dict[str, Any],
    baseline: dict[str, Any],
    fallback: dict[str, Any],
    depth: dict[str, Any],
    rerank_depth: int,
) -> dict[str, Any]:
    docs = [str(value) for value in source_row.get('candidate_doc_ids') or []]
    labels = [float(value) for value in source_row.get('labels') or []]
    scores = [float(value) for value in score_row.get('scores') or []][:rerank_depth]
    order = sort_order(scores, rerank_depth)
    top20_original_ranks = [index + 1 for index in order[:20]]
    promoted = [rank for rank in top20_original_ranks if rank > 20]
    promoted_21_50 = [rank for rank in promoted if rank <= 50]
    promoted_51_100 = [rank for rank in promoted if rank > 50]
    original_top20_retained = 20 - len(promoted)
    rank_by_original = {index: rank + 1 for rank, index in enumerate(order)}
    score_sorted = [scores[index] for index in order] if scores else []
    dense = numeric_head(source_row.get('dense_scores'), rerank_depth)
    bm25 = numeric_head(source_row.get('bm25_scores'), rerank_depth)

    score_by_doc = dict(zip([str(value) for value in score_row.get('candidate_doc_ids') or []], score_row.get('scores') or []))
    aligned_scores = [float(score_by_doc.get(doc_id, -1.0e6)) for doc_id in docs[:rerank_depth]]
    _reranked_docs, reranked_labels, _reranked_scores = sort_with_scores(
        docs,
        labels,
        aligned_scores + [0.0] * max(0, len(docs) - len(aligned_scores)),
        rerank_depth=rerank_depth,
    )
    top20_labels = reranked_labels[:20]

    output: dict[str, Any] = {
        'surface': surface,
        'query_id': str(source_row.get('query_id') or ''),
        'split': str(depth.get('split') or fallback.get('split') or baseline.get('split') or ''),
        'dataset': str(depth.get('dataset') or fallback.get('dataset') or baseline.get('dataset') or ''),
        'source_family': str(depth.get('source_family') or ''),
        'baseline_cohort': str(baseline.get('baseline_cohort') or ''),
        'baseline_hit@20': safe_float(baseline.get('hit@20')),
        'fallback_delta_ndcg@20': safe_float(fallback.get('delta_ndcg@20')),
        'depth_delta_ndcg@20': safe_float(depth.get('delta_ndcg@20')),
        'extra_delta_ndcg@20_vs_fallback': safe_float(depth.get('delta_ndcg@20')) - safe_float(fallback.get('delta_ndcg@20')),
        'fallback_delta_hit@20': safe_float(fallback.get('delta_hit@20')),
        'depth_delta_hit@20': safe_float(depth.get('delta_hit@20')),
        'depth_lost_hit@20': int(safe_float(baseline.get('hit@20')) > safe_float(depth.get('hit@20'))),
        'fallback_lost_hit@20': int(safe_float(baseline.get('hit@20')) > safe_float(fallback.get('hit@20'))),
        'depth_win_loss_ndcg@20': str(depth.get('win_loss_ndcg@20') or ''),
        'score_top1_original_rank': top20_original_ranks[0] if top20_original_ranks else 0,
        'score_top3_min_original_rank': min(top20_original_ranks[:3]) if top20_original_ranks else 0,
        'score_top5_original_rank_mean': safe_mean([float(value) for value in top20_original_ranks[:5]]),
        'promoted_to_top20_count': len(promoted),
        'promoted_21_50_count': len(promoted_21_50),
        'promoted_51_100_count': len(promoted_51_100),
        'promoted_to_top10_count': sum(1 for rank in top20_original_ranks[:10] if rank > 20),
        'max_promoted_original_rank': max(promoted) if promoted else 0,
        'original_top20_retained_count': original_top20_retained,
        'b800_rank1_rerank_rank': rank_by_original.get(0, rerank_depth + 1),
        'b800_rank20_rerank_rank': rank_by_original.get(19, rerank_depth + 1),
        'score_margin_1_2': score_sorted[0] - score_sorted[1] if len(score_sorted) >= 2 else 0.0,
        'score_margin_1_20': score_sorted[0] - score_sorted[19] if len(score_sorted) >= 20 else 0.0,
        'score_margin_20_21': score_sorted[19] - score_sorted[20] if len(score_sorted) >= 21 else 0.0,
        'score_mean_top20': safe_mean(score_sorted[:20]),
        'score_mean_21_100': safe_mean(score_sorted[20:100]),
        'score_std_top100': safe_stdev(scores),
        'score_range_top100': max(scores) - min(scores) if scores else 0.0,
        'reranked_top20_positive_visible_in_eval': sum(1 for value in top20_labels if float(value) > 0.0),
    }
    if dense:
        sorted_dense = sorted(dense, reverse=True)
        output.update({
            'dense_mean_top20': safe_mean(dense[:20]),
            'dense_mean_top100': safe_mean(dense),
            'dense_max_top100': max(dense),
            'dense_margin_1_2': sorted_dense[0] - sorted_dense[1] if len(sorted_dense) >= 2 else 0.0,
        })
    if bm25:
        sorted_bm25 = sorted(bm25, reverse=True)
        output.update({
            'bm25_mean_top20': safe_mean(bm25[:20]),
            'bm25_mean_top100': safe_mean(bm25),
            'bm25_max_top100': max(bm25),
            'bm25_zero_frac_top100': sum(1 for value in bm25 if value == 0.0) / len(bm25),
            'bm25_margin_1_2': sorted_bm25[0] - sorted_bm25[1] if len(sorted_bm25) >= 2 else 0.0,
        })
    return output


def load_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    score_rows = load_score_rows(args.candidate_scores)
    depth_rows = load_csv_by_key(args.depth_per_query)
    fallback_rows = load_csv_by_key(args.fallback_per_query)
    baseline_rows = load_csv_by_key(args.baseline_per_query)
    input_keys = set(score_rows) | set(depth_rows) | set(fallback_rows) | set(baseline_rows)

    features: list[dict[str, Any]] = []
    baseline_metrics: list[dict[str, Any]] = []
    fallback_metrics: list[dict[str, Any]] = []
    depth_metrics: list[dict[str, Any]] = []
    coverage = Counter()
    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        for source_row in read_jsonl(Path(surface_info['candidate_rows'])):
            query_id = str(source_row.get('query_id') or '')
            row_key = (surface, query_id)
            if row_key not in input_keys:
                coverage['out_of_scope_manifest_rows'] += 1
                continue
            if row_key not in score_rows or row_key not in depth_rows or row_key not in fallback_rows or row_key not in baseline_rows:
                coverage['missing_join_rows'] += 1
                continue
            baseline = metric_subset(baseline_rows[row_key], label='b800_rrf')
            fallback = metric_subset(fallback_rows[row_key], label=args.fallback_label)
            depth = metric_subset(depth_rows[row_key], label=args.label)
            features.append(build_feature_row(
                surface=surface,
                source_row=source_row,
                score_row=score_rows[row_key],
                baseline=baseline_rows[row_key],
                fallback=fallback_rows[row_key],
                depth=depth_rows[row_key],
                rerank_depth=args.rerank_depth,
            ))
            baseline_metrics.append(baseline)
            fallback_metrics.append(fallback)
            depth_metrics.append(depth)
            coverage['joined_rows'] += 1
    coverage['score_rows'] = len(score_rows)
    coverage['depth_rows'] = len(depth_rows)
    coverage['fallback_rows'] = len(fallback_rows)
    coverage['baseline_rows'] = len(baseline_rows)
    return features, baseline_metrics, fallback_metrics, depth_metrics, dict(coverage)


def combine_metrics(
    feature_rows: Sequence[dict[str, Any]],
    baseline_rows: Sequence[dict[str, Any]],
    fallback_rows: Sequence[dict[str, Any]],
    depth_rows: Sequence[dict[str, Any]],
    *,
    selected_mask: Sequence[bool],
    label: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    candidate_rows: list[dict[str, Any]] = []
    selected_features: list[dict[str, Any]] = []
    for use_depth, feature, fallback, depth in zip(selected_mask, feature_rows, fallback_rows, depth_rows):
        row = dict(depth if use_depth else fallback)
        row['label'] = label
        row['gate_action'] = 'depth100' if use_depth else 'fallback'
        candidate_rows.append(row)
        if use_depth:
            selected_features.append(feature)
    base_summary = summarize_metric_rows(baseline_rows)
    candidate_summary = summarize_metric_rows(candidate_rows)
    counts = Counter(str(row.get('gate_action')) for row in candidate_rows)
    selected_counts = Counter(str(row.get('depth_win_loss_ndcg@20')) for row in selected_features)
    return {
        'label': label,
        'queries': len(candidate_rows),
        'selected_queries': counts.get('depth100', 0),
        'coverage': counts.get('depth100', 0) / len(candidate_rows) if candidate_rows else 0.0,
        'fallback_queries': counts.get('fallback', 0),
        'metrics': candidate_summary,
        'baseline_metrics': base_summary,
        'deltas': {metric: candidate_summary[metric] - base_summary[metric] for metric in METRIC_KEYS},
        'bootstrap': (
            paired_bootstrap(
                baseline_rows,
                candidate_rows,
                metrics=METRIC_KEYS,
                samples=bootstrap_samples,
                seed=bootstrap_seed,
            )
            if bootstrap_samples > 0
            else {}
        ),
        'lost_hit@20': sum(
            1 for base, candidate in zip(baseline_rows, candidate_rows)
            if float(base['hit@20']) > float(candidate['hit@20'])
        ),
        'lost_hit@50': sum(
            1 for base, candidate in zip(baseline_rows, candidate_rows)
            if float(base['hit@50']) > float(candidate['hit@50'])
        ),
        'lost_hit@100': sum(
            1 for base, candidate in zip(baseline_rows, candidate_rows)
            if float(base['hit@100']) > float(candidate['hit@100'])
        ),
        'selected_depth_lost_hit@20': sum(int(row.get('depth_lost_hit@20') or 0) for row in selected_features),
        'selected_win': selected_counts.get('win', 0),
        'selected_loss': selected_counts.get('loss', 0),
        'selected_tie': selected_counts.get('tie', 0),
    }


def gate_result(
    feature_rows: Sequence[dict[str, Any]],
    baseline_rows: Sequence[dict[str, Any]],
    fallback_rows: Sequence[dict[str, Any]],
    depth_rows: Sequence[dict[str, Any]],
    *,
    feature: str,
    op: str,
    threshold: float,
    args: argparse.Namespace,
    bootstrap_samples: int = 0,
) -> dict[str, Any]:
    mask: list[bool] = []
    for row in feature_rows:
        value = row.get(feature)
        keep = isinstance(value, (int, float)) and math.isfinite(float(value)) and (
            float(value) >= threshold if op == '>=' else float(value) <= threshold
        )
        mask.append(bool(keep))
    result = combine_metrics(
        feature_rows,
        baseline_rows,
        fallback_rows,
        depth_rows,
        selected_mask=mask,
        label=f'{feature}{op}{threshold:.6g}',
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    result.update({'feature': feature, 'op': op, 'threshold': threshold})
    return result


def sweep_gates(
    feature_rows: Sequence[dict[str, Any]],
    baseline_rows: Sequence[dict[str, Any]],
    fallback_rows: Sequence[dict[str, Any]],
    depth_rows: Sequence[dict[str, Any]],
    *,
    features: Sequence[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for feature in features:
        values = [
            float(row[feature]) for row in feature_rows
            if isinstance(row.get(feature), (int, float)) and math.isfinite(float(row[feature]))
        ]
        if len(set(values)) < 2:
            continue
        for threshold in thresholds(values):
            for op in ('>=', '<='):
                result = gate_result(
                    feature_rows,
                    baseline_rows,
                    fallback_rows,
                    depth_rows,
                    feature=feature,
                    op=op,
                    threshold=threshold,
                    args=args,
                )
                if result['coverage'] >= args.min_coverage:
                    results.append(result)
    results.sort(
        key=lambda row: (
            int(row['lost_hit@20']),
            -float(row['deltas']['ndcg@20']),
            -float(row['deltas']['hit@20']),
            -float(row['coverage']),
        )
    )
    return results


def compact_result(row: dict[str, Any]) -> dict[str, Any]:
    boot = row.get('bootstrap', {}).get('ndcg@20', {})
    return {
        'label': row.get('label'),
        'fixed_gate': row.get('fixed_gate'),
        'feature': row.get('feature'),
        'op': row.get('op'),
        'threshold': row.get('threshold'),
        'queries': row.get('queries'),
        'coverage': row.get('coverage'),
        'selected_queries': row.get('selected_queries'),
        'fallback_queries': row.get('fallback_queries'),
        'delta_ndcg@20': row.get('deltas', {}).get('ndcg@20'),
        'delta_ndcg@20_ci95_low': boot.get('ci95_low'),
        'delta_ndcg@20_ci95_high': boot.get('ci95_high'),
        'delta_ndcg@10': row.get('deltas', {}).get('ndcg@10'),
        'delta_mrr@20': row.get('deltas', {}).get('mrr@20'),
        'delta_hit@20': row.get('deltas', {}).get('hit@20'),
        'lost_hit@20': row.get('lost_hit@20'),
        'lost_hit@50': row.get('lost_hit@50'),
        'lost_hit@100': row.get('lost_hit@100'),
        'selected_depth_lost_hit@20': row.get('selected_depth_lost_hit@20'),
        'selected_win': row.get('selected_win'),
        'selected_loss': row.get('selected_loss'),
        'selected_tie': row.get('selected_tie'),
    }


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---:' if column != columns[0] else '---' for column in columns) + ' |',
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, '')
            values.append(f'{value:.6f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L P12 Depth Gate Diagnostics: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- queries: `{summary['coverage']['joined_rows']}`",
        f"- candidate_scores: `{summary['inputs']['candidate_scores']}`",
        '',
        '## Baselines',
        '',
        *render_table(summary['baselines'], [
            'label',
            'queries',
            'coverage',
            'delta_ndcg@20',
            'delta_hit@20',
            'lost_hit@20',
        ]),
        '',
    ]
    if summary.get('fixed_gates'):
        lines.extend([
            '## Fixed Gates',
            '',
            *render_table(summary['fixed_gates'], [
                'fixed_gate',
                'coverage',
                'delta_ndcg@20',
                'delta_ndcg@20_ci95_low',
                'delta_ndcg@20_ci95_high',
                'delta_hit@20',
                'lost_hit@20',
                'selected_queries',
                'selected_loss',
            ]),
            '',
        ])
    lines.extend([
        '## Best Gates With No Lost Hit@20',
        '',
        *render_table(summary['best_no_lost_hit@20'][:12], [
            'feature',
            'op',
            'threshold',
            'coverage',
            'delta_ndcg@20',
            'delta_hit@20',
            'lost_hit@20',
            'selected_queries',
            'selected_loss',
        ]),
        '',
        '## Best Gates Overall',
        '',
        *render_table(summary['best_gates'][:12], [
            'feature',
            'op',
            'threshold',
            'coverage',
            'delta_ndcg@20',
            'delta_hit@20',
            'lost_hit@20',
            'selected_queries',
            'selected_loss',
        ]),
        '',
        '## Oracle Upper Bound',
        '',
        *render_table([summary['oracle_no_lost_hit@20']], [
            'label',
            'coverage',
            'delta_ndcg@20',
            'delta_hit@20',
            'lost_hit@20',
        ]),
        '',
        '## Coverage',
        '',
        '```json',
        json.dumps(summary['coverage'], indent=2, sort_keys=True),
        '```',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    feature_rows, baseline_rows, fallback_rows, depth_rows, coverage = load_rows(args)
    feature_names = [
        name for name in [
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
        ]
        if any(isinstance(row.get(name), (int, float)) for row in feature_rows)
    ]
    fallback_result = combine_metrics(
        feature_rows,
        baseline_rows,
        fallback_rows,
        depth_rows,
        selected_mask=[False] * len(feature_rows),
        label=args.fallback_label,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    depth_result = combine_metrics(
        feature_rows,
        baseline_rows,
        fallback_rows,
        depth_rows,
        selected_mask=[True] * len(feature_rows),
        label=args.label,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    oracle_mask = [
        bool(
            int(row.get('depth_lost_hit@20') or 0) == 0
            and float(row.get('extra_delta_ndcg@20_vs_fallback') or 0.0) > 0.0
        )
        for row in feature_rows
    ]
    oracle_result = combine_metrics(
        feature_rows,
        baseline_rows,
        fallback_rows,
        depth_rows,
        selected_mask=oracle_mask,
        label='oracle_depth100_if_no_lost_and_above_fallback',
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    gate_rows = sweep_gates(
        feature_rows,
        baseline_rows,
        fallback_rows,
        depth_rows,
        features=feature_names,
        args=args,
    )
    no_lost = [row for row in gate_rows if int(row.get('lost_hit@20') or 0) == 0]
    fixed_gate_rows: list[dict[str, Any]] = []
    for spec in args.fixed_gate:
        try:
            feature, op, threshold = parse_fixed_gate(spec)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if feature not in feature_names:
            raise SystemExit(f'Fixed gate feature {feature!r} is not available. Available features: {", ".join(feature_names)}')
        result = gate_result(
            feature_rows,
            baseline_rows,
            fallback_rows,
            depth_rows,
            feature=feature,
            op=op,
            threshold=threshold,
            args=args,
            bootstrap_samples=args.bootstrap_samples,
        )
        result['fixed_gate'] = f'{feature}{op}{threshold:g}'
        fixed_gate_rows.append(result)
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'fallback_label': args.fallback_label,
        'inputs': {
            'manifest': str(args.manifest),
            'candidate_scores': str(args.candidate_scores),
            'depth_per_query': str(args.depth_per_query),
            'fallback_per_query': str(args.fallback_per_query),
            'baseline_per_query': str(args.baseline_per_query),
        },
        'coverage': coverage,
        'feature_names': feature_names,
        'baselines': [compact_result(fallback_result), compact_result(depth_result)],
        'oracle_no_lost_hit@20': compact_result(oracle_result),
        'fixed_gates': [compact_result(row) for row in fixed_gate_rows],
        'best_gates': [compact_result(row) for row in gate_rows[:50]],
        'best_no_lost_hit@20': [compact_result(row) for row in no_lost[:50]],
        'outputs': {
            'summary': str(args.output_root / f'{args.label}_depth_gate_summary.json'),
            'report': str(args.output_root / f'{args.label}_depth_gate_report.md'),
            'feature_rows': str(args.output_root / f'{args.label}_depth_gate_features.csv'),
            'fixed_gates': str(args.output_root / f'{args.label}_depth_gate_fixed.csv'),
            'gate_sweep': str(args.output_root / f'{args.label}_depth_gate_sweep.csv'),
        },
    }
    write_csv(Path(summary['outputs']['feature_rows']), feature_rows)
    write_csv(Path(summary['outputs']['fixed_gates']), [compact_result(row) for row in fixed_gate_rows])
    write_csv(Path(summary['outputs']['gate_sweep']), [compact_result(row) for row in gate_rows])
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
