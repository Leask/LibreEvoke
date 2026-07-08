#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from rankstage_l_common import (
    METRIC_KEYS,
    cohort_for_first_positive,
    dataset_from_id,
    first_positive_rank,
    per_query_metrics,
    read_jsonl,
    sort_with_scores,
    split_for_query,
    summarize_metric_rows,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Diagnose runtime-visible OOD gate features for RankStage-L local20 scores.'
    )
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--candidate-scores', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--surface', action='append', default=[])
    parser.add_argument('--split', choices=('all', 'train', 'validation', 'test'), default='all')
    parser.add_argument('--rerank-depth', type=int, default=20)
    parser.add_argument(
        '--dedup-query-id',
        action='store_true',
        help='Keep only the first surface row for each query_id to avoid duplicated surfaces.',
    )
    parser.add_argument('--min-coverage', type=float, default=0.05)
    parser.add_argument('--fit-split', default='train')
    parser.add_argument('--eval-split', action='append', default=['validation', 'test'])
    parser.add_argument(
        '--fixed-gate',
        action='append',
        default=[],
        help='Evaluate a fixed runtime gate, for example dense_margin_1_2>=0.014663.',
    )
    return parser.parse_args()


def load_score_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        surface = str(row.get('surface') or '')
        query_id = str(row.get('query_id') or '')
        if surface and query_id:
            rows[(surface, query_id)] = row
    return rows


def safe_mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def safe_stdev(values: Sequence[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return float(sorted_values[index])


def unique_thresholds(values: Sequence[float]) -> list[float]:
    qs = (0.05, 0.10, 0.20, 0.25, 0.33, 0.50, 0.67, 0.75, 0.80, 0.90, 0.95)
    return sorted({quantile(values, q) for q in qs})


def softmax_stats(scores: Sequence[float]) -> dict[str, float]:
    if not scores:
        return {'softmax_entropy': 0.0, 'softmax_entropy_norm': 0.0, 'softmax_max_prob': 0.0}
    top = max(scores)
    exps = [math.exp(max(-80.0, min(80.0, score - top))) for score in scores]
    total = sum(exps)
    probs = [value / total for value in exps] if total > 0.0 else []
    entropy = -sum(p * math.log(max(p, 1.0e-300)) for p in probs)
    norm = entropy / math.log(len(probs)) if len(probs) > 1 else 0.0
    return {
        'softmax_entropy': entropy,
        'softmax_entropy_norm': norm,
        'softmax_max_prob': max(probs) if probs else 0.0,
    }


def inversion_rate(ranks: Sequence[int]) -> float:
    if len(ranks) < 2:
        return 0.0
    inv = 0
    total = 0
    for i in range(len(ranks)):
        for j in range(i + 1, len(ranks)):
            total += 1
            if ranks[i] > ranks[j]:
                inv += 1
    return inv / total if total else 0.0


def numeric_head(values: Any, depth: int) -> list[float]:
    if not isinstance(values, list):
        return []
    out: list[float] = []
    for value in values[:depth]:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def aligned_score_order(
    row: dict[str, Any],
    score_row: dict[str, Any],
    *,
    rerank_depth: int,
) -> tuple[list[str], list[float], list[float]] | None:
    doc_ids = [str(value) for value in row.get('candidate_doc_ids') or []]
    labels = [float(value) for value in row.get('labels') or []]
    scored_doc_ids = [str(value) for value in score_row.get('candidate_doc_ids') or []]
    scores = [float(value) for value in score_row.get('scores') or []]
    if len(scored_doc_ids) != len(scores) or not scored_doc_ids:
        return None
    score_by_doc = dict(zip(scored_doc_ids, scores))
    depth = min(rerank_depth, len(doc_ids))
    if any(doc_id not in score_by_doc for doc_id in doc_ids[:depth]):
        return None
    aligned = [score_by_doc[doc_id] for doc_id in doc_ids[:depth]]
    aligned.extend([0.0] * max(0, len(doc_ids) - depth))
    return sort_with_scores(doc_ids, labels, aligned, rerank_depth=depth)


def row_features(
    *,
    surface: str,
    row: dict[str, Any],
    score_row: dict[str, Any],
    rerank_depth: int,
) -> dict[str, Any] | None:
    doc_ids = [str(value) for value in row.get('candidate_doc_ids') or []]
    labels = [float(value) for value in row.get('labels') or []]
    depth = min(rerank_depth, len(doc_ids))
    scores = [float(value) for value in score_row.get('scores') or []][:depth]
    if len(scores) < depth or depth <= 0:
        return None
    aligned = aligned_score_order(row, score_row, rerank_depth=rerank_depth)
    if aligned is None:
        return None
    _reranked_docs, reranked_labels, _reranked_scores = aligned

    baseline = per_query_metrics(labels)
    candidate = per_query_metrics(reranked_labels)
    deltas = {key: float(candidate[key]) - float(baseline[key]) for key in METRIC_KEYS}

    sorted_indices = sorted(range(depth), key=lambda index: (-scores[index], index))
    score_ranks = [0] * depth
    for rank, index in enumerate(sorted_indices, start=1):
        score_ranks[index] = rank
    rank_shifts = [abs(score_ranks[index] - (index + 1)) for index in range(depth)]
    sorted_scores = [scores[index] for index in sorted_indices]
    bm25 = numeric_head(row.get('bm25_scores'), depth)
    dense = numeric_head(row.get('dense_scores'), depth)
    top5_original_ranks = [index + 1 for index in sorted_indices[: min(5, depth)]]
    first_rank = first_positive_rank(labels)

    output: dict[str, Any] = {
        'surface': surface,
        'query_id': str(row.get('query_id') or ''),
        'split': split_for_query(str(row.get('query_id') or '')),
        'dataset': dataset_from_id(str(row.get('query_id') or '')),
        'source_family': str(row.get('source_family') or ''),
        'baseline_cohort_label_derived': cohort_for_first_positive(
            int(first_rank) if first_rank is not None else None
        ),
        'baseline_first_positive_rank_label_derived': first_rank,
        'candidate_depth': len(doc_ids),
        'rerank_depth': depth,
        'delta_ndcg@10': deltas['ndcg@10'],
        'delta_ndcg@20': deltas['ndcg@20'],
        'delta_mrr@20': deltas['mrr@20'],
        'delta_hit@20': deltas['hit@20'],
        'win_loss_ndcg@20': (
            'win' if deltas['ndcg@20'] > 1.0e-12 else 'loss' if deltas['ndcg@20'] < -1.0e-12 else 'tie'
        ),
        'top1_original_rank': sorted_indices[0] + 1,
        'top3_min_original_rank': min(index + 1 for index in sorted_indices[: min(3, depth)]),
        'top5_original_rank_mean': safe_mean([float(value) for value in top5_original_ranks]),
        'b800_rank1_rerank_rank': score_ranks[0],
        'score_margin_1_2': sorted_scores[0] - sorted_scores[1] if depth >= 2 else 0.0,
        'score_margin_1_5': sorted_scores[0] - sorted_scores[4] if depth >= 5 else 0.0,
        'score_std_top20': safe_stdev(scores),
        'score_range_top20': max(scores) - min(scores),
        'mean_abs_rank_shift': safe_mean([float(value) for value in rank_shifts]),
        'max_abs_rank_shift': float(max(rank_shifts)),
        'inversion_rate': inversion_rate(score_ranks),
    }
    output.update(softmax_stats(scores))
    if bm25:
        sorted_bm25 = sorted(bm25, reverse=True)
        output.update({
            'bm25_mean_top20': safe_mean(bm25),
            'bm25_max_top20': max(bm25),
            'bm25_zero_frac_top20': sum(1 for value in bm25 if value == 0.0) / len(bm25),
            'bm25_margin_1_2': sorted_bm25[0] - sorted_bm25[1] if len(sorted_bm25) >= 2 else 0.0,
        })
    if dense:
        sorted_dense = sorted(dense, reverse=True)
        output.update({
            'dense_mean_top20': safe_mean(dense),
            'dense_max_top20': max(dense),
            'dense_margin_1_2': sorted_dense[0] - sorted_dense[1] if len(sorted_dense) >= 2 else 0.0,
        })
    return output


def load_feature_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    selected_surfaces = set(args.surface or manifest['surfaces'].keys())
    score_rows = load_score_rows(args.candidate_scores)
    rows: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    coverage = Counter()
    for surface, surface_info in manifest['surfaces'].items():
        if surface not in selected_surfaces:
            continue
        for row in read_jsonl(Path(surface_info['candidate_rows'])):
            query_id = str(row.get('query_id') or '')
            if args.split != 'all' and split_for_query(query_id) != args.split:
                continue
            if args.dedup_query_id and query_id in seen_queries:
                coverage['dedup_query_rows_skipped'] += 1
                continue
            score_row = score_rows.get((surface, query_id))
            if score_row is None:
                coverage['missing_score_rows'] += 1
                continue
            feature_row = row_features(
                surface=surface,
                row=row,
                score_row=score_row,
                rerank_depth=args.rerank_depth,
            )
            if feature_row is None:
                coverage['unaligned_or_invalid_rows'] += 1
                continue
            rows.append(feature_row)
            seen_queries.add(query_id)
            coverage['feature_rows'] += 1
    coverage['score_rows'] = len(score_rows)
    coverage['selected_surfaces'] = len(selected_surfaces)
    coverage['dedup_query_id'] = int(bool(args.dedup_query_id))
    return rows, dict(coverage)


def aggregate_delta(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            'queries': 0,
            'delta_ndcg@20': 0.0,
            'delta_ndcg@10': 0.0,
            'delta_mrr@20': 0.0,
            'win': 0,
            'loss': 0,
            'tie': 0,
        }
    counts = Counter(str(row.get('win_loss_ndcg@20')) for row in rows)
    return {
        'queries': len(rows),
        'delta_ndcg@20': safe_mean([float(row['delta_ndcg@20']) for row in rows]),
        'delta_ndcg@10': safe_mean([float(row['delta_ndcg@10']) for row in rows]),
        'delta_mrr@20': safe_mean([float(row['delta_mrr@20']) for row in rows]),
        'win': counts.get('win', 0),
        'loss': counts.get('loss', 0),
        'tie': counts.get('tie', 0),
    }


def aggregate_by(rows: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or 'unknown')].append(row)
    return {group: aggregate_delta(items) for group, items in sorted(groups.items())}


def gate_result(
    rows: Sequence[dict[str, Any]],
    *,
    feature: str,
    op: str,
    threshold: float,
) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        value = row.get(feature)
        if not isinstance(value, (int, float)):
            continue
        keep = float(value) >= threshold if op == '>=' else float(value) <= threshold
        if keep:
            selected.append(row)
    n = len(rows)
    selected_delta20 = sum(float(row['delta_ndcg@20']) for row in selected)
    selected_delta10 = sum(float(row['delta_ndcg@10']) for row in selected)
    selected_mrr = sum(float(row['delta_mrr@20']) for row in selected)
    selected_counts = Counter(str(row.get('win_loss_ndcg@20')) for row in selected)
    return {
        'feature': feature,
        'op': op,
        'threshold': threshold,
        'queries': n,
        'selected_queries': len(selected),
        'coverage': len(selected) / n if n else 0.0,
        'delta_ndcg@20': selected_delta20 / n if n else 0.0,
        'delta_ndcg@10': selected_delta10 / n if n else 0.0,
        'delta_mrr@20': selected_mrr / n if n else 0.0,
        'selected_mean_delta_ndcg@20': selected_delta20 / len(selected) if selected else 0.0,
        'selected_win': selected_counts.get('win', 0),
        'selected_loss': selected_counts.get('loss', 0),
        'selected_tie': selected_counts.get('tie', 0),
        'selected_loss_rate': selected_counts.get('loss', 0) / len(selected) if selected else 0.0,
    }


def sweep_gates(
    rows: Sequence[dict[str, Any]],
    *,
    features: Sequence[str],
    min_coverage: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for feature in features:
        values = [
            float(row[feature])
            for row in rows
            if isinstance(row.get(feature), (int, float)) and math.isfinite(float(row[feature]))
        ]
        if len(set(values)) < 2:
            continue
        for threshold in unique_thresholds(values):
            for op in ('>=', '<='):
                result = gate_result(rows, feature=feature, op=op, threshold=threshold)
                if result['coverage'] >= min_coverage:
                    results.append(result)
    results.sort(
        key=lambda row: (
            -float(row['delta_ndcg@20']),
            float(row['selected_loss_rate']),
            -float(row['coverage']),
        )
    )
    return results


def evaluate_gate_on_splits(
    rows: Sequence[dict[str, Any]],
    gate: dict[str, Any],
    splits: Sequence[str],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for split in splits:
        subset = [row for row in rows if split == 'all' or row.get('split') == split]
        output[split] = gate_result(
            subset,
            feature=str(gate['feature']),
            op=str(gate['op']),
            threshold=float(gate['threshold']),
        )
    return output


def parse_fixed_gate(text: str) -> dict[str, Any]:
    for op in ('>=', '<='):
        if op in text:
            feature, threshold = text.split(op, 1)
            feature = feature.strip()
            if not feature:
                raise ValueError(f'missing feature in fixed gate: {text}')
            return {
                'feature': feature,
                'op': op,
                'threshold': float(threshold.strip()),
            }
    raise ValueError(f'fixed gate must contain >= or <=: {text}')


def feature_bin_summary(
    rows: Sequence[dict[str, Any]],
    features: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for feature in features:
        values = [
            float(row[feature])
            for row in rows
            if isinstance(row.get(feature), (int, float)) and math.isfinite(float(row[feature]))
        ]
        if len(set(values)) < 2:
            continue
        cuts = [quantile(values, q) for q in (0.0, 0.25, 0.50, 0.75, 1.0)]
        bins: list[dict[str, Any]] = []
        for index in range(4):
            low = cuts[index]
            high = cuts[index + 1]
            if index == 3:
                items = [
                    row for row in rows
                    if isinstance(row.get(feature), (int, float))
                    and low <= float(row[feature]) <= high
                ]
            else:
                items = [
                    row for row in rows
                    if isinstance(row.get(feature), (int, float))
                    and low <= float(row[feature]) < high
                ]
            record = {'bin': index + 1, 'low': low, 'high': high, **aggregate_delta(items)}
            bins.append(record)
        output[feature] = bins
    return output


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---:' if column != columns[0] else '---' for column in columns) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(row.get(column, '')) for column in columns) + ' |')
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L OOD Gate Diagnostics: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- queries: `{summary['overall']['queries']}`",
        f"- dedup_query_id: `{summary['coverage'].get('dedup_query_id')}`",
        f"- candidate_scores: `{summary['candidate_scores']}`",
        '',
        '## Overall',
        '',
        *render_table([summary['overall']], [
            'queries',
            'delta_ndcg@20',
            'delta_ndcg@10',
            'delta_mrr@20',
            'win',
            'loss',
            'tie',
        ]),
        '',
        '## Best Single-Feature Gates',
        '',
        'These gates are diagnostic and label-tuned on this sample; they are not deployment policy.',
        '',
        *render_table(summary['top_gates'][:12], [
            'feature',
            'op',
            'threshold',
            'coverage',
            'delta_ndcg@20',
            'selected_mean_delta_ndcg@20',
            'selected_loss',
            'selected_win',
        ]),
        '',
        '## Fixed Gates',
        '',
    ]
    if summary.get('fixed_gates'):
        for item in summary['fixed_gates']:
            gate = item['gate']
            lines.extend([
                f"### {gate['feature']} {gate['op']} {fmt(gate['threshold'])}",
                '',
                *render_table(
                    [
                        {'split': split, **result}
                        for split, result in item.get('by_split', {}).items()
                    ],
                    [
                        'split',
                        'queries',
                        'coverage',
                        'delta_ndcg@20',
                        'selected_mean_delta_ndcg@20',
                        'selected_loss',
                        'selected_win',
                    ],
                ),
                '',
            ])
    else:
        lines.extend(['No fixed gates supplied.', ''])
    lines.extend([
        '## Best-on-Train Gates Evaluated by Split',
        '',
    ])
    for item in summary.get('best_on_fit_split', [])[:8]:
        gate = item['gate']
        lines.extend([
            f"### {gate['feature']} {gate['op']} {fmt(gate['threshold'])}",
            '',
            *render_table(
                [
                    {'split': split, **result}
                    for split, result in item.get('by_split', {}).items()
                ],
                [
                    'split',
                    'queries',
                    'coverage',
                    'delta_ndcg@20',
                    'selected_mean_delta_ndcg@20',
                    'selected_loss',
                    'selected_win',
                ],
            ),
            '',
        ])
    lines.extend([
        '## By Dataset',
        '',
        *render_table(
            [{'dataset': key, **value} for key, value in summary['by_dataset'].items()],
            ['dataset', 'queries', 'delta_ndcg@20', 'delta_ndcg@10', 'delta_mrr@20', 'win', 'loss'],
        ),
        '',
        '## By Label-Derived Cohort',
        '',
        'This section is diagnostic only; these fields are not runtime-safe gate inputs.',
        '',
        *render_table(
            [{'cohort': key, **value} for key, value in summary['by_label_cohort'].items()],
            ['cohort', 'queries', 'delta_ndcg@20', 'delta_ndcg@10', 'delta_mrr@20', 'win', 'loss'],
        ),
        '',
        '## Coverage',
        '',
        '```json',
        json.dumps(summary['coverage'], ensure_ascii=False, indent=2, sort_keys=True),
        '```',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows, coverage = load_feature_rows(args)
    feature_names = [
        'top1_original_rank',
        'top3_min_original_rank',
        'top5_original_rank_mean',
        'b800_rank1_rerank_rank',
        'score_margin_1_2',
        'score_margin_1_5',
        'score_std_top20',
        'score_range_top20',
        'softmax_entropy_norm',
        'softmax_max_prob',
        'mean_abs_rank_shift',
        'max_abs_rank_shift',
        'inversion_rate',
        'bm25_mean_top20',
        'bm25_max_top20',
        'bm25_zero_frac_top20',
        'bm25_margin_1_2',
        'dense_mean_top20',
        'dense_max_top20',
        'dense_margin_1_2',
    ]
    feature_names = [
        name for name in feature_names
        if any(isinstance(row.get(name), (int, float)) for row in rows)
    ]
    all_gates = sweep_gates(rows, features=feature_names, min_coverage=args.min_coverage)
    fit_rows = [row for row in rows if row.get('split') == args.fit_split]
    fit_gates = sweep_gates(fit_rows, features=feature_names, min_coverage=args.min_coverage)
    split_order = ['all', args.fit_split, *args.eval_split]
    best_on_fit_split = [
        {
            'gate': gate,
            'by_split': evaluate_gate_on_splits(rows, gate, split_order),
        }
        for gate in fit_gates[:12]
    ]
    fixed_gates = [
        {
            'gate': gate,
            'by_split': evaluate_gate_on_splits(rows, gate, split_order),
        }
        for gate in (parse_fixed_gate(text) for text in args.fixed_gate)
    ]
    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'manifest': str(args.manifest),
        'candidate_scores': str(args.candidate_scores),
        'split': args.split,
        'surfaces': args.surface,
        'rerank_depth': args.rerank_depth,
        'runtime_safe_feature_note': (
            'Score/rank/BM25/dense features are runtime-visible after local20 scoring. '
            'dataset and label-derived cohort are diagnostics, not final gate policy.'
        ),
        'coverage': coverage,
        'overall': aggregate_delta(rows),
        'by_split': aggregate_by(rows, 'split'),
        'by_surface': aggregate_by(rows, 'surface'),
        'by_dataset': aggregate_by(rows, 'dataset'),
        'by_label_cohort': aggregate_by(rows, 'baseline_cohort_label_derived'),
        'feature_bins': feature_bin_summary(rows, feature_names),
        'top_gates': all_gates[:50],
        'best_on_fit_split': best_on_fit_split,
        'fixed_gates': fixed_gates,
    }
    write_json(args.output_root / f'{args.label}_summary.json', summary)
    write_csv(args.output_root / f'{args.label}_per_query_features.csv', rows)
    write_csv(args.output_root / f'{args.label}_gate_sweep.csv', all_gates)
    (args.output_root / f'{args.label}_report.md').write_text(
        render_markdown(summary) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
