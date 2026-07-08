#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import METRIC_KEYS, read_jsonl, write_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit RankStage-L depth100 gated package distribution and contribution.'
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    for split in ('validation', 'test'):
        parser.add_argument(f'--{split}-features', type=Path, required=True)
        parser.add_argument(f'--{split}-package-per-query', type=Path, required=True)
        parser.add_argument(f'--{split}-fallback-per-query', type=Path, required=True)
        parser.add_argument(f'--{split}-depth-per-query', type=Path, required=True)
        parser.add_argument(f'--{split}-baseline-per-query', type=Path, required=True)
        parser.add_argument(f'--{split}-cascade-rows', type=Path, required=True)
    return parser.parse_args()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get('surface') or ''), str(row.get('query_id') or '')


def safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_csv_by_key(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return {key(row): row for row in csv.DictReader(handle)}


def read_actions(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(path):
        cascade = row.get('rankstage_l_cascade') or {}
        gate = cascade.get('gate') or {}
        output[key(row)] = {
            'action': str(cascade.get('action') or 'unknown'),
            'gate_value': gate.get('value'),
            'gate_passed': gate.get('passed'),
            'gate_expression': gate.get('expression'),
        }
    return output


def merged_rows(args: argparse.Namespace, split: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    features = read_csv_by_key(getattr(args, f'{split}_features'))
    package = read_csv_by_key(getattr(args, f'{split}_package_per_query'))
    fallback = read_csv_by_key(getattr(args, f'{split}_fallback_per_query'))
    depth = read_csv_by_key(getattr(args, f'{split}_depth_per_query'))
    baseline = read_csv_by_key(getattr(args, f'{split}_baseline_per_query'))
    actions = read_actions(getattr(args, f'{split}_cascade_rows'))
    all_keys = sorted(set(package) | set(fallback) | set(depth) | set(baseline) | set(actions))
    rows: list[dict[str, Any]] = []
    coverage = Counter()
    for row_key in all_keys:
        if not all(row_key in source for source in (package, fallback, depth, baseline, actions)):
            coverage['missing_join_rows'] += 1
            continue
        feat = features.get(row_key, {})
        base = baseline[row_key]
        pkg = package[row_key]
        local = fallback[row_key]
        deep = depth[row_key]
        action = actions[row_key]
        row = {
            'split': split,
            'surface': row_key[0],
            'query_id': row_key[1],
            'dataset': str(pkg.get('dataset') or feat.get('dataset') or ''),
            'source_family': str(pkg.get('source_family') or feat.get('source_family') or ''),
            'baseline_cohort': str(pkg.get('baseline_cohort') or feat.get('baseline_cohort') or ''),
            'action': action['action'],
            'gate_value': action.get('gate_value'),
            'gate_passed': action.get('gate_passed'),
            'gate_expression': action.get('gate_expression'),
            'baseline_first_positive_rank': pkg.get('baseline_first_positive_rank'),
            'package_first_positive_rank': pkg.get('first_positive_rank'),
            'fallback_first_positive_rank': local.get('first_positive_rank'),
            'depth_first_positive_rank': deep.get('first_positive_rank'),
            'package_win_loss_ndcg@20': pkg.get('win_loss_ndcg@20'),
            'fallback_win_loss_ndcg@20': local.get('win_loss_ndcg@20'),
            'depth_win_loss_ndcg@20': deep.get('win_loss_ndcg@20'),
            'package_lost_hit@20': int(safe_float(base.get('hit@20')) > safe_float(pkg.get('hit@20'))),
            'fallback_lost_hit@20': int(safe_float(base.get('hit@20')) > safe_float(local.get('hit@20'))),
            'depth_lost_hit@20': int(safe_float(base.get('hit@20')) > safe_float(deep.get('hit@20'))),
            'package_lost_hit@50': int(safe_float(base.get('hit@50')) > safe_float(pkg.get('hit@50'))),
            'depth_lost_hit@50': int(safe_float(base.get('hit@50')) > safe_float(deep.get('hit@50'))),
            'promoted_51_100_count': safe_float(feat.get('promoted_51_100_count')),
            'max_promoted_original_rank': safe_float(feat.get('max_promoted_original_rank')),
            'dense_mean_top20': safe_float(feat.get('dense_mean_top20')),
            'score_top5_original_rank_mean': safe_float(feat.get('score_top5_original_rank_mean')),
        }
        for metric in METRIC_KEYS:
            row[f'baseline_{metric}'] = safe_float(base.get(metric))
            row[f'package_{metric}'] = safe_float(pkg.get(metric))
            row[f'fallback_{metric}'] = safe_float(local.get(metric))
            row[f'depth_{metric}'] = safe_float(deep.get(metric))
            row[f'package_delta_{metric}'] = safe_float(pkg.get(metric)) - safe_float(base.get(metric))
            row[f'fallback_delta_{metric}'] = safe_float(local.get(metric)) - safe_float(base.get(metric))
            row[f'depth_delta_{metric}'] = safe_float(deep.get(metric)) - safe_float(base.get(metric))
            row[f'package_extra_vs_fallback_{metric}'] = safe_float(pkg.get(metric)) - safe_float(local.get(metric))
            row[f'depth_extra_vs_fallback_{metric}'] = safe_float(deep.get(metric)) - safe_float(local.get(metric))
        rows.append(row)
        coverage['joined_rows'] += 1
    coverage.update({
        'features_rows': len(features),
        'package_rows': len(package),
        'fallback_rows': len(fallback),
        'depth_rows': len(depth),
        'baseline_rows': len(baseline),
        'action_rows': len(actions),
    })
    return rows, dict(coverage)


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'queries': 0}
    out: dict[str, Any] = {
        'queries': len(rows),
        'package_lost_hit@20': sum(int(row['package_lost_hit@20']) for row in rows),
        'depth_lost_hit@20': sum(int(row['depth_lost_hit@20']) for row in rows),
        'fallback_lost_hit@20': sum(int(row['fallback_lost_hit@20']) for row in rows),
        'package_lost_hit@50': sum(int(row['package_lost_hit@50']) for row in rows),
        'depth_lost_hit@50': sum(int(row['depth_lost_hit@50']) for row in rows),
        'package_win': sum(1 for row in rows if row.get('package_win_loss_ndcg@20') == 'win'),
        'package_loss': sum(1 for row in rows if row.get('package_win_loss_ndcg@20') == 'loss'),
        'package_tie': sum(1 for row in rows if row.get('package_win_loss_ndcg@20') == 'tie'),
    }
    for metric in ('ndcg@20', 'ndcg@10', 'mrr@20', 'hit@20', 'hit@50', 'hit@100'):
        for prefix in ('package_delta', 'fallback_delta', 'depth_delta', 'package_extra_vs_fallback', 'depth_extra_vs_fallback'):
            key_name = f'{prefix}_{metric}'
            out[key_name] = sum(float(row[key_name]) for row in rows) / len(rows)
        out[f'package_contribution_sum_{metric}'] = sum(float(row[f'package_delta_{metric}']) for row in rows)
        out[f'package_extra_sum_vs_fallback_{metric}'] = sum(float(row[f'package_extra_vs_fallback_{metric}']) for row in rows)
    return out


def group_rows(rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(field) or '') for field in fields)].append(row)
    output = []
    for group_key, group in groups.items():
        item = {field: value for field, value in zip(fields, group_key)}
        item.update(summarize(group))
        output.append(item)
    output.sort(
        key=lambda row: (
            str(row.get(fields[0] if fields else '')),
            -float(row.get('package_extra_sum_vs_fallback_ndcg@20', 0.0)),
            -int(row.get('queries', 0)),
        )
    )
    return output


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str], limit: int = 20) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---:' if column not in columns[:2] else '---' for column in columns) + ' |',
    ]
    for row in rows[:limit]:
        values = []
        for column in columns:
            value = row.get(column, '')
            values.append(f'{value:.6f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L P13 Depth Gate Package Audit: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        '',
        '## Overall',
        '',
        *render_table(summary['overall'], [
            'split',
            'queries',
            'package_delta_ndcg@20',
            'fallback_delta_ndcg@20',
            'depth_delta_ndcg@20',
            'package_extra_vs_fallback_ndcg@20',
            'package_delta_hit@20',
            'package_lost_hit@20',
        ]),
        '',
        '## By Action',
        '',
        *render_table(summary['by_action'], [
            'split',
            'action',
            'queries',
            'package_delta_ndcg@20',
            'package_extra_vs_fallback_ndcg@20',
            'package_delta_hit@20',
            'package_lost_hit@20',
        ], limit=50),
        '',
        '## Top Dataset Contributions',
        '',
        *render_table(summary['by_dataset'][:30], [
            'split',
            'dataset',
            'queries',
            'package_delta_ndcg@20',
            'package_extra_sum_vs_fallback_ndcg@20',
            'package_delta_hit@20',
            'package_lost_hit@20',
        ], limit=30),
        '',
        '## Cohorts',
        '',
        *render_table(summary['by_cohort'], [
            'split',
            'baseline_cohort',
            'queries',
            'package_delta_ndcg@20',
            'package_extra_vs_fallback_ndcg@20',
            'package_delta_hit@20',
            'package_lost_hit@20',
        ], limit=80),
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    for split in ('validation', 'test'):
        rows, split_coverage = merged_rows(args, split)
        coverage[split] = split_coverage
        all_rows.extend(rows)
        write_csv(args.output_root / f'{args.label}_{split}_query_audit.csv', rows)

    overall = []
    for split in ('validation', 'test'):
        split_rows = [row for row in all_rows if row['split'] == split]
        item = {'split': split}
        item.update(summarize(split_rows))
        overall.append(item)

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'coverage': coverage,
        'overall': overall,
        'by_action': group_rows(all_rows, ['split', 'action']),
        'by_surface': group_rows(all_rows, ['split', 'surface']),
        'by_dataset': group_rows(all_rows, ['split', 'dataset']),
        'by_action_dataset': group_rows(all_rows, ['split', 'action', 'dataset']),
        'by_cohort': group_rows(all_rows, ['split', 'baseline_cohort']),
        'outputs': {
            'summary': str(args.output_root / f'{args.label}_audit_summary.json'),
            'report': str(args.output_root / f'{args.label}_audit_report.md'),
            'validation_query_audit': str(args.output_root / f'{args.label}_validation_query_audit.csv'),
            'test_query_audit': str(args.output_root / f'{args.label}_test_query_audit.csv'),
        },
    }
    write_csv(args.output_root / f'{args.label}_by_action.csv', summary['by_action'])
    write_csv(args.output_root / f'{args.label}_by_surface.csv', summary['by_surface'])
    write_csv(args.output_root / f'{args.label}_by_dataset.csv', summary['by_dataset'])
    write_csv(args.output_root / f'{args.label}_by_action_dataset.csv', summary['by_action_dataset'])
    write_csv(args.output_root / f'{args.label}_by_cohort.csv', summary['by_cohort'])
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
