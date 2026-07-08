#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from rankstage_l_common import write_csv, write_json


TARGET_FRACTIONS = {
    'guard_depth_loses_top20': 0.20,
    'guard_depth_loses_top50_only': 0.10,
    'accepted_gate_hit20_promotion': 0.20,
    'accepted_gate_ndcg20_win': 0.20,
    'blocked_headroom_hit20_promotion': 0.10,
    'blocked_headroom_ndcg20_win': 0.10,
    'depth_worse_than_local20': 0.05,
    'neutral_control': 0.05,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build RankStage-L depth100/local20 training distribution slices.'
    )
    parser.add_argument('--validation-query-audit', type=Path, required=True)
    parser.add_argument('--test-query-audit', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument(
        '--accepted-gate',
        default='dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4',
        help='Runtime-visible accepted gate expression used to annotate selected/headroom slices.',
    )
    return parser.parse_args()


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


def read_rows(path: Path, split: str) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row['split'] = row.get('split') or split
    return rows


def strip_outer_parens(text: str) -> str:
    text = text.strip()
    while text.startswith('(') and text.endswith(')'):
        level = 0
        valid = True
        for index, char in enumerate(text):
            if char == '(':
                level += 1
            elif char == ')':
                level -= 1
                if level == 0 and index != len(text) - 1:
                    valid = False
                    break
            if level < 0:
                valid = False
                break
        if not valid or level != 0:
            break
        text = text[1:-1].strip()
    return text


def split_boolean(text: str, operator: str) -> list[str] | None:
    pattern = re.compile(rf'\s+{operator}\s+', re.IGNORECASE)
    parts: list[str] = []
    level = 0
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == '(':
            level += 1
            index += 1
            continue
        if char == ')':
            level -= 1
            index += 1
            continue
        if level == 0:
            match = pattern.match(text, index)
            if match is not None:
                parts.append(text[start:index].strip())
                start = match.end()
                index = match.end()
                continue
        index += 1
    if not parts:
        return None
    parts.append(text[start:].strip())
    return parts


def parse_gate(text: str) -> dict[str, Any]:
    text = strip_outer_parens(text)
    for operator in ('OR', 'AND'):
        parts = split_boolean(text, operator)
        if parts is not None:
            return {
                'type': operator.lower(),
                'expression': text,
                'children': [parse_gate(part) for part in parts],
            }
    for op in ('>=', '<='):
        if op in text:
            feature, threshold = text.split(op, 1)
            return {
                'type': 'condition',
                'expression': text,
                'feature': feature.strip(),
                'op': op,
                'threshold': float(threshold.strip()),
            }
    raise ValueError(f'invalid gate expression: {text}')


def eval_gate(row: dict[str, Any], gate: dict[str, Any]) -> bool:
    gate_type = gate['type']
    if gate_type == 'and':
        return all(eval_gate(row, child) for child in gate['children'])
    if gate_type == 'or':
        return any(eval_gate(row, child) for child in gate['children'])
    value = safe_float(row.get(gate['feature']), default=float('nan'))
    threshold = float(gate['threshold'])
    return value >= threshold if gate['op'] == '>=' else value <= threshold


def classify(row: dict[str, Any], *, gate_passed: bool) -> str:
    depth_lost20 = safe_int(row.get('depth_lost_hit@20')) > 0
    depth_lost50 = safe_int(row.get('depth_lost_hit@50')) > 0
    extra_ndcg20 = safe_float(row.get('depth_extra_vs_fallback_ndcg@20'))
    extra_hit20 = safe_float(row.get('depth_extra_vs_fallback_hit@20'))
    if depth_lost20:
        return 'guard_depth_loses_top20'
    if depth_lost50:
        return 'guard_depth_loses_top50_only'
    if gate_passed and extra_hit20 > 1.0e-12:
        return 'accepted_gate_hit20_promotion'
    if gate_passed and extra_ndcg20 > 1.0e-12:
        return 'accepted_gate_ndcg20_win'
    if not gate_passed and extra_hit20 > 1.0e-12:
        return 'blocked_headroom_hit20_promotion'
    if not gate_passed and extra_ndcg20 > 1.0e-12:
        return 'blocked_headroom_ndcg20_win'
    if extra_ndcg20 < -1.0e-12:
        return 'depth_worse_than_local20'
    return 'neutral_control'


def slice_row(row: dict[str, Any], *, gate_passed: bool, primary_slice: str) -> dict[str, Any]:
    fields = [
        'split',
        'surface',
        'query_id',
        'dataset',
        'source_family',
        'baseline_cohort',
        'baseline_first_positive_rank',
        'fallback_first_positive_rank',
        'depth_first_positive_rank',
        'promoted_51_100_count',
        'max_promoted_original_rank',
        'dense_mean_top20',
        'score_top5_original_rank_mean',
        'depth_extra_vs_fallback_ndcg@20',
        'depth_extra_vs_fallback_hit@20',
        'depth_lost_hit@20',
        'depth_lost_hit@50',
        'depth_win_loss_ndcg@20',
    ]
    output = {field: row.get(field, '') for field in fields}
    output['accepted_gate_passed'] = int(gate_passed)
    output['primary_slice'] = primary_slice
    return output


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'queries': 0}
    return {
        'queries': len(rows),
        'accepted_gate_passed': sum(safe_int(row.get('accepted_gate_passed')) for row in rows),
        'depth_lost_hit@20': sum(safe_int(row.get('depth_lost_hit@20')) for row in rows),
        'depth_lost_hit@50': sum(safe_int(row.get('depth_lost_hit@50')) for row in rows),
        'mean_depth_extra_vs_fallback_ndcg@20': sum(
            safe_float(row.get('depth_extra_vs_fallback_ndcg@20')) for row in rows
        ) / len(rows),
        'mean_depth_extra_vs_fallback_hit@20': sum(
            safe_float(row.get('depth_extra_vs_fallback_hit@20')) for row in rows
        ) / len(rows),
    }


def grouped(rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(field) or '') for field in fields)].append(row)
    output = []
    for key, group_rows in groups.items():
        item = {field: value for field, value in zip(fields, key)}
        item.update(summarize(group_rows))
        output.append(item)
    output.sort(key=lambda row: tuple(str(row.get(field) or '') for field in fields))
    return output


def build_sampling_plan(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    total = len(rows)
    counts = defaultdict(int)
    for row in rows:
        counts[str(row.get('primary_slice') or '')] += 1
    output = []
    for name, target_fraction in TARGET_FRACTIONS.items():
        count = counts.get(name, 0)
        observed_fraction = count / total if total else 0.0
        multiplier = None if observed_fraction == 0.0 else target_fraction / observed_fraction
        output.append({
            'primary_slice': name,
            'observed_queries': count,
            'observed_fraction': observed_fraction,
            'target_fraction': target_fraction,
            'sampling_multiplier': multiplier,
            'needs_replacement': bool(multiplier is None or multiplier > 1.0),
        })
    return output


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6f}'
    if value is None:
        return ''
    return str(value)


def render_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[str]:
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join('---' if index == 0 else '---:' for index, _ in enumerate(columns)) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(row.get(column, '')) for column in columns) + ' |')
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RankStage-L P15 Depth Training Slices: {summary['label']}",
        '',
        f"- generated_at: `{summary['generated_at']}`",
        f"- accepted_gate: `{summary['accepted_gate']}`",
        '- scope: validation/test audit evidence only; do not train on these query ids.',
        '',
        '## Slice Counts',
        '',
        *render_table(summary['by_slice'], [
            'primary_slice',
            'queries',
            'accepted_gate_passed',
            'depth_lost_hit@20',
            'depth_lost_hit@50',
            'mean_depth_extra_vs_fallback_ndcg@20',
            'mean_depth_extra_vs_fallback_hit@20',
        ]),
        '',
        '## Sampling Plan',
        '',
        *render_table(summary['sampling_plan'], [
            'primary_slice',
            'observed_queries',
            'observed_fraction',
            'target_fraction',
            'sampling_multiplier',
            'needs_replacement',
        ]),
        '',
        '## By Split',
        '',
        *render_table(summary['by_split_slice'], [
            'split',
            'primary_slice',
            'queries',
            'accepted_gate_passed',
            'depth_lost_hit@20',
            'depth_lost_hit@50',
            'mean_depth_extra_vs_fallback_ndcg@20',
        ]),
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    gate = parse_gate(args.accepted_gate)
    source_rows = read_rows(args.validation_query_audit, 'validation')
    source_rows.extend(read_rows(args.test_query_audit, 'test'))
    rows = []
    for row in source_rows:
        gate_passed = eval_gate(row, gate)
        primary_slice = classify(row, gate_passed=gate_passed)
        rows.append(slice_row(row, gate_passed=gate_passed, primary_slice=primary_slice))

    summary = {
        'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'label': args.label,
        'accepted_gate': args.accepted_gate,
        'inputs': {
            'validation_query_audit': str(args.validation_query_audit),
            'test_query_audit': str(args.test_query_audit),
        },
        'overall': summarize(rows),
        'by_slice': grouped(rows, ['primary_slice']),
        'by_split_slice': grouped(rows, ['split', 'primary_slice']),
        'by_dataset_slice': grouped(rows, ['dataset', 'primary_slice']),
        'sampling_plan': build_sampling_plan(rows),
        'outputs': {
            'summary': str(args.output_root / f'{args.label}_training_slices_summary.json'),
            'report': str(args.output_root / f'{args.label}_training_slices_report.md'),
            'query_slices': str(args.output_root / f'{args.label}_query_slices.csv'),
            'by_dataset_slice': str(args.output_root / f'{args.label}_by_dataset_slice.csv'),
        },
    }
    write_csv(Path(summary['outputs']['query_slices']), rows)
    write_csv(Path(summary['outputs']['by_dataset_slice']), summary['by_dataset_slice'])
    write_json(Path(summary['outputs']['summary']), summary)
    Path(summary['outputs']['report']).write_text(render_markdown(summary), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
