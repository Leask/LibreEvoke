#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize RankStage-L2 OOD closure and no-harm monitors.',
    )
    parser.add_argument(
        '--input',
        action='append',
        required=True,
        help='Input per-query JSONL as label=/path/to/per_query_deltas.jsonl.',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--major-family-min-rows', type=int, default=20)
    return parser.parse_args()


def parse_input(value: str) -> tuple[str, Path]:
    if '=' not in value:
        raise ValueError(f'--input must be label=path, got: {value}')
    label, path = value.split('=', 1)
    label = label.strip()
    if not label:
        raise ValueError(f'empty input label in: {value}')
    return label, Path(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return float(statistics.fmean(items)) if items else 0.0


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def safe_rank(value: Any) -> int | None:
    if value is None:
        return None
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return None
    return rank if rank > 0 else None


def teacher_delta(row: dict[str, Any], metric: str = 'ndcg@20') -> float:
    return safe_float(row.get(f'teacher_{metric}')) - safe_float(row.get(f'm6e_{metric}'))


def head_delta(row: dict[str, Any], metric: str = 'ndcg@20') -> float:
    return safe_float(row.get(f'delta_{metric}'))


def teacher_action(row: dict[str, Any]) -> str:
    base_rank = safe_rank(row.get('m6e_first_positive_rank'))
    teacher_rank = safe_rank(row.get('teacher_first_positive_rank'))
    delta = teacher_delta(row)
    if base_rank == 1 and teacher_rank == 1:
        return 'base_teacher_rank1_agree_noop'
    if delta >= 0.01:
        return 'teacher_helpful_move'
    if delta <= -0.01:
        return 'teacher_harmful_move'
    return 'teacher_ambiguous_small_delta'


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [head_delta(row) for row in rows]
    teacher_deltas = [teacher_delta(row) for row in rows]
    positive = sum(1 for value in deltas if value > 1.0e-12)
    negative = sum(1 for value in deltas if value < -1.0e-12)
    zero = len(rows) - positive - negative
    teacher_mean = mean(teacher_deltas)
    head_mean = mean(deltas)
    return {
        'rows': len(rows),
        'positive_rows': positive,
        'negative_rows': negative,
        'zero_rows': zero,
        'mean_delta_ndcg@20': head_mean,
        'mean_delta_ndcg@10': mean(head_delta(row, 'ndcg@10') for row in rows),
        'mean_delta_mrr@20': mean(head_delta(row, 'mrr@20') for row in rows),
        'mean_teacher_delta_ndcg@20': teacher_mean,
        'teacher_capture_rate_ndcg@20': (
            head_mean / teacher_mean if abs(teacher_mean) > 1.0e-12 else 0.0
        ),
    }


def noharm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    monitor = [
        row
        for row in rows
        if safe_rank(row.get('m6e_first_positive_rank')) == 1
        and safe_rank(row.get('teacher_first_positive_rank')) == 1
    ]
    demoted = [
        row
        for row in monitor
        if safe_rank(row.get('head_first_positive_rank')) != 1
    ]
    large_loss = [row for row in monitor if head_delta(row) <= -0.05]
    return {
        **summarize_rows(monitor),
        'monitor_definition': 'm6e_first_positive_rank == 1 and teacher_first_positive_rank == 1',
        'rank1_demotion_rows': len(demoted),
        'rank1_demotion_rate': len(demoted) / len(monitor) if monitor else 0.0,
        'large_loss_rows': len(large_loss),
        'large_loss_rate': len(large_loss) / len(monitor) if monitor else 0.0,
    }


def grouped_summary(
    rows: list[dict[str, Any]],
    key: str,
    *,
    min_rows: int = 1,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(str(row.get(key) or 'unknown'), []).append(row)
    output: list[dict[str, Any]] = []
    for value, group_rows in buckets.items():
        if len(group_rows) < int(min_rows):
            continue
        payload = summarize_rows(group_rows)
        payload[key] = value
        output.append(payload)
    output.sort(key=lambda row: (safe_float(row['mean_delta_ndcg@20']), -int(row['rows'])))
    return output


def summarize_input(path: Path, *, major_family_min_rows: int) -> dict[str, Any]:
    rows = read_jsonl(path)
    human_rows = [row for row in rows if row.get('row_category') == 'human_qrel']
    action_rows = []
    for row in rows:
        copied = dict(row)
        copied['teacher_action'] = teacher_action(row)
        action_rows.append(copied)
    return {
        'input_path': str(path),
        'all': summarize_rows(rows),
        'by_bank': grouped_summary(rows, 'bank'),
        'by_row_category': grouped_summary(rows, 'row_category'),
        'by_source_family': grouped_summary(rows, 'source_family'),
        'major_source_family_worst': grouped_summary(
            rows,
            'source_family',
            min_rows=int(major_family_min_rows),
        )[:10],
        'by_teacher_action': grouped_summary(action_rows, 'teacher_action'),
        'human_qrel': summarize_rows(human_rows),
        'noharm_rank1_monitor': noharm_summary(rows),
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:+.6f}' if value < 0.0 or value > 0.0 else '0.000000'
    return str(value)


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(title for title, _ in columns) + ' |',
        '| ' + ' | '.join('---' for _title, _key in columns) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(row.get(key, '')) for _title, key in columns) + ' |')
    return lines


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    rows = []
    for label, summary in payload['inputs'].items():
        all_summary = summary['all']
        noharm = summary['noharm_rank1_monitor']
        human = summary['human_qrel']
        rows.append(
            {
                'label': label,
                'rows': all_summary['rows'],
                'mean_delta_ndcg@20': all_summary['mean_delta_ndcg@20'],
                'teacher_capture_rate_ndcg@20': all_summary['teacher_capture_rate_ndcg@20'],
                'negative_rows': all_summary['negative_rows'],
                'human_delta': human['mean_delta_ndcg@20'],
                'rank1_demotion_rate': noharm['rank1_demotion_rate'],
                'rank1_demotion_rows': noharm['rank1_demotion_rows'],
                'large_loss_rate': noharm['large_loss_rate'],
            },
        )

    lines = [
        f'# {payload["run_name"]}',
        '',
        '## Overall',
        '',
        *markdown_table(
            rows,
            [
                ('label', 'label'),
                ('rows', 'rows'),
                ('mean delta NDCG@20', 'mean_delta_ndcg@20'),
                ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                ('negative rows', 'negative_rows'),
                ('human_qrel delta', 'human_delta'),
                ('rank1 demotion rate', 'rank1_demotion_rate'),
                ('rank1 demotion rows', 'rank1_demotion_rows'),
                ('large loss rate', 'large_loss_rate'),
            ],
        ),
        '',
        '## Worst Major Families',
        '',
    ]
    for label, summary in payload['inputs'].items():
        lines.extend(
            [
                f'### {label}',
                '',
                *markdown_table(
                    summary['major_source_family_worst'],
                    [
                        ('source_family', 'source_family'),
                        ('rows', 'rows'),
                        ('mean delta NDCG@20', 'mean_delta_ndcg@20'),
                        ('negative rows', 'negative_rows'),
                        ('teacher capture', 'teacher_capture_rate_ndcg@20'),
                    ],
                ),
                '',
            ],
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = dict(parse_input(value) for value in args.input)
    payload = {
        'run_name': str(args.run_name),
        'major_family_min_rows': int(args.major_family_min_rows),
        'inputs': {
            label: summarize_input(path, major_family_min_rows=int(args.major_family_min_rows))
            for label, path in inputs.items()
        },
    }
    json_path = args.output_dir / 'rankstage_l2_ood_closure_summary.json'
    md_path = args.output_dir / 'rankstage_l2_ood_closure_summary.md'
    write_json(json_path, payload)
    write_markdown(md_path, payload)
    print(
        json.dumps(
            {
                'json_path': str(json_path),
                'markdown_path': str(md_path),
                'run_name': str(args.run_name),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
