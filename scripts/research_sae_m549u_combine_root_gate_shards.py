#!/usr/bin/env python3
"""Combine M549U root-gate shard JSON files.

The full raw-text root gate can run as non-overlapping task shards across
Spark nodes.  This helper validates that shard outputs share the same M549U
root contract, contain no duplicated tasks, and exactly cover the requested
task set before recomputing the macro metrics from per-task rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_TASKS = (
    'ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,'
    'ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,'
    'HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3'
)

COMMON_ARGUMENT_KEYS = (
    'active_dims',
    'max_chars',
    'max_seq_length',
    'model_name',
    'sample_docs',
    'sample_queries',
    'sample_seed_mode',
    'shared_root',
    'top_k_values',
)

OPTIONAL_COMMON_ARGUMENT_KEYS = (
    'model_revision',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Validate and combine M549U root-gate shard JSON files.',
    )
    parser.add_argument(
        'shards',
        nargs='+',
        type=Path,
        help='Input root-gate partial or final JSON files.',
    )
    parser.add_argument(
        '--expected-tasks',
        default=DEFAULT_TASKS,
        help='Comma-separated tasks required in the combined output.',
    )
    parser.add_argument(
        '--output-json',
        type=Path,
        required=True,
        help='Combined JSON output path.',
    )
    parser.add_argument(
        '--output-report',
        type=Path,
        default=None,
        help='Optional combined Markdown report path.',
    )
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(',') if item.strip()]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: expected JSON object')
    return payload


def task_rows(payload: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    rows = payload.get('tasks')
    if not isinstance(rows, list):
        raise ValueError(f'{path}: missing tasks list')
    completed = payload.get('completed_tasks')
    if completed is not None:
        row_tasks = [str(row.get('task', '')) for row in rows]
        if row_tasks != list(completed):
            raise ValueError(
                f'{path}: completed_tasks does not match task rows: '
                f'{completed} != {row_tasks}',
            )
    return rows


def common_arguments(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    arguments = payload.get('arguments')
    if not isinstance(arguments, dict):
        raise ValueError(f'{path}: missing arguments object')
    missing = [key for key in COMMON_ARGUMENT_KEYS if key not in arguments]
    if missing:
        raise ValueError(f'{path}: arguments missing {missing}')
    result = {
        key: arguments[key]
        for key in COMMON_ARGUMENT_KEYS
    }
    for key in OPTIONAL_COMMON_ARGUMENT_KEYS:
        result[key] = arguments.get(key, '')
    return result


def average(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 8)


def build_macro(rows: list[dict[str, Any]], top_k_values: list[int]) -> dict[str, float]:
    top_k = top_k_values[-1]
    macro_keys = [
        'root_doc_cosine',
        'root_query_cosine',
        'score_pearson_dense',
        'score_pearson_m549',
        'm549_doc_support_cosine',
        'm549_query_support_cosine',
        'm549_doc_active_recall',
        'm549_query_active_recall',
        f'dense_top{top_k}_overlap',
        f'm549_top{top_k}_overlap',
    ]
    return {
        key: average(rows, key)
        for key in macro_keys
    }


def validate_and_combine(
    *,
    expected_tasks: list[str],
    shard_paths: list[Path],
) -> dict[str, Any]:
    reference_args: dict[str, Any] | None = None
    rows_by_task: dict[str, dict[str, Any]] = {}
    shard_summaries: list[dict[str, Any]] = []

    for path in shard_paths:
        payload = read_json(path)
        args = common_arguments(payload, path)
        if reference_args is None:
            reference_args = args
        else:
            mismatches = [
                key
                for key, value in reference_args.items()
                if args.get(key) != value
            ]
            if mismatches:
                raise ValueError(
                    f'{path}: common argument mismatch: {mismatches}',
                )

        rows = task_rows(payload, path)
        shard_tasks: list[str] = []
        declared_tasks = set(payload.get('arguments', {}).get('tasks', []))
        for row in rows:
            task = str(row.get('task', ''))
            if not task:
                raise ValueError(f'{path}: row without task')
            if declared_tasks and task not in declared_tasks:
                raise ValueError(
                    f'{path}: task {task} is not declared in arguments.tasks',
                )
            if task in rows_by_task:
                raise ValueError(f'duplicate task across shards: {task}')
            rows_by_task[task] = row
            shard_tasks.append(task)
        shard_summaries.append(
            {
                'path': str(path),
                'is_partial': bool(payload.get('is_partial', False)),
                'tasks': shard_tasks,
            },
        )

    if reference_args is None:
        raise ValueError('no shards')

    actual_tasks = sorted(rows_by_task)
    missing = [task for task in expected_tasks if task not in rows_by_task]
    unexpected = [task for task in actual_tasks if task not in expected_tasks]
    if missing or unexpected:
        raise ValueError(
            f'task coverage mismatch: missing={missing}, '
            f'unexpected={unexpected}',
        )

    rows = [rows_by_task[task] for task in expected_tasks]
    top_k_values = list(reference_args['top_k_values'])
    combined_args = dict(reference_args)
    combined_args.update(
        {
            'expected_tasks': expected_tasks,
            'source_shards': shard_summaries,
        },
    )
    return {
        'arguments': combined_args,
        'completed_tasks': expected_tasks,
        'is_partial': False,
        'macro': build_macro(rows, top_k_values),
        'tasks': rows,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = payload['tasks']
    top_k = payload['arguments']['top_k_values'][-1]
    lines = [
        '# M549U Combined Root Gate',
        '',
        'This report combines validated non-overlapping root-gate shards.',
        '',
        '## Shards',
        '',
        '| Path | Partial | Tasks |',
        '| --- | ---: | --- |',
    ]
    for shard in payload['arguments']['source_shards']:
        tasks = ', '.join(shard['tasks'])
        lines.append(f"| `{shard['path']}` | {shard['is_partial']} | {tasks} |")
    lines.extend([
        '',
        '## Macro',
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ])
    for key, value in payload['macro'].items():
        lines.append(f'| `{key}` | {value:.8f} |')
    lines.extend([
        '',
        '## Per Task',
        '',
        (
            '| Task | Docs | Queries | Root doc cos | Root query cos | '
            f'M549 O@{top_k} | Seconds |'
        ),
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f"| {row['task']} | {int(row['doc_count'])} | "
            f"{int(row['query_count'])} | "
            f"{float(row['root_doc_cosine']):.8f} | "
            f"{float(row['root_query_cosine']):.8f} | "
            f"{float(row[f'm549_top{top_k}_overlap']):.8f} | "
            f"{float(row['elapsed_seconds']):.3f} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = validate_and_combine(
        expected_tasks=parse_csv(args.expected_tasks),
        shard_paths=args.shards,
    )
    write_json(args.output_json, payload)
    if args.output_report is not None:
        write_report(args.output_report, payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
