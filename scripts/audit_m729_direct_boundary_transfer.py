#!/usr/bin/env python3
"""Audit why the direct dense-boundary compiler failed shared15 transfer.

M653-E was the right shape for the current first-stage goal: it directly
trained dense top100 missing-vs-false-P1 boundary pairs without BM25, rerankers,
learned gates, or qrels loss.  It passed the canary gate but failed full
shared15 on a tiny O@256 regression.

M729 is a read-only follow-up.  It joins the shared15 replay query rows with
the M653 dense-boundary training rows and asks whether the failure is mostly a
coverage/generalization issue or a within-surface instability.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_QUERY_ROWS = Path(
    'runs/m653_dense_boundary_compiler_shared15_replay_v1/'
    'm653_dense_boundary_compiler_id432_shared15_replay/'
    'm653_dense_boundary_compiler_id432_shared15_replay_query_rows.jsonl',
)
DEFAULT_BOUNDARY_ROWS = Path(
    'runs/m653_dense_boundary_training_rows_canary_v1/'
    'm653_dense_boundary_training_rows.jsonl',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m729_direct_boundary_transfer_audit_v1')
METRIC_KEYS = (
    'dense_overlap_at_10',
    'dense_overlap_at_50',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'recall_at_100',
    'candidate_upper_bound',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
    'dense_top100_rank_corr',
    'source_boundary_error',
    'source_false_count',
    'source_missing_dense_count',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M653 direct-boundary shared15 transfer failure.',
    )
    parser.add_argument('--query-rows', type=Path, default=DEFAULT_QUERY_ROWS)
    parser.add_argument('--boundary-rows', type=Path,
                        default=DEFAULT_BOUNDARY_ROWS)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            yield row


def as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_boundary_index(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(path):
        if row.get('qrels_used') is not False:
            raise ValueError(f'{path}: boundary row unexpectedly used qrels')
        if row.get('bm25_used') is not False:
            raise ValueError(f'{path}: boundary row unexpectedly used BM25')
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key].append(row)
    index = {}
    for key, rows in grouped.items():
        margins = [as_float(row.get('target_dense_margin')) for row in rows]
        p1_errors = [
            as_float(row.get('current_p1_margin_error'))
            for row in rows
        ]
        splits = Counter(str(row.get('split', 'unknown')) for row in rows)
        index[key] = {
            'mean_current_p1_margin_error': mean(p1_errors),
            'mean_target_dense_margin': mean(margins),
            'pair_count': len(rows),
            'split': splits.most_common(1)[0][0],
        }
    return index


def load_replay_rows(path: Path) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in iter_jsonl(path):
        key = (str(row['dataset']), str(row['query_id']))
        source = str(row['source'])
        grouped[key][source] = row
    return dict(grouped)


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def metric_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        key: as_float(candidate.get(key)) - as_float(baseline.get(key))
        for key in METRIC_KEYS
        if key in candidate or key in baseline
    }


def query_delta_rows(
    *,
    boundary_index: dict[tuple[str, str], dict[str, Any]],
    replay_rows: dict[tuple[str, str], dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    boundary_datasets = {dataset for dataset, _ in boundary_index}
    rows = []
    for key, source_rows in sorted(replay_rows.items()):
        dataset, query_id = key
        candidate = source_rows.get('m653_dense_boundary')
        baseline = source_rows.get('p1_native')
        if not candidate or not baseline:
            continue
        boundary = boundary_index.get(key)
        deltas = metric_delta(candidate, baseline)
        rows.append({
            **{f'd_{key}': value for key, value in deltas.items()},
            'boundary_pair_count': int(boundary['pair_count'])
            if boundary else 0,
            'boundary_split': str(boundary['split']) if boundary else 'none',
            'coverage_group': (
                'boundary_query'
                if boundary else
                'same_dataset_no_boundary_query'
                if dataset in boundary_datasets else
                'unseen_dataset'
            ),
            'dataset': dataset,
            'dataset_seen_in_boundary_rows': dataset in boundary_datasets,
            'mean_current_p1_margin_error': (
                as_float(boundary['mean_current_p1_margin_error'])
                if boundary else 0.0
            ),
            'mean_target_dense_margin': (
                as_float(boundary['mean_target_dense_margin'])
                if boundary else 0.0
            ),
            'query_id': query_id,
        })
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({
        key for row in rows for key in row
        if key.startswith('d_') and isinstance(row.get(key), (int, float))
    })
    summary = {
        key: mean([as_float(row.get(key)) for row in rows])
        for key in keys
    }
    summary.update({
        'boundary_pair_count_mean': mean([
            as_float(row.get('boundary_pair_count')) for row in rows
        ]),
        'o100_positive_o256_negative_queries': float(sum(
            1 for row in rows
            if as_float(row.get('d_dense_overlap_at_100')) > 0.0
            and as_float(row.get('d_dense_overlap_at_256')) < 0.0
        )),
        'o256_negative_queries': float(sum(
            1 for row in rows
            if as_float(row.get('d_dense_overlap_at_256')) < 0.0
        )),
        'o256_positive_queries': float(sum(
            1 for row in rows
            if as_float(row.get('d_dense_overlap_at_256')) > 0.0
        )),
        'query_count': float(len(rows)),
        'recall_positive_o256_negative_queries': float(sum(
            1 for row in rows
            if as_float(row.get('d_recall_at_100')) > 0.0
            and as_float(row.get('d_dense_overlap_at_256')) < 0.0
        )),
    })
    return summary


def grouped_summary(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, 'unknown'))].append(row)
    return {
        group: summarize(group_rows)
        for group, group_rows in sorted(grouped.items())
    }


def worst_rows(rows: list[dict[str, Any]], *, limit: int = 20) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            as_float(row.get('d_dense_overlap_at_256')),
            as_float(row.get('d_dense_overlap_at_100')),
        ),
    )
    keep_keys = (
        'dataset',
        'query_id',
        'coverage_group',
        'boundary_split',
        'boundary_pair_count',
        'd_dense_overlap_at_100',
        'd_dense_overlap_at_256',
        'd_recall_at_100',
        'd_map_at_100',
        'd_ndcg_at_10',
        'd_mrr_at_20',
    )
    return [
        {key: row.get(key) for key in keep_keys}
        for row in ordered[:limit]
    ]


def payload(args: argparse.Namespace) -> dict[str, Any]:
    boundary_index = load_boundary_index(args.boundary_rows)
    replay_rows = load_replay_rows(args.query_rows)
    rows = query_delta_rows(
        boundary_index=boundary_index,
        replay_rows=replay_rows,
    )
    return {
        'boundary_query_count': len(boundary_index),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'coverage_summary': grouped_summary(rows, 'coverage_group'),
        'dataset_summary': grouped_summary(rows, 'dataset'),
        'macro': summarize(rows),
        'schema': 'm729_direct_boundary_transfer_audit_v1',
        'scope': {
            'boundary_rows': str(args.boundary_rows),
            'query_rows': str(args.query_rows),
        },
        'split_summary': grouped_summary(rows, 'boundary_split'),
        'worst_o256_queries': worst_rows(rows),
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:+.8f}'
    return str(value)


def table(
    rows: dict[str, dict[str, float]],
    *,
    label: str,
) -> list[str]:
    lines = [
        f'## {label}',
        '',
        '| Group | Q | dO@100 | dO@256 | dR@100 | dMAP@100 | '
        'O256- Q | O256+ Q | Pair count |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for group, row in sorted(rows.items()):
        lines.append(
            f"| `{group}` | {fmt(row.get('query_count'))} | "
            f"{fmt(row.get('d_dense_overlap_at_100'))} | "
            f"{fmt(row.get('d_dense_overlap_at_256'))} | "
            f"{fmt(row.get('d_recall_at_100'))} | "
            f"{fmt(row.get('d_map_at_100'))} | "
            f"{fmt(row.get('o256_negative_queries'))} | "
            f"{fmt(row.get('o256_positive_queries'))} | "
            f"{fmt(row.get('boundary_pair_count_mean'))} |"
        )
    lines.append('')
    return lines


def render_report(path: Path, *, data: dict[str, Any]) -> None:
    lines = [
        '# M729 Direct Boundary Transfer Audit',
        '',
        'Status: `coverage_and_tail_transfer_issue`',
        '',
        'M729 audits the M653 direct dense-boundary compiler.  The compiler',
        'already trained on dense top100 missing-vs-false-P1 pairs and passed',
        'the canary gate, but failed full shared15 on O@256.  This report joins',
        'shared15 replay deltas with the original boundary-row coverage.  It',
        'does not train a model and does not use BM25, reranker, learned gates,',
        'or qrels-driven selection.',
        '',
        '## Macro',
        '',
        '```json',
        json.dumps(data['macro'], indent=2, sort_keys=True),
        '```',
        '',
        *table(data['coverage_summary'], label='Coverage Summary'),
        *table(data['split_summary'], label='Boundary Split Summary'),
        '## Worst O@256 Queries',
        '',
        '| Dataset | Query | Coverage | Split | Pairs | dO@100 | dO@256 | dR@100 | dMAP@100 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in data['worst_o256_queries'][:12]:
        lines.append(
            f"| `{row.get('dataset')}` | `{row.get('query_id')}` | "
            f"`{row.get('coverage_group')}` | `{row.get('boundary_split')}` | "
            f"{fmt(row.get('boundary_pair_count'))} | "
            f"{fmt(row.get('d_dense_overlap_at_100'))} | "
            f"{fmt(row.get('d_dense_overlap_at_256'))} | "
            f"{fmt(row.get('d_recall_at_100'))} | "
            f"{fmt(row.get('d_map_at_100'))} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        interpretation(data),
        '',
        '## Decision',
        '',
        decision(data),
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(data: dict[str, Any]) -> str:
    macro = data['macro']
    coverage = data['coverage_summary']
    unseen = coverage.get('unseen_dataset', {})
    boundary = coverage.get('boundary_query', {})
    same = coverage.get('same_dataset_no_boundary_query', {})
    return (
        f"Full shared15 dO@256 is {fmt(macro.get('d_dense_overlap_at_256'))} "
        f"with {fmt(macro.get('o256_negative_queries'))} negative-O@256 queries. "
        f"Boundary-covered queries have dO@256 "
        f"{fmt(boundary.get('d_dense_overlap_at_256'))}; same-dataset queries "
        f"without boundary rows have dO@256 "
        f"{fmt(same.get('d_dense_overlap_at_256'))}; unseen datasets have "
        f"dO@256 {fmt(unseen.get('d_dense_overlap_at_256'))}.  If the loss is "
        'mostly in unseen or no-boundary rows, the next step is broader direct '
        'boundary training coverage.  If boundary-covered rows are also '
        'negative, the next step must change the compiler geometry.'
    )


def decision(data: dict[str, Any]) -> str:
    coverage = data['coverage_summary']
    boundary_o256 = coverage.get('boundary_query', {}).get(
        'd_dense_overlap_at_256',
        0.0,
    )
    unseen_o256 = coverage.get('unseen_dataset', {}).get(
        'd_dense_overlap_at_256',
        0.0,
    )
    same_o256 = coverage.get('same_dataset_no_boundary_query', {}).get(
        'd_dense_overlap_at_256',
        0.0,
    )
    if boundary_o256 >= 0.0 and (unseen_o256 < 0.0 or same_o256 < 0.0):
        return (
            'Do not discard the direct dense-boundary objective.  Its covered '
            'queries are not the main O@256 failure.  The next trainable probe '
            'should build shared15-wide direct boundary rows and train the same '
            'first-stage objective with stricter O@256 checkpoint selection.'
        )
    return (
        'Direct boundary coverage alone does not explain the O@256 failure.  '
        'The next trainable probe should change compiler geometry, e.g. a '
        'two-head dense-tail compiler or an isolated doc-side probe, before '
        'scaling the same query-side objective.'
    )


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    data = payload(args)
    json_path = args.output_json or args.output_root / 'm729_summary.json'
    md_path = args.output_md or args.output_root / 'm729_report.md'
    json_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_report(md_path, data=data)
    render_report(
        Path('docs/research-reports/m0700-m0799/ii42-m729-direct-boundary-transfer-audit-report.md'),
        data=data,
    )
    print(f'wrote {json_path}')
    print(f'wrote {md_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
