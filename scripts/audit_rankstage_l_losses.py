#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence


HIT_KEYS = ('hit@20', 'hit@50', 'hit@100')
GROUP_KEYS = ('surface', 'dataset', 'source_family', 'baseline_cohort')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit RankStage-L teacher lost-hit queries across eval runs.'
    )
    parser.add_argument(
        '--run',
        action='append',
        nargs=4,
        metavar=('LABEL', 'SUMMARY_JSON', 'CANDIDATE_CSV', 'BASELINE_CSV'),
        required=True,
        help='Run label and eval summary/per-query files. Can be repeated.',
    )
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--output-prefix', default='rankstage_l_loss_audit')
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def as_float(value: Any) -> float:
    if value is None or value == '':
        return 0.0
    return float(value)


def as_text(value: Any) -> str:
    return '' if value is None else str(value)


def keyed(rows: Iterable[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    output: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (as_text(row.get('surface')), as_text(row.get('query_id')))
        if key[0] and key[1]:
            output[key] = row
    return output


def metric_delta(summary: dict[str, Any], metric: str) -> float:
    deltas = summary.get('deltas') or {}
    return as_float(deltas.get(metric))


def ci_text(summary: dict[str, Any], metric: str) -> str:
    row = (summary.get('bootstrap') or {}).get(metric) or {}
    if not row:
        return ''
    return f"[{as_float(row.get('ci95_low')):+.6f}, {as_float(row.get('ci95_high')):+.6f}]"


def group_counts(rows: Sequence[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(as_text(row.get(key)) or 'unknown' for row in rows).items()))


def top_loss_rows(rows: Sequence[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            as_float(row.get('delta_ndcg@20')),
            as_float(row.get('candidate_first_positive_rank')),
            row.get('query_id', ''),
        ),
    )
    return list(ordered[:limit])


def audit_run(
    *,
    label: str,
    summary_path: Path,
    candidate_path: Path,
    baseline_path: Path,
) -> dict[str, Any]:
    summary = read_json(summary_path)
    candidate_rows = keyed(read_csv(candidate_path))
    baseline_rows = keyed(read_csv(baseline_path))
    common_keys = sorted(set(candidate_rows) & set(baseline_rows))
    missing_in_candidate = sorted(set(baseline_rows) - set(candidate_rows))
    missing_in_baseline = sorted(set(candidate_rows) - set(baseline_rows))

    losses_by_metric: dict[str, list[dict[str, Any]]] = {key: [] for key in HIT_KEYS}
    wins_by_metric: dict[str, int] = {key: 0 for key in HIT_KEYS}
    ties_by_metric: dict[str, int] = {key: 0 for key in HIT_KEYS}
    for key in common_keys:
        base = baseline_rows[key]
        candidate = candidate_rows[key]
        for metric in HIT_KEYS:
            base_hit = as_float(base.get(metric))
            candidate_hit = as_float(candidate.get(metric))
            if base_hit > candidate_hit:
                losses_by_metric[metric].append(
                    {
                        'depth': label,
                        'metric': metric,
                        'surface': as_text(candidate.get('surface') or base.get('surface')),
                        'query_id': as_text(candidate.get('query_id') or base.get('query_id')),
                        'dataset': as_text(candidate.get('dataset') or base.get('dataset')),
                        'source_family': as_text(
                            candidate.get('source_family') or base.get('source_family')
                        ),
                        'baseline_cohort': as_text(
                            candidate.get('baseline_cohort') or base.get('baseline_cohort')
                        ),
                        'baseline_first_positive_rank': as_text(
                            base.get('first_positive_rank')
                            or candidate.get('baseline_first_positive_rank')
                        ),
                        'candidate_first_positive_rank': as_text(
                            candidate.get('first_positive_rank')
                        ),
                        'delta_first_positive_rank': as_text(
                            candidate.get('delta_first_positive_rank')
                        ),
                        'baseline_hit': base_hit,
                        'candidate_hit': candidate_hit,
                        'baseline_ndcg@20': as_float(base.get('ndcg@20')),
                        'candidate_ndcg@20': as_float(candidate.get('ndcg@20')),
                        'delta_ndcg@20': as_float(candidate.get('delta_ndcg@20')),
                    }
                )
            elif candidate_hit > base_hit:
                wins_by_metric[metric] += 1
            else:
                ties_by_metric[metric] += 1

    metric_summaries: dict[str, Any] = {}
    for metric, rows in losses_by_metric.items():
        metric_summaries[metric] = {
            'lost': len(rows),
            'won': wins_by_metric[metric],
            'tied': ties_by_metric[metric],
            'lost_by_group': {key: group_counts(rows, key) for key in GROUP_KEYS},
            'lost_queries': [row['query_id'] for row in rows],
            'worst_delta_ndcg@20_rows': top_loss_rows(rows),
        }

    noharm = summary.get('noharm') or {}
    return {
        'label': label,
        'paths': {
            'summary': str(summary_path),
            'candidate_per_query': str(candidate_path),
            'baseline_per_query': str(baseline_path),
        },
        'query_count': int(summary.get('query_count') or len(common_keys)),
        'baseline_query_count': int(summary.get('baseline_query_count') or len(baseline_rows)),
        'common_query_count': len(common_keys),
        'missing_in_candidate_count': len(missing_in_candidate),
        'missing_in_baseline_count': len(missing_in_baseline),
        'coverage': summary.get('coverage') or {},
        'overall_deltas': {
            metric: metric_delta(summary, metric)
            for metric in ('ndcg@20', *HIT_KEYS)
        },
        'ci95': {metric: ci_text(summary, metric) for metric in ('ndcg@20', *HIT_KEYS)},
        'surface_deltas': {
            surface: {
                'queries': row.get('queries'),
                'deltas': {
                    metric: as_float((row.get('deltas') or {}).get(metric))
                    for metric in ('ndcg@20', *HIT_KEYS)
                },
            }
            for surface, row in sorted((summary.get('paired_by_surface') or {}).items())
        },
        'noharm': {
            cohort: {
                'queries': row.get('queries'),
                'delta_ndcg@20': as_float(row.get('delta_ndcg@20')),
                'delta_hit@20': as_float(row.get('delta_hit@20')),
                'delta_hit@50': as_float(row.get('delta_hit@50')),
                'delta_hit@100': as_float(row.get('delta_hit@100')),
                'lost_hit@20': int(row.get('lost_hit@20') or 0),
                'lost_hit@50': int(row.get('lost_hit@50') or 0),
                'lost_hit@100': int(row.get('lost_hit@100') or 0),
            }
            for cohort, row in sorted(noharm.items())
        },
        'losses': metric_summaries,
        'all_loss_rows': [row for metric in HIT_KEYS for row in losses_by_metric[metric]],
    }


def fmt_float(value: Any) -> str:
    return f'{as_float(value):+.6f}'


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# RankStage-L Loss Audit',
        '',
        '## Depth Tradeoff',
        '',
        '| depth | queries | delta NDCG@20 | CI95 | delta hit@20 | delta hit@50 | delta hit@100 | lost hit@20 | lost hit@50 | lost hit@100 |',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for run in payload['runs']:
        noharm = run.get('noharm') or {}
        lost = {
            metric: sum(int(row.get(f'lost_{metric}') or 0) for row in noharm.values())
            for metric in HIT_KEYS
        }
        deltas = run['overall_deltas']
        lines.append(
            f"| {run['label']} | {run['query_count']} | {fmt_float(deltas['ndcg@20'])} | "
            f"{run['ci95']['ndcg@20']} | {fmt_float(deltas['hit@20'])} | "
            f"{fmt_float(deltas['hit@50'])} | {fmt_float(deltas['hit@100'])} | "
            f"{lost['hit@20']} | {lost['hit@50']} | {lost['hit@100']} |"
        )

    lines.extend(['', '## Loss Counts By Cohort', ''])
    for run in payload['runs']:
        lines.extend(
            [
                f"### {run['label']}",
                '',
                '| cohort | queries | delta NDCG@20 | delta hit@20 | delta hit@50 | delta hit@100 | lost hit@20 | lost hit@50 | lost hit@100 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
            ]
        )
        for cohort, row in run.get('noharm', {}).items():
            lines.append(
                f"| {cohort} | {row['queries']} | {fmt_float(row['delta_ndcg@20'])} | "
                f"{fmt_float(row['delta_hit@20'])} | {fmt_float(row['delta_hit@50'])} | "
                f"{fmt_float(row['delta_hit@100'])} | {row['lost_hit@20']} | "
                f"{row['lost_hit@50']} | {row['lost_hit@100']} |"
            )
        lines.append('')

    lines.extend(['## Lost Query Grouping', ''])
    for run in payload['runs']:
        lines.extend([f"### {run['label']}", ''])
        for metric in HIT_KEYS:
            metric_row = run['losses'][metric]
            lines.append(f"- {metric}: lost={metric_row['lost']} won={metric_row['won']} tied={metric_row['tied']}")
            for key in GROUP_KEYS:
                lines.append(f"  - by {key}: `{metric_row['lost_by_group'][key]}`")
        lines.append('')

    lines.extend(['## Output Files', ''])
    for key, value in payload['outputs'].items():
        lines.append(f"- {key}: `{value}`")
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    runs = [
        audit_run(
            label=label,
            summary_path=Path(summary_path),
            candidate_path=Path(candidate_path),
            baseline_path=Path(baseline_path),
        )
        for label, summary_path, candidate_path, baseline_path in args.run
    ]

    all_loss_rows = [row for run in runs for row in run['all_loss_rows']]
    payload: dict[str, Any] = {
        'runs': [
            {key: value for key, value in run.items() if key != 'all_loss_rows'}
            for run in runs
        ],
        'loss_overlap': {},
    }
    for metric in HIT_KEYS:
        by_depth = {
            run['label']: set(run['losses'][metric]['lost_queries'])
            for run in runs
        }
        labels = sorted(by_depth)
        payload['loss_overlap'][metric] = {
            'by_depth_counts': {label: len(by_depth[label]) for label in labels},
            'intersection_all': sorted(set.intersection(*by_depth.values())) if by_depth else [],
            'union_count': len(set.union(*by_depth.values())) if by_depth else 0,
        }

    json_path = args.output_root / f'{args.output_prefix}_summary.json'
    csv_path = args.output_root / f'{args.output_prefix}_lost_queries.csv'
    md_path = args.output_root / f'{args.output_prefix}_report.md'
    payload['outputs'] = {
        'summary_json': str(json_path),
        'lost_queries_csv': str(csv_path),
        'report_md': str(md_path),
    }
    write_json(json_path, payload)
    write_csv(csv_path, all_loss_rows)
    md_path.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
