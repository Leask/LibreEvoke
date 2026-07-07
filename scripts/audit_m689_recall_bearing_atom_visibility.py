#!/usr/bin/env python3
"""Audit M689 recall-bearing atom visibility in M687 rows.

M689 answers the question left by M688:

If the head-risk gate can predict safe rows well, why does Recall not move?

The audit measures how many M686 atom-delta rows actually change Recall@100,
and how many of those rows are also metric-safe. If recall-bearing rows are too
sparse, the next bottleneck is proposal/teacher coverage rather than another
gate over the same rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import metric_delta
from analyze_m688_head_risk_admission_gate import DEFAULT_M687_SUMMARY


DEFAULT_OUTPUT_ROOT = Path('runs/m689_recall_bearing_atom_visibility_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit recall-bearing atom visibility from M687 rows.',
    )
    parser.add_argument('--m687-summary', type=Path, default=DEFAULT_M687_SUMMARY)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--tolerance', type=float, default=1.0e-12)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    summary = json.loads(path.read_text(encoding='utf-8'))
    return [
        row
        for dataset in summary['dataset_rows']
        for row in dataset['rows']
    ]


def row_delta(row: dict[str, Any]) -> dict[str, float]:
    return metric_delta(
        row['baseline']['metrics'],
        row['atom_delta_all']['metrics'],
    )


def classify_row(row: dict[str, Any], *, tolerance: float) -> dict[str, Any]:
    delta = row_delta(row)
    recall_bearing = delta['recall_at_100'] > tolerance
    safe = bool(row['label'])
    return {
        'dataset': row['dataset'],
        'delta': delta,
        'label_reasons': row.get('label_reasons', []),
        'query_id': row['query_id'],
        'recall_bearing': recall_bearing,
        'safe': safe,
        'safe_recall_bearing': safe and recall_bearing,
        'split': row['split'],
        'top95_overlap': float(row['atom_delta_all'].get('top95_overlap', 1.0)),
    }


def summarize_classified(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    deltas: dict[str, list[float]] = defaultdict(list)
    reason_counts: Counter[str] = Counter()
    for row in rows:
        counters['rows'] += 1
        if row['safe']:
            counters['safe_rows'] += 1
        if row['recall_bearing']:
            counters['recall_bearing_rows'] += 1
        if row['safe_recall_bearing']:
            counters['safe_recall_bearing_rows'] += 1
        if row['recall_bearing'] and not row['safe']:
            counters['unsafe_recall_bearing_rows'] += 1
        if not row['recall_bearing']:
            counters['non_recall_bearing_rows'] += 1
        for reason in row['label_reasons']:
            reason_counts[reason] += 1
        for metric in METRIC_KEYS:
            deltas[metric].append(float(row['delta'][metric]))
    total = counters['rows'] or 1
    recall_rows = counters['recall_bearing_rows'] or 1
    counts = {
        'non_recall_bearing_rows': counters['non_recall_bearing_rows'],
        'recall_bearing_rows': counters['recall_bearing_rows'],
        'rows': counters['rows'],
        'safe_recall_bearing_rows': counters['safe_recall_bearing_rows'],
        'safe_rows': counters['safe_rows'],
        'unsafe_recall_bearing_rows': counters['unsafe_recall_bearing_rows'],
    }
    return {
        **counts,
        'mean_delta': {
            metric: mean(values)
            for metric, values in deltas.items()
        },
        'recall_bearing_share': (
            counts['recall_bearing_rows'] / total
        ),
        'reason_counts': dict(reason_counts),
        'safe_recall_bearing_share': (
            counts['safe_recall_bearing_rows'] / total
        ),
        'safe_share': counts['safe_rows'] / total,
        'safe_within_recall_bearing_share': (
            counts['safe_recall_bearing_rows'] / recall_rows
        ),
    }


def group_summary(
    rows: list[dict[str, Any]],
    *,
    key: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return {
        name: summarize_classified(grouped_rows)
        for name, grouped_rows in sorted(grouped.items())
    }


def compact_event_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        row for row in rows
        if row['recall_bearing']
    ]
    selected.sort(
        key=lambda row: (
            row['split'],
            row['dataset'],
            row['query_id'],
        ),
    )
    return selected


def interpretation(payload: dict[str, Any]) -> str:
    full = payload['summary']['full']
    holdout = payload['summary']['by_split'].get('holdout', {})
    safe_recall = int(full.get('safe_recall_bearing_rows', 0))
    recall_rows = int(full.get('recall_bearing_rows', 0))
    holdout_safe_recall = int(holdout.get('safe_recall_bearing_rows', 0))
    if safe_recall <= 5 and holdout_safe_recall <= 1:
        return (
            'M689 rejects further admission-gate tuning on the current M686 '
            f'proposal surface: only {recall_rows} full rows are '
            f'recall-bearing, and only {safe_recall} are also metric-safe. '
            'The next step must expand recall-bearing atom proposals or use a '
            'stronger retrieval teacher.'
        )
    return (
        'M689 finds enough safe recall-bearing rows to justify a dedicated '
        'recall-bearing admission objective before changing proposal sources.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    full = payload['summary']['full']
    lines = [
        '# M689 Recall-Bearing Atom Visibility Audit',
        '',
        (
            'M689 audits whether the current M686/M687 proposal surface '
            'contains enough rows that actually move Recall@100.'
        ),
        '',
        '## Full Summary',
        '',
        '| Item | Value |',
        '| --- | ---: |',
        f"| Rows | {full['rows']} |",
        f"| Safe rows | {full['safe_rows']} |",
        f"| Recall-bearing rows | {full['recall_bearing_rows']} |",
        (
            f"| Safe recall-bearing rows | "
            f"{full['safe_recall_bearing_rows']} |"
        ),
        (
            f"| Unsafe recall-bearing rows | "
            f"{full['unsafe_recall_bearing_rows']} |"
        ),
        f"| Recall-bearing share | {full['recall_bearing_share']:.6f} |",
        (
            f"| Safe recall-bearing share | "
            f"{full['safe_recall_bearing_share']:.6f} |"
        ),
        '',
        '## Split Summary',
        '',
        '| Split | Rows | Safe | Recall-bearing | Safe+Recall | Unsafe+Recall |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for split, summary in payload['summary']['by_split'].items():
        lines.append(
            f"| `{split}` | {summary['rows']} | "
            f"{summary['safe_rows']} | "
            f"{summary['recall_bearing_rows']} | "
            f"{summary['safe_recall_bearing_rows']} | "
            f"{summary['unsafe_recall_bearing_rows']} |"
        )
    lines.extend([
        '',
        '## Dataset Recall-Bearing Rows',
        '',
        '| Dataset | Rows | Recall-bearing | Safe+Recall |',
        '| --- | ---: | ---: | ---: |',
    ])
    for dataset, summary in payload['summary']['by_dataset'].items():
        if summary['recall_bearing_rows'] <= 0:
            continue
        lines.append(
            f"| `{dataset}` | {summary['rows']} | "
            f"{summary['recall_bearing_rows']} | "
            f"{summary['safe_recall_bearing_rows']} |"
        )
    lines.extend([
        '',
        '## Recall-Bearing Events',
        '',
        '| Split | Dataset | Query | Safe | dRecall | dMAP | dCUB | Top95 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['recall_bearing_rows']:
        delta = row['delta']
        lines.append(
            f"| `{row['split']}` | `{row['dataset']}` | "
            f"`{row['query_id']}` | {int(row['safe'])} | "
            f"{delta['recall_at_100']:.6f} | "
            f"{delta['map_at_100']:.6f} | "
            f"{delta['candidate_upper_bound']:.6f} | "
            f"{row['top95_overlap']:.6f} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['interpretation'],
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    rows = [
        classify_row(row, tolerance=args.tolerance)
        for row in load_rows(args.m687_summary)
    ]
    payload = {
        'config': {
            'm687_summary': str(args.m687_summary),
            'tolerance': args.tolerance,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'recall_bearing_rows': compact_event_rows(rows),
        'schema': 'm689_recall_bearing_atom_visibility_v1',
        'summary': {
            'by_dataset': group_summary(rows, key='dataset'),
            'by_split': group_summary(rows, key='split'),
            'full': summarize_classified(rows),
        },
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm689_summary.json'
    output_md = args.output_md or args.output_root / 'm689_report.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'full': payload['summary']['full'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
