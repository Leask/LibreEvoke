#!/usr/bin/env python3
"""Audit M690 retrieval-teacher vs atom-proposal recall gap.

M689 showed that the M686/M687 atom proposal surface contains too few
recall-bearing rows. M690 compares that surface to the older M683
retrieval-oracle teacher to decide whether the next step should expand
proposal/teacher coverage rather than tune admission gates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import mean
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m683_support_safe_boundary_crossing import DEFAULT_OUTPUT_ROOT as M683_ROOT
from analyze_m688_head_risk_admission_gate import DEFAULT_M687_SUMMARY


DEFAULT_M683_ROWS = M683_ROOT / 'm683_oracle_rows.jsonl'
DEFAULT_OUTPUT_ROOT = Path('runs/m690_teacher_proposal_gap_v1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M690 teacher/proposal recall-bearing gap.',
    )
    parser.add_argument('--m683-oracle-rows', type=Path, default=DEFAULT_M683_ROWS)
    parser.add_argument('--m687-summary', type=Path, default=DEFAULT_M687_SUMMARY)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top95-floors', default='0.97,0.988,0.997,1.0')
    parser.add_argument('--tolerance', type=float, default=1.0e-12)
    return parser.parse_args()


def parse_floors(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(',') if item.strip()]


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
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
                raise ValueError(f'{path}:{line_no}: expected object row')
            rows.append(row)
    return rows


def load_m687_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    summary = json.loads(path.read_text(encoding='utf-8'))
    rows = {}
    for dataset in summary['dataset_rows']:
        for row in dataset['rows']:
            rows[(str(row['dataset']), str(row['query_id']))] = row
    return rows


def recall_bearing(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    tolerance: float,
) -> bool:
    delta = metric_delta(baseline['metrics'], candidate['metrics'])
    return delta['recall_at_100'] > tolerance


def safe_candidate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    tolerance: float,
    top95_floor: float,
) -> bool:
    return (
        float(candidate.get('top95_overlap', 1.0)) >= top95_floor
        and candidate['metrics']['candidate_upper_bound']
        >= baseline['metrics']['candidate_upper_bound'] - tolerance
        and candidate['metrics']['ndcg_at_10']
        >= baseline['metrics']['ndcg_at_10'] - tolerance
        and candidate['metrics']['mrr_at_20']
        >= baseline['metrics']['mrr_at_20'] - tolerance
    )


def source_flags(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    tolerance: float,
    top95_floor: float,
) -> dict[str, Any]:
    delta = metric_delta(baseline['metrics'], candidate['metrics'])
    recall = delta['recall_at_100'] > tolerance
    safe = safe_candidate(
        baseline,
        candidate,
        tolerance=tolerance,
        top95_floor=top95_floor,
    )
    return {
        'delta': delta,
        'recall_bearing': recall,
        'safe': safe,
        'safe_recall_bearing': safe and recall,
        'top95_overlap': float(candidate.get('top95_overlap', 1.0)),
    }


def m687_candidate(row: dict[str, Any]) -> dict[str, Any]:
    return row['atom_delta_all']


def m687_baseline(row: dict[str, Any]) -> dict[str, Any]:
    return row['baseline']


def summarize_flags(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows) or 1
    recall_rows = sum(1 for row in rows if row['recall_bearing'])
    safe_rows = sum(1 for row in rows if row['safe'])
    safe_recall_rows = sum(1 for row in rows if row['safe_recall_bearing'])
    deltas = {
        key: [float(row['delta'][key]) for row in rows]
        for key in METRIC_KEYS
    }
    return {
        'mean_delta': {
            key: mean(values)
            for key, values in deltas.items()
        },
        'mean_top95_overlap': mean([
            float(row['top95_overlap']) for row in rows
        ]),
        'recall_bearing_rows': recall_rows,
        'recall_bearing_share': recall_rows / total,
        'rows': len(rows),
        'safe_recall_bearing_rows': safe_recall_rows,
        'safe_recall_bearing_share': safe_recall_rows / total,
        'safe_rows': safe_rows,
        'safe_share': safe_rows / total,
    }


def compare_sources(
    *,
    m683_rows: list[dict[str, Any]],
    m687_rows: dict[tuple[str, str], dict[str, Any]],
    tolerance: float,
    top95_floor: float,
) -> dict[str, Any]:
    source_names = (
        'm683_rank_safe_oracle',
        'm683_support_safe_oracle',
        'm683_m674',
        'm687_atom_delta_all',
    )
    flags: dict[str, list[dict[str, Any]]] = {
        source: [] for source in source_names
    }
    key_flags: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        source: {} for source in source_names
    }
    event_rows = []
    for row in m683_rows:
        key = (str(row['dataset']), str(row['query_id']))
        baseline = row['baseline']
        source_map = {
            'm683_rank_safe_oracle': row['rank_safe_oracle'],
            'm683_support_safe_oracle': row['support_safe_oracle'],
            'm683_m674': row['m674'],
        }
        m687_row = m687_rows.get(key)
        if m687_row is not None:
            source_map['m687_atom_delta_all'] = m687_candidate(m687_row)
            baseline_for_m687 = m687_baseline(m687_row)
        else:
            baseline_for_m687 = baseline
        for source in source_names:
            if source not in source_map:
                continue
            base = baseline_for_m687 if source.startswith('m687_') else baseline
            item = source_flags(
                base,
                source_map[source],
                tolerance=tolerance,
                top95_floor=top95_floor,
            )
            item.update({
                'dataset': key[0],
                'query_id': key[1],
            })
            flags[source].append(item)
            key_flags[source][key] = item
    rank_recall = {
        key for key, row in key_flags['m683_rank_safe_oracle'].items()
        if row['recall_bearing']
    }
    atom_recall = {
        key for key, row in key_flags['m687_atom_delta_all'].items()
        if row['recall_bearing']
    }
    rank_safe_recall = {
        key for key, row in key_flags['m683_rank_safe_oracle'].items()
        if row['safe_recall_bearing']
    }
    atom_safe_recall = {
        key for key, row in key_flags['m687_atom_delta_all'].items()
        if row['safe_recall_bearing']
    }
    for key in sorted(rank_recall | atom_recall):
        event_rows.append({
            'dataset': key[0],
            'in_m683_rank_recall': key in rank_recall,
            'in_m683_rank_safe_recall': key in rank_safe_recall,
            'in_m687_atom_recall': key in atom_recall,
            'in_m687_atom_safe_recall': key in atom_safe_recall,
            'query_id': key[1],
        })
    return {
        'event_rows': event_rows,
        'overlap': {
            'atom_recall_only': len(atom_recall - rank_recall),
            'rank_recall_only': len(rank_recall - atom_recall),
            'recall_overlap': len(rank_recall & atom_recall),
            'safe_atom_recall_only': len(atom_safe_recall - rank_safe_recall),
            'safe_rank_recall_only': len(rank_safe_recall - atom_safe_recall),
            'safe_recall_overlap': len(rank_safe_recall & atom_safe_recall),
        },
        'sources': {
            source: summarize_flags(rows)
            for source, rows in flags.items()
        },
    }


def by_dataset_summary(event_rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        grouped[str(row['dataset'])].append(row)
    summary = {}
    for dataset, rows in sorted(grouped.items()):
        summary[dataset] = {
            'atom_recall': sum(1 for row in rows if row['in_m687_atom_recall']),
            'rank_recall': sum(1 for row in rows if row['in_m683_rank_recall']),
            'rows': len(rows),
            'safe_atom_recall': sum(
                1 for row in rows if row['in_m687_atom_safe_recall']
            ),
            'safe_rank_recall': sum(
                1 for row in rows if row['in_m683_rank_safe_recall']
            ),
        }
    return summary


def interpretation(payload: dict[str, Any]) -> str:
    floor_key = payload['primary_floor_key']
    primary = payload['floors'][floor_key]
    rank_rows = primary['sources']['m683_rank_safe_oracle']
    atom_rows = primary['sources']['m687_atom_delta_all']
    if (
        rank_rows['recall_bearing_rows']
        >= atom_rows['recall_bearing_rows'] * 5
    ):
        return (
            'M690 confirms a teacher/proposal gap: M683 retrieval-oracle '
            f"has {rank_rows['recall_bearing_rows']} recall-bearing rows at "
            f"top95 floor {floor_key}, while M687 atom proposals have only "
            f"{atom_rows['recall_bearing_rows']}. The next step should build "
            'a stronger recall-bearing proposal source, not another gate.'
        )
    return (
        'M690 does not show a large teacher/proposal gap; continue with a '
        'dedicated recall-bearing selector before changing proposal sources.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M690 Teacher Proposal Gap Audit',
        '',
        (
            'M690 compares the M683 retrieval-oracle teacher with the M687 '
            'atom-proposal surface to decide whether the next step should '
            'expand proposal coverage.'
        ),
        '',
        '## Floor Summary',
        '',
        '| Top95 floor | Source | Recall-bearing | Safe+Recall | Safe | Top95 |',
        '| ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for floor_key, floor in payload['floors'].items():
        for source in payload['source_order']:
            summary = floor['sources'][source]
            lines.append(
                f"| {floor_key} | `{source}` | "
                f"{summary['recall_bearing_rows']} | "
                f"{summary['safe_recall_bearing_rows']} | "
                f"{summary['safe_rows']} | "
                f"{summary['mean_top95_overlap']:.6f} |"
            )
    lines.extend([
        '',
        '## Primary Overlap',
        '',
    ])
    primary = payload['floors'][payload['primary_floor_key']]
    for key, value in primary['overlap'].items():
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Primary Dataset Recall Coverage',
        '',
        '| Dataset | Rows | M683 rank Recall | M687 atom Recall | '
        'M683 safe+Recall | M687 safe+Recall |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, summary in primary['by_dataset'].items():
        lines.append(
            f"| `{dataset}` | {summary['rows']} | "
            f"{summary['rank_recall']} | {summary['atom_recall']} | "
            f"{summary['safe_rank_recall']} | {summary['safe_atom_recall']} |"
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
    m683_rows = iter_jsonl(args.m683_oracle_rows)
    m687_rows = load_m687_rows(args.m687_summary)
    floors = {}
    for floor in parse_floors(args.top95_floors):
        result = compare_sources(
            m683_rows=m683_rows,
            m687_rows=m687_rows,
            tolerance=args.tolerance,
            top95_floor=floor,
        )
        result['by_dataset'] = by_dataset_summary(result['event_rows'])
        floors[f'{floor:g}'] = result
    primary_floor_key = '0.97' if '0.97' in floors else next(iter(floors))
    payload = {
        'config': {
            'm683_oracle_rows': str(args.m683_oracle_rows),
            'm687_summary': str(args.m687_summary),
            'tolerance': args.tolerance,
            'top95_floors': parse_floors(args.top95_floors),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'floors': floors,
        'primary_floor_key': primary_floor_key,
        'schema': 'm690_teacher_proposal_gap_v1',
        'source_order': [
            'm683_rank_safe_oracle',
            'm683_support_safe_oracle',
            'm683_m674',
            'm687_atom_delta_all',
        ],
    }
    payload['interpretation'] = interpretation(payload)
    output_json = args.output_json or args.output_root / 'm690_summary.json'
    output_md = args.output_md or args.output_root / 'm690_report.md'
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
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'primary_floor': payload['primary_floor_key'],
        'primary_sources': payload['floors'][payload['primary_floor_key']]['sources'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
