#!/usr/bin/env python3
"""Audit M691 retrieval-teacher proposal expansion modes.

M691 follows M690's conclusion: the next bottleneck is proposal coverage, not
another admission gate. It reuses the M683 native query-delta evaluator but
filters M681 teacher events into proposal-source modes, then measures which
mode can produce more strict safe+Recall rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m676_generated_posting_delta_feasibility import METRIC_KEYS
from audit_m676_generated_posting_delta_feasibility import metric_delta
from audit_m683_support_safe_boundary_crossing import DEFAULT_TEACHER_EVENTS
from audit_m683_support_safe_boundary_crossing import aggregate_sources
from audit_m683_support_safe_boundary_crossing import build_variants
from audit_m683_support_safe_boundary_crossing import evaluate_dataset
from audit_m683_support_safe_boundary_crossing import grouped_teacher_events
from audit_m683_support_safe_boundary_crossing import parse_csv
from run_m674_native_bm25_rescue_sweep import DATASETS
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_OUTPUT_ROOT = Path(
    'runs/m691_retrieval_teacher_proposal_expansion_v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M691 retrieval teacher proposal expansion modes.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--teacher-events', type=Path, default=DEFAULT_TEACHER_EVENTS)
    parser.add_argument('--query-atoms-root', type=Path, default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top95-floor', type=float, default=0.997)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--append-counts', default='4,8')
    parser.add_argument('--delta-scales', default='0.02,0.03,0.05')
    parser.add_argument('--shared-boosts', default='1.0,1.15')
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--max-events-per-query', type=int, default=6)
    parser.add_argument('--event-splits', default='train,holdout')
    parser.add_argument('--event-modes',
                        default='all,m675_promoted,bm25_high,support_shared,dense_miss')
    parser.add_argument('--metric-tolerance', type=float, default=1.0e-9)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def event_matches_mode(event: dict[str, Any], mode: str) -> bool:
    sources = set(str(item) for item in event.get('teacher_sources', []))
    features = event.get('positive_doc_features') or {}
    support = event.get('positive_support') or {}
    if mode == 'all':
        return True
    if mode == 'm675_promoted':
        return bool(event.get('event_in_m675'))
    if mode == 'bm25_high':
        bm25_rank = features.get('bm25_rank')
        return (
            'bm25_high_rank_positive' in sources
            or (bm25_rank is not None and int(bm25_rank) <= 50)
        )
    if mode == 'support_shared':
        return (
            'support_shared_positive' in sources
            or int(support.get('shared_atom_count') or 0) >= 8
        )
    if mode == 'dense_miss':
        return not bool(event.get('dense_hit_at_100'))
    if mode == 'dense_hit':
        return bool(event.get('dense_hit_at_100'))
    raise ValueError(f'unknown event mode: {mode}')


def filter_grouped_events(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    mode: str,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    filtered: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    for dataset, by_query in grouped.items():
        for query_id, events in by_query.items():
            selected = [
                event for event in events
                if event_matches_mode(event, mode)
            ]
            if selected:
                filtered[dataset][query_id] = selected
    return {dataset: dict(by_query) for dataset, by_query in filtered.items()}


def source_safe_recall_count(
    rows: list[dict[str, Any]],
    *,
    source: str,
    tolerance: float,
    top95_floor: float,
) -> dict[str, Any]:
    recall = 0
    safe = 0
    safe_recall = 0
    for row in rows:
        baseline = row['baseline']
        candidate = row[source]
        delta = metric_delta(baseline['metrics'], candidate['metrics'])
        is_recall = delta['recall_at_100'] > tolerance
        is_safe = (
            float(candidate.get('top95_overlap', 1.0)) >= top95_floor
            and candidate['metrics']['candidate_upper_bound']
            >= baseline['metrics']['candidate_upper_bound'] - tolerance
            and candidate['metrics']['ndcg_at_10']
            >= baseline['metrics']['ndcg_at_10'] - tolerance
            and candidate['metrics']['mrr_at_20']
            >= baseline['metrics']['mrr_at_20'] - tolerance
        )
        recall += int(is_recall)
        safe += int(is_safe)
        safe_recall += int(is_recall and is_safe)
    return {
        'recall_bearing_rows': recall,
        'safe_recall_bearing_rows': safe_recall,
        'safe_rows': safe,
    }


def oracle_counts(
    dataset_rows: list[dict[str, Any]],
    *,
    tolerance: float,
    top95_floor: float,
) -> dict[str, Any]:
    rows = [
        row for dataset in dataset_rows
        for row in dataset['oracle_rows']
    ]
    return {
        'm674': source_safe_recall_count(
            rows,
            source='m674',
            tolerance=tolerance,
            top95_floor=top95_floor,
        ),
        'rank_safe_oracle': source_safe_recall_count(
            rows,
            source='rank_safe_oracle',
            tolerance=tolerance,
            top95_floor=top95_floor,
        ),
        'row_count': len(rows),
        'support_safe_oracle': source_safe_recall_count(
            rows,
            source='support_safe_oracle',
            tolerance=tolerance,
            top95_floor=top95_floor,
        ),
    }


def mode_event_stats(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    event_count = 0
    query_count = 0
    dataset_count = 0
    for by_query in grouped.values():
        if by_query:
            dataset_count += 1
        query_count += len(by_query)
        event_count += sum(len(events) for events in by_query.values())
    return {
        'dataset_count': dataset_count,
        'event_count': event_count,
        'query_count': query_count,
    }


def compact_mode_summary(mode_payload: dict[str, Any]) -> dict[str, Any]:
    surface = mode_payload['surface']
    sources = surface['sources']
    return {
        'counts': mode_payload['oracle_counts'],
        'event_stats': mode_payload['event_stats'],
        'rank_safe_delta': sources['rank_safe_oracle']['delta_vs_baseline'],
        'rank_safe_summary': sources['rank_safe_oracle']['summary'],
        'support_safe_delta': sources['support_safe_oracle']['delta_vs_baseline'],
        'support_safe_summary': sources['support_safe_oracle']['summary'],
    }


def interpretation(payload: dict[str, Any]) -> str:
    best_mode = payload['best_mode']
    best = payload['modes'][best_mode]['oracle_counts']['rank_safe_oracle']
    if best['safe_recall_bearing_rows'] <= 5:
        return (
            'M691 does not find a strict proposal expansion strong enough to '
            'beat M687 safe+Recall visibility. The next change must alter the '
            'query-update formulation, not just event-source filtering.'
        )
    return (
        f'M691 finds a stronger strict proposal source: `{best_mode}` has '
        f"{best['safe_recall_bearing_rows']} rank-safe safe+Recall rows. "
        'This should feed the next atom-proposal training stage.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M691 Retrieval Teacher Proposal Expansion',
        '',
        (
            'M691 filters M681 teacher events into proposal-source modes and '
            'runs the M683 native generated-posting evaluator with a strict '
            'top95 floor.'
        ),
        '',
        '## Mode Summary',
        '',
        '| Mode | Events | Queries | Rank dR | Rank dMAP | Rank safe+Recall | '
        'Support safe+Recall | Top95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for mode in payload['mode_order']:
        summary = compact_mode_summary(payload['modes'][mode])
        rank = summary['rank_safe_delta']
        rank_counts = summary['counts']['rank_safe_oracle']
        support_counts = summary['counts']['support_safe_oracle']
        rank_summary = summary['rank_safe_summary']
        lines.append(
            f"| `{mode}` | "
            f"{summary['event_stats']['event_count']} | "
            f"{summary['event_stats']['query_count']} | "
            f"{rank['recall_at_100']:.6f} | "
            f"{rank['map_at_100']:.6f} | "
            f"{rank_counts['safe_recall_bearing_rows']} | "
            f"{support_counts['safe_recall_bearing_rows']} | "
            f"{rank_summary['mean_top95_overlap']:.6f} |"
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
    datasets = parse_csv(args.datasets)
    modes = parse_csv(args.event_modes)
    variants = build_variants(args)
    grouped = grouped_teacher_events(
        args.teacher_events,
        datasets=set(datasets),
        splits=set(parse_csv(args.event_splits)),
    )
    payload_modes = {}
    with psycopg.connect(args.dsn) as conn:
        for mode in modes:
            filtered = filter_grouped_events(grouped, mode=mode)
            dataset_rows = []
            for dataset in datasets:
                dataset_rows.append(evaluate_dataset(
                    conn,
                    args=args,
                    dataset=dataset,
                    events_by_query=filtered.get(dataset, {}),
                    variants=variants,
                ))
            payload_modes[mode] = {
                'dataset_rows': dataset_rows,
                'event_stats': mode_event_stats(filtered),
                'oracle_counts': oracle_counts(
                    dataset_rows,
                    tolerance=args.metric_tolerance,
                    top95_floor=args.top95_floor,
                ),
                'surface': aggregate_sources(dataset_rows),
            }
    best_mode = max(
        modes,
        key=lambda mode: (
            payload_modes[mode]['oracle_counts']['rank_safe_oracle'][
                'safe_recall_bearing_rows'
            ],
            payload_modes[mode]['surface']['sources']['rank_safe_oracle'][
                'delta_vs_baseline'
            ]['recall_at_100'],
        ),
    )
    output_json = args.output_json or args.output_root / 'm691_summary.json'
    output_md = args.output_md or args.output_root / 'm691_report.md'
    payload = {
        'best_mode': best_mode,
        'config': {
            'append_counts': args.append_counts,
            'delta_scales': args.delta_scales,
            'event_modes': modes,
            'max_events_per_query': args.max_events_per_query,
            'shared_boosts': args.shared_boosts,
            'teacher_events': str(args.teacher_events),
            'top95_floor': args.top95_floor,
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'mode_order': modes,
        'modes': payload_modes,
        'schema': 'm691_retrieval_teacher_proposal_expansion_v1',
    }
    payload['interpretation'] = interpretation(payload)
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
        'best_mode': payload['best_mode'],
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'modes': {
            mode: compact_mode_summary(payload['modes'][mode])
            for mode in payload['mode_order']
        },
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
