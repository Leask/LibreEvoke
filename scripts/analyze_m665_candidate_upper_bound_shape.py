#!/usr/bin/env python3
"""M665 candidate upper-bound shape audit.

This is a read-only diagnostic for the M659-M664 branch.  It separates
run-level training gates from final query-row artifacts, because rejected runs
write fallback query rows that must not be interpreted as trained improvements.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


METRICS = (
    'candidate_upper_bound',
    'recall_at_100',
    'dense_overlap_at_100',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
)

DEFAULT_RUNS = {
    'M659': (
        'runs/ii42-m659-bounded-retrieval-compiler-v1/'
        'm659_bounded_retrieval_seed6591/'
        'm659_bounded_retrieval_seed6591.json',
        'runs/ii42-m659-bounded-retrieval-compiler-v1/'
        'm659_bounded_retrieval_seed6591/'
        'm659_bounded_retrieval_seed6591_query_rows.jsonl',
    ),
    'M660': (
        'runs/ii42-m660-support-preserving-retrieval-v1/'
        'm660_support_preserving_seed6601/'
        'm660_support_preserving_seed6601.json',
        'runs/ii42-m660-support-preserving-retrieval-v1/'
        'm660_support_preserving_seed6601/'
        'm660_support_preserving_seed6601_query_rows.jsonl',
    ),
    'M661': (
        'runs/ii42-m661-missing-positive-boundary-v1/'
        'm661_missing_boundary_seed6611/'
        'm661_missing_boundary_seed6611.json',
        'runs/ii42-m661-missing-positive-boundary-v1/'
        'm661_missing_boundary_seed6611/'
        'm661_missing_boundary_seed6611_query_rows.jsonl',
    ),
    'M662': (
        'runs/ii42-m662-geometry-tight-boundary-v1/'
        'm662_geometry_tight_seed6621/'
        'm662_geometry_tight_seed6621.json',
        'runs/ii42-m662-geometry-tight-boundary-v1/'
        'm662_geometry_tight_seed6621/'
        'm662_geometry_tight_seed6621_query_rows.jsonl',
    ),
    'M663': (
        'runs/ii42-m663-m549-boundary-preserving-v1/'
        'm663_m549_boundary_seed6631/'
        'm663_m549_boundary_seed6631.json',
        'runs/ii42-m663-m549-boundary-preserving-v1/'
        'm663_m549_boundary_seed6631/'
        'm663_m549_boundary_seed6631_query_rows.jsonl',
    ),
    'M664': (
        'runs/ii42-m664-dense-m549-boundary-v1/'
        'm664_dense_m549_boundary_seed6641/'
        'm664_dense_m549_boundary_seed6641.json',
        'runs/ii42-m664-dense-m549-boundary-v1/'
        'm664_dense_m549_boundary_seed6641/'
        'm664_dense_m549_boundary_seed6641_query_rows.jsonl',
    ),
}

DEFAULT_OUTPUT_ROOT = Path(
    'runs/ii42-m665-candidate-upper-bound-shape-audit-v1'
)
DEFAULT_RUN_NAME = 'm665_candidate_upper_bound_shape_seed6651'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit candidate upper-bound shape for M659-M664.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--report-root', type=Path, default=Path('.'))
    parser.add_argument('--run-name', default=DEFAULT_RUN_NAME)
    parser.add_argument('--baseline-source', default='m635_baseline')
    parser.add_argument('--candidate-source', default='m636_compiler')
    parser.add_argument('--dense-source', default='dense_root')
    parser.add_argument('--m549-source', default='m549_target')
    parser.add_argument('--epsilon', type=float, default=1.0e-12)
    parser.add_argument(
        '--run',
        action='append',
        default=[],
        metavar='LABEL=RUN_JSON:QUERY_ROWS',
        help='Optional run spec. May be passed multiple times.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_run_specs(args: argparse.Namespace) -> dict[str, tuple[Path, Path]]:
    if not args.run:
        return {
            label: (Path(run_json), Path(query_rows))
            for label, (run_json, query_rows) in DEFAULT_RUNS.items()
        }
    specs = {}
    for raw in args.run:
        label, rest = raw.split('=', 1)
        run_json, query_rows = rest.split(':', 1)
        specs[label] = (Path(run_json), Path(query_rows))
    return specs


def numeric(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None


def metric_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    metric: str,
) -> float | None:
    base = numeric(baseline.get(metric))
    cand = numeric(candidate.get(metric))
    if base is None or cand is None:
        return None
    return cand - base


def average(values: Iterable[float]) -> float | None:
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def average_metrics(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    return {
        metric: average(
            float(row[metric])
            for row in rows
            if isinstance(row.get(metric), int | float)
        )
        for metric in METRICS
    }


def group_by_split_source_query(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    grouped = {}
    for row in rows:
        split = row.get('split')
        source = row.get('source')
        query_id = row.get('query_id')
        if not all(isinstance(value, str) for value in (split, source, query_id)):
            continue
        grouped[(split, source, query_id)] = row
    return grouped


def source_metrics_by_split(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        split = row.get('split')
        source = row.get('source')
        if isinstance(split, str) and isinstance(source, str):
            grouped[(split, source)].append(row)
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (split, source), source_rows in sorted(grouped.items()):
        output[split][source] = {
            'metrics': average_metrics(source_rows),
            'query_count': len(source_rows),
            'unique_queries': len({row.get('query_id') for row in source_rows}),
        }
    return dict(output)


def paired_delta_summary(
    *,
    rows: list[dict[str, Any]],
    baseline_source: str,
    candidate_source: str,
    dense_source: str,
    epsilon: float,
) -> dict[str, dict[str, Any]]:
    grouped = group_by_split_source_query(rows)
    query_ids_by_split: dict[str, set[str]] = defaultdict(set)
    for split, _source, query_id in grouped:
        query_ids_by_split[split].add(query_id)

    summaries = {}
    for split, query_ids in sorted(query_ids_by_split.items()):
        paired = []
        dense_paired = []
        counters = defaultdict(int)
        examples = defaultdict(list)
        for query_id in sorted(query_ids):
            base = grouped.get((split, baseline_source, query_id))
            cand = grouped.get((split, candidate_source, query_id))
            dense = grouped.get((split, dense_source, query_id))
            if base is None or cand is None:
                continue
            deltas = {
                metric: metric_delta(base, cand, metric)
                for metric in METRICS
            }
            paired.append(deltas)
            cub_delta = deltas.get('candidate_upper_bound') or 0.0
            recall_delta = deltas.get('recall_at_100') or 0.0
            overlap_delta = deltas.get('dense_overlap_at_100') or 0.0
            if recall_delta > epsilon:
                counters['recall_gain'] += 1
                examples['recall_gain'].append((query_id, deltas))
            if cub_delta > epsilon:
                counters['cub_gain'] += 1
                examples['cub_gain'].append((query_id, deltas))
            if recall_delta > epsilon and cub_delta <= epsilon:
                counters['recall_gain_without_cub_gain'] += 1
                examples['recall_gain_without_cub_gain'].append(
                    (query_id, deltas)
                )
            if cub_delta > epsilon and recall_delta <= epsilon:
                counters['cub_gain_without_recall_gain'] += 1
            if recall_delta < -epsilon and cub_delta >= -epsilon:
                counters['recall_loss_without_cub_loss'] += 1
            if cub_delta < -epsilon:
                counters['cub_loss'] += 1
            if overlap_delta < -epsilon:
                counters['dense_overlap_loss'] += 1
            if dense is not None:
                dense_paired.append({
                    metric: metric_delta(dense, cand, metric)
                    for metric in METRICS
                })

        delta_means = {
            metric: average(
                delta[metric]
                for delta in paired
                if isinstance(delta.get(metric), int | float)
            )
            for metric in METRICS
        }
        dense_delta_means = {
            metric: average(
                delta[metric]
                for delta in dense_paired
                if isinstance(delta.get(metric), int | float)
            )
            for metric in METRICS
        }
        summaries[split] = {
            'baseline_source': baseline_source,
            'candidate_source': candidate_source,
            'candidate_vs_baseline_delta': delta_means,
            'candidate_vs_dense_delta': dense_delta_means,
            'category_counts': dict(sorted(counters.items())),
            'example_queries': {
                key: [
                    {'query_id': query_id, 'deltas': deltas}
                    for query_id, deltas in values[:5]
                ]
                for key, values in sorted(examples.items())
            },
            'matched_queries': len(paired),
        }
    return summaries


def gate_deltas(gate: dict[str, Any] | None) -> dict[str, float | None]:
    if not isinstance(gate, dict):
        return {metric: None for metric in METRICS}
    deltas = gate.get('deltas')
    if not isinstance(deltas, dict):
        return {metric: None for metric in METRICS}
    return {metric: numeric(deltas.get(metric)) for metric in METRICS}


def signal_classification(
    *,
    selected_trained_checkpoint: bool,
    trace_deltas: dict[str, float | None],
    epsilon: float,
) -> str:
    cub = trace_deltas.get('candidate_upper_bound') or 0.0
    recall = trace_deltas.get('recall_at_100') or 0.0
    overlap = trace_deltas.get('dense_overlap_at_100') or 0.0
    map_delta = trace_deltas.get('map_at_100') or 0.0
    if selected_trained_checkpoint:
        if recall > epsilon and cub <= epsilon:
            return 'selected_ranking_signal_cub_flat'
        if recall > epsilon and cub > epsilon:
            return 'selected_candidate_shape_signal'
        return 'selected_without_recall_gain'
    if cub > epsilon and recall >= -epsilon:
        return 'rejected_candidate_shape_signal'
    if recall > epsilon and cub <= epsilon:
        return 'rejected_ranking_signal_cub_flat'
    if overlap >= -epsilon and map_delta < -epsilon:
        return 'boundary_preserved_retrieval_suppressed'
    return 'rejected_no_useful_signal'


def summarize_run(
    *,
    label: str,
    run_json: Path,
    query_rows_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    run = read_json(run_json)
    rows = read_jsonl(query_rows_path)
    trace = run.get('trace') or []
    trace_entry = trace[-1] if trace else {}
    trace_gate = trace_entry.get('gate') if isinstance(trace_entry, dict) else {}
    training = run.get('training')
    if not isinstance(training, dict):
        training = {}
    selected = bool(training.get('selected_trained_checkpoint'))
    trace_deltas = gate_deltas(trace_gate)
    final_decision = run.get('decision')
    final_deltas = gate_deltas(final_decision)
    final_status = (
        final_decision.get('status')
        if isinstance(final_decision, dict)
        else None
    )
    final_failed = (
        final_decision.get('failed_checks')
        if isinstance(final_decision, dict)
        else None
    )

    return {
        'final_decision': {
            'deltas': final_deltas,
            'failed_checks': final_failed,
            'selected_epoch': (
                final_decision.get('selected_epoch')
                if isinstance(final_decision, dict)
                else None
            ),
            'status': final_status,
        },
        'final_rows_are_trained_checkpoint': selected,
        'label': label,
        'paired_delta_summary': paired_delta_summary(
            rows=rows,
            baseline_source=args.baseline_source,
            candidate_source=args.candidate_source,
            dense_source=args.dense_source,
            epsilon=args.epsilon,
        ),
        'query_rows_path': str(query_rows_path),
        'run_json': str(run_json),
        'signal_classification': signal_classification(
            selected_trained_checkpoint=selected,
            trace_deltas=trace_deltas,
            epsilon=args.epsilon,
        ),
        'source_metrics_by_split': source_metrics_by_split(rows),
        'training': {
            'best_epoch': training.get('best_epoch'),
            'best_global_step': training.get('best_global_step'),
            'selected_trained_checkpoint': selected,
        },
        'trace': {
            'deltas': trace_deltas,
            'epoch': trace_entry.get('epoch') if trace_entry else None,
            'failed_checks': (
                trace_gate.get('failed_checks')
                if isinstance(trace_gate, dict)
                else None
            ),
            'global_step': (
                trace_entry.get('global_step') if trace_entry else None
            ),
            'losses': trace_entry.get('losses') if trace_entry else None,
            'status': (
                trace_gate.get('status')
                if isinstance(trace_gate, dict)
                else None
            ),
        },
    }


def format_float(value: Any) -> str:
    if isinstance(value, int | float):
        return f'{float(value):+.8f}'
    return 'n/a'


def render_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M665 / Candidate Upper-Bound Shape Audit',
        '',
        'Status: `candidate_shape_audit_complete`',
        '',
        'M665 is a read-only audit. It does not train a model and it does not',
        'reinterpret fallback query rows as trained-checkpoint evidence.',
        '',
        '## Run-Level Gate Evidence',
        '',
        '| Run | Signal | Trained selected | Trace dCUB | Trace dR@100 | '
        'Trace dO@100 | Trace dMAP | Final status |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for label, summary in payload['runs'].items():
        trace = summary['trace']['deltas']
        lines.append(
            f'| `{label}` | `{summary["signal_classification"]}` | '
            f'{summary["training"]["selected_trained_checkpoint"]} | '
            f'{format_float(trace.get("candidate_upper_bound"))} | '
            f'{format_float(trace.get("recall_at_100"))} | '
            f'{format_float(trace.get("dense_overlap_at_100"))} | '
            f'{format_float(trace.get("map_at_100"))} | '
            f'`{summary["final_decision"]["status"]}` |'
        )

    lines.extend([
        '',
        '## Final Query-Row Split Audit',
        '',
        'Rows marked fallback-only are useful as safety baselines, not as',
        'evidence that the trained epoch improved retrieval.',
        '',
        '| Run | Split | Rows trained | Matched queries | dCUB | dR@100 | '
        'dO@100 | dMAP | Recall gain no CUB | CUB gain no Recall |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for label, summary in payload['runs'].items():
        trained_rows = summary['final_rows_are_trained_checkpoint']
        splits = summary['paired_delta_summary']
        for split, split_summary in sorted(splits.items()):
            deltas = split_summary['candidate_vs_baseline_delta']
            counts = split_summary['category_counts']
            lines.append(
                f'| `{label}` | `{split}` | {trained_rows} | '
                f'{split_summary["matched_queries"]} | '
                f'{format_float(deltas.get("candidate_upper_bound"))} | '
                f'{format_float(deltas.get("recall_at_100"))} | '
                f'{format_float(deltas.get("dense_overlap_at_100"))} | '
                f'{format_float(deltas.get("map_at_100"))} | '
                f'{counts.get("recall_gain_without_cub_gain", 0)} | '
                f'{counts.get("cub_gain_without_recall_gain", 0)} |'
            )

    lines.extend([
        '',
        '## Diagnosis',
        '',
        '1. M659 and M662 are the only runs with a trace-level CUB gain, but',
        '   both fail downstream gates: M659 loses dense overlap/MAP and M662',
        '   regresses final MAP/geometry.',
        '2. M661 is the only selected trained checkpoint with positive final',
        '   Recall@100, but its CUB delta is effectively flat. That is a',
        '   ranking/boundary movement signal, not a candidate-shape breakthrough.',
        '3. M663 increases Recall/MAP in the trace while CUB stays flat, then',
        '   fails dense overlap. M664 protects dense overlap but suppresses',
        '   Recall/MAP. This confirms the boundary-preservation weight family',
        '   is trading stability against ranking movement.',
        '',
        '## Limitation',
        '',
        'Current query rows contain per-query aggregate metrics, not per-positive',
        'ranks. This audit can separate CUB movement from ranking movement, but',
        'it cannot yet say exactly which positive document crossed rank 100.',
        '',
        '## Decision',
        '',
        'Do not continue boundary-loss weight tuning. The next useful branch is',
        'a candidate-shape objective or a per-positive rank exporter. If the next',
        'stage stays in first-stage model training, it must target CUB movement',
        'directly and gate on CUB + Recall + dense-overlap together.',
        '',
        '## Next Step',
        '',
        'M666 should export per-positive ranks for dense root, M549 target,',
        'M658/M661 candidates, and optionally BM25/P1 scorer rows. That enables',
        'hard classification into candidate miss, present-below-top100, and',
        'support-damaging swap. Training should resume only after that exporter',
        'shows whether the bottleneck is candidate generation or ranking.',
        '',
        '## Artifacts',
        '',
        f'- JSON: `{payload["artifacts"]["json"]}`',
        '',
    ])
    return '\n'.join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    run_specs = parse_run_specs(args)
    summaries = {}
    for label, (run_json, query_rows_path) in run_specs.items():
        summaries[label] = summarize_run(
            label=label,
            run_json=run_json,
            query_rows_path=query_rows_path,
            args=args,
        )
    output_dir = args.output_root / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f'{args.run_name}.json'
    report_path = args.report_root / (
        'docs/research-reports/m0600-m0699/ii42-m665-candidate-upper-bound-shape-audit-report.md'
    )
    payload = {
        'artifacts': {
            'json': str(json_path),
            'report': str(report_path),
        },
        'baseline_source': args.baseline_source,
        'candidate_source': args.candidate_source,
        'created_at_unix': time.time(),
        'epsilon': args.epsilon,
        'runs': summaries,
        'schema': 'm665_candidate_upper_bound_shape_audit_v1',
    }
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(payload) + '\n', encoding='utf-8')
    return payload


def main() -> None:
    args = parse_args()
    payload = run(args)
    print(json.dumps({
        'json': payload['artifacts']['json'],
        'report': payload['artifacts']['report'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
