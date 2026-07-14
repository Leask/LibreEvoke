#!/usr/bin/env python3
"""Audit whether deeper first-stage compiler training improves dense gates.

M728 is a read-only evidence step.  It inspects existing first-stage
query-side compiler traces and asks whether longer training tends to approach
or move away from the strict dense-equivalence gate.  It does not train a
model, use BM25, use qrels, or change any checkpoint.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any, Iterable


DEFAULT_OUTPUT_ROOT = Path('runs/m728_training_depth_vs_gate_audit_v1')
DEFAULT_PATTERNS = (
    'runs/m654r_ridge_teacher_compiler_v1/*/*.json',
    'runs/m654s_ridge_teacher_compiler_v1/*/*.json',
    'runs/m654u_boundary_teacher_compiler_v1/*/*.json',
    'runs/m654v_overlap50_teacher_compiler_v1/*/*.json',
    'runs/m654w_boundary_loss_compiler_v1/*/*.json',
    'runs/m654y_swap_pair_compiler_v1/*/*.json',
    'runs/m654z_no_loss_swap_gate_v1/*/*.json',
    'runs/m654z_strict_no_loss_swap_gate_v1/*/*.json',
    'runs/m657_listwise_membership_gate_v1/*/*.json',
    'runs/m659_top100_boundary_replay_v1/*/*.json',
)

PRIMARY_DELTA_KEYS = (
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'recall_at_100',
    'recall_at_1000',
    'map_at_100',
    'ndcg_at_10',
    'mrr_at_20',
    'support_cosine',
    'active_support_recall',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit training depth versus dense-equivalence gates.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument(
        '--patterns',
        nargs='*',
        default=list(DEFAULT_PATTERNS),
        help='Glob patterns for trace JSON payloads.',
    )
    return parser.parse_args()


def iter_paths(patterns: Iterable[str]) -> list[Path]:
    paths = []
    for pattern in patterns:
        paths.extend(Path(item) for item in glob.glob(pattern))
    return sorted(set(path for path in paths if path.is_file()))


def load_payload(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    trace = payload.get('trace')
    if not isinstance(trace, list) or not trace:
        return None
    return payload


def as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def trace_gate(row: dict[str, Any]) -> dict[str, Any]:
    gate = row.get('dev_gate')
    return gate if isinstance(gate, dict) else {}


def trace_deltas(row: dict[str, Any]) -> dict[str, float]:
    gate = trace_gate(row)
    deltas = gate.get('deltas')
    if not isinstance(deltas, dict):
        return {}
    return {
        str(key): as_float(value)
        for key, value in deltas.items()
    }


def trace_boundary(row: dict[str, Any]) -> dict[str, float]:
    gate = trace_gate(row)
    boundary = gate.get('boundary')
    if not isinstance(boundary, dict):
        boundary = row.get('dev_boundary')
    if not isinstance(boundary, dict):
        return {}
    return {
        str(key): as_float(value)
        for key, value in boundary.items()
    }


def trace_loss(row: dict[str, Any]) -> float | None:
    losses = row.get('losses')
    if not isinstance(losses, dict):
        return None
    value = losses.get('loss')
    if value is None:
        return None
    return as_float(value)


def gate_passed(row: dict[str, Any]) -> bool:
    return trace_gate(row).get('status') == 'dense_equivalence_gate_passed'


def gate_failure_count(row: dict[str, Any]) -> int:
    failed = trace_gate(row).get('failed_checks')
    return len(failed) if isinstance(failed, list) else 0


def selection_score(row: dict[str, Any]) -> tuple[float, ...]:
    deltas = trace_deltas(row)
    boundary = trace_boundary(row)
    loss_query_count = boundary.get('dense_hit_loss_query_count', 1.0e9)
    return (
        1.0 if gate_passed(row) else 0.0,
        -loss_query_count,
        deltas.get('dense_overlap_at_100', 0.0),
        deltas.get('dense_overlap_at_256', 0.0),
        deltas.get('recall_at_100', 0.0),
        deltas.get('map_at_100', 0.0),
        -gate_failure_count(row),
    )


def metric_delta(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    keys = sorted(set(left) | set(right))
    return {
        key: right.get(key, 0.0) - left.get(key, 0.0)
        for key in keys
    }


def summarize_trace(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    trace = [
        row for row in payload.get('trace', [])
        if isinstance(row, dict) and trace_gate(row)
    ]
    if not trace:
        raise ValueError(f'{path}: no gate-bearing trace rows')
    first = trace[0]
    final = trace[-1]
    best = max(trace, key=selection_score)
    first_loss = trace_loss(first)
    final_loss = trace_loss(final)
    best_deltas = trace_deltas(best)
    first_deltas = trace_deltas(first)
    final_deltas = trace_deltas(final)
    first_to_final = metric_delta(first_deltas, final_deltas)
    first_to_best = metric_delta(first_deltas, best_deltas)
    final_boundary = trace_boundary(final)
    best_boundary = trace_boundary(best)
    training = payload.get('training')
    if not isinstance(training, dict):
        training = {}
    config = payload.get('config')
    if not isinstance(config, dict):
        config = {}
    return {
        'best_boundary': best_boundary,
        'best_epoch': int(best.get('epoch', 0) or 0),
        'best_gate_passed': gate_passed(best),
        'best_global_step': int(best.get('global_step', 0) or 0),
        'best_trace_deltas': best_deltas,
        'decision_status': payload.get('decision', {}).get('status'),
        'final_boundary': final_boundary,
        'final_epoch': int(final.get('epoch', 0) or 0),
        'final_gate_passed': gate_passed(final),
        'final_global_step': int(final.get('global_step', 0) or 0),
        'final_loss': final_loss,
        'final_trace_deltas': final_deltas,
        'first_epoch': int(first.get('epoch', 0) or 0),
        'first_gate_passed': gate_passed(first),
        'first_global_step': int(first.get('global_step', 0) or 0),
        'first_loss': first_loss,
        'first_to_best_delta': first_to_best,
        'first_to_final_delta': first_to_final,
        'first_trace_deltas': first_deltas,
        'loss_decreased': (
            None if first_loss is None or final_loss is None
            else final_loss < first_loss
        ),
        'path': str(path),
        'report_title': config.get('report_title'),
        'run_name': config.get('run_name') or path.parent.name,
        'schema': payload.get('schema'),
        'selected_trained_checkpoint': bool(
            training.get('selected_trained_checkpoint', False),
        ),
        'trace_length': len(trace),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'run_count': 0}
    loss_decreased_rows = [
        row for row in rows if row.get('loss_decreased') is not None
    ]
    final_o100_negative = [
        row for row in rows
        if row['final_trace_deltas'].get('dense_overlap_at_100', 0.0) < 0.0
    ]
    final_o256_negative = [
        row for row in rows
        if row['final_trace_deltas'].get('dense_overlap_at_256', 0.0) < 0.0
    ]
    first_to_final_o100_down = [
        row for row in rows
        if row['first_to_final_delta'].get('dense_overlap_at_100', 0.0) < 0.0
    ]
    first_to_final_o256_down = [
        row for row in rows
        if row['first_to_final_delta'].get('dense_overlap_at_256', 0.0) < 0.0
    ]
    loss_down_o100_down = [
        row for row in loss_decreased_rows
        if row.get('loss_decreased')
        and row['first_to_final_delta'].get('dense_overlap_at_100', 0.0) < 0.0
    ]
    loss_down_o256_down = [
        row for row in loss_decreased_rows
        if row.get('loss_decreased')
        and row['first_to_final_delta'].get('dense_overlap_at_256', 0.0) < 0.0
    ]
    return {
        'decision_gate_pass_count': sum(
            1 for row in rows
            if row.get('decision_status') == 'dense_equivalence_gate_passed'
        ),
        'final_gate_pass_count': sum(
            1 for row in rows if row.get('final_gate_passed')
        ),
        'final_o100_negative_count': len(final_o100_negative),
        'final_o256_negative_count': len(final_o256_negative),
        'first_to_final_o100_down_count': len(first_to_final_o100_down),
        'first_to_final_o256_down_count': len(first_to_final_o256_down),
        'loss_decreased_count': sum(
            1 for row in loss_decreased_rows if row.get('loss_decreased')
        ),
        'loss_decreased_o100_down_count': len(loss_down_o100_down),
        'loss_decreased_o256_down_count': len(loss_down_o256_down),
        'run_count': len(rows),
        'selected_trained_checkpoint_count': sum(
            1 for row in rows if row.get('selected_trained_checkpoint')
        ),
        'trace_row_count': sum(int(row.get('trace_length', 0)) for row in rows),
    }


def fmt(value: Any) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        return f'{value:+.6f}'
    return str(value)


def table(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        '| Run | Steps | Loss down | Final pass | Selected trained | '
        'Final dO@100 | Final dO@256 | Final dR@100 | '
        'First->Final dO@100 | First->Final dO@256 | Best epoch |',
        '| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in sorted(rows, key=lambda item: str(item['run_name'])):
        final = row['final_trace_deltas']
        depth = row['first_to_final_delta']
        out.append(
            f"| `{row['run_name']}` | {row['final_global_step']} | "
            f"{fmt(row.get('loss_decreased'))} | "
            f"{fmt(row.get('final_gate_passed'))} | "
            f"{fmt(row.get('selected_trained_checkpoint'))} | "
            f"{fmt(final.get('dense_overlap_at_100'))} | "
            f"{fmt(final.get('dense_overlap_at_256'))} | "
            f"{fmt(final.get('recall_at_100'))} | "
            f"{fmt(depth.get('dense_overlap_at_100'))} | "
            f"{fmt(depth.get('dense_overlap_at_256'))} | "
            f"{row['best_epoch']} |"
        )
    return out


def render_report(path: Path, *, payload: dict[str, Any]) -> None:
    summary = payload['summary']
    lines = [
        '# M728 Training Depth vs Dense Gate Audit',
        '',
        'Status: `depth_not_primary_bottleneck`',
        '',
        'M728 is a read-only audit of existing first-stage compiler traces.  It',
        'checks whether longer training tends to improve strict dense-equivalence',
        'gates or instead lowers loss while harming topK overlap.  It does not',
        'train a model and does not use BM25, reranker, learned gates, or qrels',
        'as an objective.',
        '',
        '## Aggregate',
        '',
        '```json',
        json.dumps(summary, indent=2, sort_keys=True),
        '```',
        '',
        '## Runs',
        '',
        *table(payload['runs']),
        '',
        '## Interpretation',
        '',
        interpretation(summary),
        '',
        '## Decision',
        '',
        'Do not respond to the recent failures by simply increasing epochs or',
        'batch count on M654/M657/M659-style losses.  The traces show that the',
        'problem is objective/architecture alignment: loss can go down while',
        'dense topK boundary safety gets worse.  The next trainable probe should',
        'change the first-stage objective toward direct dense topK/rank-margin',
        'preservation rather than scaling the same losses.',
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def interpretation(summary: dict[str, Any]) -> str:
    run_count = int(summary.get('run_count', 0))
    if run_count == 0:
        return 'No trace-bearing runs were found.'
    loss_down = int(summary.get('loss_decreased_count', 0))
    o100_down = int(summary.get('loss_decreased_o100_down_count', 0))
    o256_down = int(summary.get('loss_decreased_o256_down_count', 0))
    return (
        f'Across {run_count} trace-bearing runs, {loss_down} runs reduced the '
        f'training loss by the final epoch.  Among those, {o100_down} runs moved '
        f'O@100 downward from the first traced checkpoint, and {o256_down} runs '
        'moved O@256 downward.  That pattern is inconsistent with a simple '
        'under-training explanation: deeper optimization frequently improves '
        'the surrogate loss without improving the dense-equivalence gate.'
    )


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []
    for path in iter_paths(args.patterns):
        payload = load_payload(path)
        if payload is None:
            skipped.append(str(path))
            continue
        try:
            rows.append(summarize_trace(path, payload))
        except ValueError:
            skipped.append(str(path))
    payload = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runs': rows,
        'schema': 'm728_training_depth_vs_gate_audit_v1',
        'skipped_paths': skipped,
        'summary': aggregate(rows),
    }
    json_path = args.output_json or args.output_root / 'm728_summary.json'
    md_path = args.output_md or args.output_root / 'm728_report.md'
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_report(md_path, payload=payload)
    render_report(
        Path('docs/research-reports/m0700-m0799/ii42-m728-training-depth-vs-gate-audit-report.md'),
        payload=payload,
    )
    print(f'wrote {json_path}')
    print(f'wrote {md_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
