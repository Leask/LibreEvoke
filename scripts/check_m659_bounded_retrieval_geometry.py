#!/usr/bin/env python3
"""Check geometry floors for a M659 retrieval-trained compiler.

M659 starts from a M658 support-geometry checkpoint and adds bounded retrieval
pressure.  This checker compares the trained checkpoint against the M658
baseline on the same root rows.  Retrieval gains are not acceptable if these
floors regress.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_m393_mteb_tail_bm25_eval import DEFAULT_SHARED_ROOT
from research_sae_m393_mteb_tail_bm25_eval import write_json
from research_sae_m549u_official_root_compiler import DEFAULT_TASKS
from research_sae_m549u_official_root_compiler import evaluate
from research_sae_m549u_official_root_compiler import load_tasks
from train_m636_retrieval_constrained_compiler import load_checkpoint_compiler


FLOOR_KEYS = (
    'doc_active_recall',
    'query_active_recall',
    'doc_support_cosine',
    'query_support_cosine',
    'top100_overlap_dense',
    'top100_overlap_m549',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Check M659 geometry floor versus M658 baseline.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--baseline-checkpoint', type=Path, required=True)
    parser.add_argument('--candidate-checkpoint', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--report-path', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--active-tie-tolerance', type=float, default=1.0e-6)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--top-k-values', default='10,50,100')
    parser.add_argument('--max-doc-rows-per-task', type=int, default=3000)
    parser.add_argument('--eval-doc-rows', type=int, default=512)
    parser.add_argument('--eval-query-rows', type=int, default=64)
    parser.add_argument('--project-batch-size', type=int, default=1024)
    parser.add_argument('--floor-tolerance', type=float, default=1.0e-6)
    parser.add_argument('--probe-name', default='M659 Bounded Retrieval')
    parser.add_argument('--schema-name',
                        default='m659_bounded_retrieval_geometry_gate_v1')
    parser.add_argument('--seed', type=int, default=6591)
    return parser.parse_args()


def metric_delta(
    *,
    baseline: dict[str, float],
    candidate: dict[str, float],
    key: str,
) -> float:
    return float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))


def build_decision(
    *,
    baseline: dict[str, float],
    candidate: dict[str, float],
    tolerance: float,
) -> dict[str, Any]:
    deltas = {
        key: metric_delta(
            baseline=baseline,
            candidate=candidate,
            key=key,
        )
        for key in sorted(set(baseline) | set(candidate))
    }
    checks = {
        key: deltas.get(key, 0.0) >= -tolerance
        for key in FLOOR_KEYS
    }
    failed = [key for key, passed in checks.items() if not passed]
    return {
        'checks': {f'floor_{key}': value for key, value in checks.items()},
        'deltas': deltas,
        'failed_checks': [f'floor_{key}' for key in failed],
        'floor_tolerance': tolerance,
        'status': (
            'geometry_floor_passed'
            if not failed
            else 'geometry_floor_failed'
        ),
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    decision = payload['decision']
    probe_name = payload['config'].get('probe_name', 'M659 Bounded Retrieval')
    lines = [
        f'# {probe_name} Geometry Gate',
        '',
        f"Status: `{decision['status']}`",
        '',
        '## Macro Deltas',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key, value in sorted(decision['deltas'].items()):
        lines.append(f'| `{key}` | {float(value):+.8f} |')
    lines.extend([
        '',
        '## Checks',
        '',
        '| Check | Pass |',
        '| --- | --- |',
    ])
    for key, value in sorted(decision['checks'].items()):
        lines.append(f'| `{key}` | `{bool(value)}` |')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    device = torch.device(args.device)
    tasks = load_tasks(args)
    dense_dims = int(tasks[0].doc_root.shape[1])
    baseline = load_checkpoint_compiler(
        args.baseline_checkpoint,
        dense_dims=dense_dims,
        device=device,
    )
    candidate = load_checkpoint_compiler(
        args.candidate_checkpoint,
        dense_dims=dense_dims,
        device=device,
    )
    baseline_summary, baseline_units = evaluate(
        tasks,
        args=args,
        compiler=baseline,
        device=device,
    )
    candidate_summary, candidate_units = evaluate(
        tasks,
        args=args,
        compiler=candidate,
        device=device,
    )
    decision = build_decision(
        baseline=baseline_summary,
        candidate=candidate_summary,
        tolerance=args.floor_tolerance,
    )
    payload = {
        'baseline_summary': {
            key: round(float(value), 8)
            for key, value in baseline_summary.items()
        },
        'baseline_units': baseline_units,
        'candidate_summary': {
            key: round(float(value), 8)
            for key, value in candidate_summary.items()
        },
        'candidate_units': candidate_units,
        'config': {
            'baseline_checkpoint': str(args.baseline_checkpoint),
            'candidate_checkpoint': str(args.candidate_checkpoint),
            'probe_name': args.probe_name,
            'shared_root': str(args.shared_root),
            'tasks': [task.task for task in tasks],
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'decision': decision,
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'schema': args.schema_name,
    }
    write_json(args.output_json, payload)
    render_report(args.report_path, payload)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
