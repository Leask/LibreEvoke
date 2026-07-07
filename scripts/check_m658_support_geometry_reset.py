#!/usr/bin/env python3
"""Check M658 support-geometry compiler-reset outputs.

M658 reuses the audited M549U official-root compiler trainer.  This checker is
the stricter milestone gate: it rejects epoch-0 fallbacks and any compiler that
improves soft fit while regressing hard support geometry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


FLOOR_KEYS = (
    'doc_active_recall',
    'query_active_recall',
    'doc_support_cosine',
    'query_support_cosine',
    'top100_overlap_dense',
    'top100_overlap_m549',
)

IMPROVEMENT_KEYS = (
    'doc_support_kl',
    'query_support_kl',
    'score_pearson_m549',
    'top100_overlap_m549',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Gate a M658 support-geometry compiler-reset JSON.',
    )
    parser.add_argument('--input-json', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--report-path', type=Path, required=True)
    parser.add_argument('--floor-tolerance', type=float, default=1.0e-7)
    parser.add_argument('--improvement-tolerance', type=float, default=1.0e-7)
    parser.add_argument(
        '--allow-epoch0',
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f'expected JSON object: {path}')
    return payload


def metric_delta(
    *,
    final: dict[str, float],
    initial: dict[str, float],
    key: str,
) -> float:
    return float(final.get(key, 0.0)) - float(initial.get(key, 0.0))


def floor_checks(
    *,
    final: dict[str, float],
    initial: dict[str, float],
    tolerance: float,
) -> dict[str, bool]:
    return {
        key: metric_delta(final=final, initial=initial, key=key) >= -tolerance
        for key in FLOOR_KEYS
    }


def improvement_checks(
    *,
    final: dict[str, float],
    initial: dict[str, float],
    tolerance: float,
) -> dict[str, bool]:
    checks = {}
    for key in IMPROVEMENT_KEYS:
        delta = metric_delta(final=final, initial=initial, key=key)
        if key.endswith('_kl'):
            checks[key] = delta <= -tolerance
        else:
            checks[key] = delta >= tolerance
    return checks


def build_decision(
    payload: dict[str, Any],
    *,
    allow_epoch0: bool,
    floor_tolerance: float,
    improvement_tolerance: float,
) -> dict[str, Any]:
    initial = {
        key: float(value)
        for key, value in payload.get('initial_summary', {}).items()
    }
    final = {
        key: float(value)
        for key, value in payload.get('summary', {}).items()
    }
    training = payload.get('training', {})
    best_epoch = int(training.get('best_epoch', 0))
    best_step = int(training.get('best_global_step', 0))
    trained_selected = allow_epoch0 or best_epoch > 0 or best_step > 0
    floors = floor_checks(
        final=final,
        initial=initial,
        tolerance=floor_tolerance,
    )
    improvements = improvement_checks(
        final=final,
        initial=initial,
        tolerance=improvement_tolerance,
    )
    deltas = {
        key: metric_delta(final=final, initial=initial, key=key)
        for key in sorted(set(FLOOR_KEYS) | set(IMPROVEMENT_KEYS))
    }
    hard_checks = {
        'trained_checkpoint_selected': bool(trained_selected),
        'any_positive_fit_signal': any(improvements.values()),
        **{f'floor_{key}': value for key, value in floors.items()},
    }
    failed = [key for key, value in hard_checks.items() if not value]
    floor_failed = [key for key, value in floors.items() if not value]
    if not trained_selected:
        status = 'support_geometry_epoch0_fallback'
    elif floor_failed:
        status = 'support_geometry_floor_failed'
    elif not any(improvements.values()):
        status = 'support_geometry_no_positive_signal'
    else:
        status = 'support_geometry_gate_passed'
    return {
        'best_epoch': best_epoch,
        'best_global_step': best_step,
        'checks': hard_checks,
        'deltas': deltas,
        'failed_checks': failed,
        'floor_tolerance': floor_tolerance,
        'improvement_tolerance': improvement_tolerance,
        'signals': {
            f'improve_{key}': value
            for key, value in improvements.items()
        },
        'source_json': str(payload.get('artifacts', {}).get('compiler_checkpoint', '')),
        'status': status,
    }


def render_report(path: Path, decision: dict[str, Any]) -> None:
    lines = [
        '# M658 Support-Geometry Compiler Reset Gate',
        '',
        f"Status: `{decision['status']}`",
        '',
        f"- Best epoch: `{decision['best_epoch']}`",
        f"- Best global step: `{decision['best_global_step']}`",
        '',
        '## Metric Deltas',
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
    lines.extend([
        '',
        '## Improvement Signals',
        '',
        '| Signal | Present |',
        '| --- | --- |',
    ])
    for key, value in sorted(decision.get('signals', {}).items()):
        lines.append(f'| `{key}` | `{bool(value)}` |')
    if decision['failed_checks']:
        lines.extend([
            '',
            '## Failed Checks',
            '',
        ])
        for key in decision['failed_checks']:
            lines.append(f'- `{key}`')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = load_json(args.input_json)
    decision = build_decision(
        payload,
        allow_epoch0=args.allow_epoch0,
        floor_tolerance=args.floor_tolerance,
        improvement_tolerance=args.improvement_tolerance,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(decision, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_report(args.report_path, decision)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
