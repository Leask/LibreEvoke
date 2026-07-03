#!/usr/bin/env python3
"""M549U.0 canonical teacher audit.

M549U starts by locking the deterministic first-stage target before any model
training:

    exact dense -> tail768_1p025625 -> dense-equivalent posting surface

This script reuses the M549 evaluator and fixes the canonical transform.  A
passing run proves that the teacher target still reproduces the M549 broad10
surface before we push it back into a model-side output compiler/head.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import research_sae_m549_piecewise_monotonic_frontier as m549
from research_sae_m393_mteb_tail_bm25_eval import DEFAULT_SHARED_ROOT


DEFAULT_OUTPUT_ROOT = Path('/tmp/ii42-m549u-teacher-audit')
DEFAULT_TASKS = m549.DEFAULT_TASKS
CANONICAL_SOURCE = 'tail768_1p025625'
CANONICAL_TRANSFORM = f'{CANONICAL_SOURCE}=tail:768:1.02562527'
EXPECTED = {
    'delta_map_at_100_vs_exact': 0.00010,
    'delta_mrr_at_20_vs_exact': 0.00016,
    'delta_ndcg_at_10_vs_exact': 0.00015,
    'delta_recall_at_100_vs_exact': -0.00001,
    'dense_overlap_at_100': 0.99525,
    'teacher_kl_relative_improvement_vs_exact': 0.0332,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M549U.0 canonical teacher audit.',
    )
    parser.add_argument('--shared-root', type=Path, default=DEFAULT_SHARED_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--query-batch-size', type=int, default=32)
    parser.add_argument('--doc-limit', type=int, default=0)
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--seed', type=int, default=549)
    parser.add_argument('--transform-block-size', type=int, default=4096)
    parser.add_argument('--teacher-sample-rows', type=int, default=2048)
    parser.add_argument('--active-dims', type=int, default=128)
    parser.add_argument('--support-prefix', type=int, default=512)
    parser.add_argument('--support-temperature', type=float, default=0.01)
    parser.add_argument('--max-recall-drop', type=float, default=0.0003)
    parser.add_argument('--min-overlap-at-100', type=float, default=0.994)
    parser.add_argument('--active-drop-tolerance', type=float, default=0.0)
    parser.add_argument('--support-drop-tolerance', type=float, default=0.0005)
    parser.add_argument('--metric-tolerance', type=float, default=0.00025)
    parser.add_argument('--overlap-tolerance', type=float, default=0.00030)
    parser.add_argument('--kl-relative-tolerance', type=float, default=0.002)
    parser.add_argument(
        '--compressed-baselines',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--strict',
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        '--json-name',
        default='m549u_teacher_audit_seed549.json',
    )
    parser.add_argument(
        '--report-name',
        default='m549u_teacher_audit_seed549.md',
    )
    args = parser.parse_args()
    args.transforms = CANONICAL_TRANSFORM
    return args


def metric_delta(
    macro: dict[str, Any],
    *,
    metric: str,
    source: str,
) -> float:
    exact = macro['exact_dense']
    candidate = macro[source]
    return round(float(candidate[metric]) - float(exact[metric]), 5)


def build_audit(
    macro: dict[str, Any],
    selected: dict[str, Any] | None,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    candidate = macro.get(CANONICAL_SOURCE)
    if candidate is None:
        return {
            'checks': {'candidate_present': False},
            'pass': False,
            'selected_source': selected.get('source') if selected else None,
        }
    measured = {
        'delta_map_at_100_vs_exact': metric_delta(
            macro,
            metric='map_at_100',
            source=CANONICAL_SOURCE,
        ),
        'delta_mrr_at_20_vs_exact': metric_delta(
            macro,
            metric='mrr_at_20',
            source=CANONICAL_SOURCE,
        ),
        'delta_ndcg_at_10_vs_exact': float(
            candidate['delta_ndcg_at_10_vs_exact'],
        ),
        'delta_recall_at_100_vs_exact': float(
            candidate['delta_recall_at_100_vs_exact'],
        ),
        'dense_overlap_at_100': float(candidate['dense_overlap_at_100']),
        'teacher_kl_relative_improvement_vs_exact': float(
            candidate['teacher_kl_relative_improvement_vs_exact'],
        ),
    }
    checks = {
        'candidate_present': True,
        'gate_pass': bool(candidate.get('overall_gate_ok')),
        'selected_is_canonical': (
            selected is not None
            and selected.get('source') == CANONICAL_SOURCE
        ),
    }
    for name, expected in EXPECTED.items():
        if name == 'dense_overlap_at_100':
            tolerance = args.overlap_tolerance
        elif name == 'teacher_kl_relative_improvement_vs_exact':
            tolerance = args.kl_relative_tolerance
        else:
            tolerance = args.metric_tolerance
        checks[f'{name}_matches'] = (
            abs(float(measured[name]) - float(expected)) <= tolerance
        )
    return {
        'checks': checks,
        'expected': EXPECTED,
        'measured': measured,
        'pass': all(checks.values()),
        'selected_source': selected.get('source') if selected else None,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    macro = payload['summary']['source_macro']
    audit = payload['summary']['audit']
    candidate = macro.get(CANONICAL_SOURCE, {})
    exact = macro.get('exact_dense', {})
    lines = [
        '# M549U.0 Teacher Audit',
        '',
        'This locks the first-stage M549U target before any model training.',
        'The only transform under audit is:',
        '',
        f'```text\n{CANONICAL_TRANSFORM}\n```',
        '',
        '## Verdict',
        '',
        f"- Pass: `{audit['pass']}`",
        f"- Selected source: `{audit.get('selected_source')}`",
        f"- Gate pass: `{candidate.get('overall_gate_ok', False)}`",
        '',
        '## Canonical Macro',
        '',
        '| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | KL Rel |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for source in ['exact_dense', 'row_int8', CANONICAL_SOURCE]:
        row = macro.get(source)
        if not row:
            continue
        lines.append(
            f'| `{source}` | {row["ndcg_at_10"]:.5f} | '
            f'{row["map_at_100"]:.5f} | {row["recall_at_100"]:.5f} | '
            f'{row["mrr_at_20"]:.5f} | '
            f'{row["dense_overlap_at_100"]:.5f} | '
            f'{row["teacher_kl_relative_improvement_vs_exact"]:.2%} |',
        )
    if exact and candidate:
        lines.extend([
            '',
            '## Deltas Vs Exact Dense',
            '',
            '| Metric | Measured | Expected |',
            '| --- | ---: | ---: |',
        ])
        measured = audit.get('measured', {})
        expected = audit.get('expected', {})
        for name in EXPECTED:
            lines.append(
                f'| `{name}` | {measured.get(name, 0.0):.5f} | '
                f'{expected.get(name, 0.0):.5f} |',
            )
    lines.extend([
        '',
        '## Checks',
        '',
        '| Check | Pass |',
        '| --- | --- |',
    ])
    for name, passed in audit.get('checks', {}).items():
        lines.append(f'| `{name}` | `{passed}` |')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    tasks = m549.parse_csv(args.tasks)
    units = [
        m549.run_task(root, args=args)
        for root in m549.resolve_task_roots(
            args.tasks,
            shared_root=args.shared_root,
        )
    ]
    macro = m549.summarize_sources(units, args=args)
    selected = m549.select_candidate(macro)
    audit = build_audit(macro, selected, args=args)
    return {
        'config': {
            'active_dims': int(args.active_dims),
            'active_drop_tolerance': float(args.active_drop_tolerance),
            'compressed_baselines': bool(args.compressed_baselines),
            'doc_limit': int(args.doc_limit),
            'max_recall_drop': float(args.max_recall_drop),
            'metric_tolerance': float(args.metric_tolerance),
            'kl_relative_tolerance': float(args.kl_relative_tolerance),
            'min_overlap_at_100': float(args.min_overlap_at_100),
            'overlap_tolerance': float(args.overlap_tolerance),
            'query_batch_size': int(args.query_batch_size),
            'query_limit': int(args.query_limit),
            'seed': int(args.seed),
            'shared_root': str(args.shared_root),
            'support_drop_tolerance': float(args.support_drop_tolerance),
            'support_prefix': int(args.support_prefix),
            'support_temperature': float(args.support_temperature),
            'tasks': tasks,
            'teacher_sample_rows': int(args.teacher_sample_rows),
            'top_k': int(args.top_k),
            'transform_block_size': int(args.transform_block_size),
            'transforms': args.transforms,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'summary': {
            'audit': audit,
            'selected_candidate': selected,
            'source_macro': macro,
        },
        'units': units,
    }


def main(argv: Sequence[str] | None = None) -> int:
    del argv
    args = parse_args()
    payload = run(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / args.json_name
    report_path = args.output_root / args.report_name
    m549.write_json(json_path, payload)
    render_markdown(report_path, payload)
    m549.log(f'wrote {json_path}')
    m549.log(f'wrote {report_path}')
    if args.strict and not payload['summary']['audit']['pass']:
        m549.log('strict audit failed')
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
