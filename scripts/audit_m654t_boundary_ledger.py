#!/usr/bin/env python3
"""Build an M654T query-boundary ledger from M654S run artifacts.

M654S showed a narrow movement window: one scale can pass the dev
dense-equivalence gate but fail held-out O@100, while nearby scales fail O@256,
Recall, or support.  This audit summarizes that tradeoff at query level before
launching another training objective.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_RUNS = (
    Path(
        'runs/m654s_ridge_teacher_compiler_v1/'
        'm654s_canary_ridge01_s001_seed6543/'
        'm654s_canary_ridge01_s001_seed6543.json',
    ),
    Path(
        'runs/m654s_ridge_teacher_compiler_v1/'
        'm654s_canary_ridge01_s0001_seed6543/'
        'm654s_canary_ridge01_s0001_seed6543.json',
    ),
    Path(
        'runs/m654s_ridge_teacher_compiler_v1/'
        'm654s_canary_ridge01_s00005_seed6543/'
        'm654s_canary_ridge01_s00005_seed6543.json',
    ),
)
DEFAULT_OUTPUT_ROOT = Path('runs/m654t_boundary_ledger_v1')


METRICS = (
    'candidate_upper_bound',
    'dense_overlap_at_100',
    'dense_overlap_at_256',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M654S query-level boundary tradeoffs.',
    )
    parser.add_argument('--run-json', action='append', type=Path)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--root-report', type=Path,
                        default=Path('docs/research-reports/m0600-m0699/ii42-m654t-boundary-ledger-report.md'))
    parser.add_argument('--candidate-source', default='m654s_ridge_teacher')
    parser.add_argument('--baseline-source', default='p1_native')
    parser.add_argument('--report-title', default='M654T Boundary Ledger')
    parser.add_argument('--route-name', default='M654S')
    parser.add_argument('--interpretation', default=(
        'The safe transfer window is narrow.  Scale 0.001 can pass dev '
        'but fails held-out O@100, while neighboring scales either fail '
        'O@256 or spend Recall/support.  The next objective needs an '
        'explicit boundary no-loss teacher instead of another scale sweep.'
    ))
    parser.add_argument('--next-step', default=(
        'Build M654U as a boundary-constrained teacher: accept only '
        'per-query teacher deltas that preserve dense top100 before '
        'attempting O@256 or score-distribution improvements.'
    ))
    parser.add_argument('--tolerance', type=float, default=1.0e-12)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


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
                raise ValueError(f'{path}:{line_no}: expected object row')
            yield row


def metric_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in METRICS
    }


def sign(value: float, *, tolerance: float) -> str:
    if value > tolerance:
        return 'gain'
    if value < -tolerance:
        return 'loss'
    return 'flat'


def boundary_class(delta: dict[str, float], *, tolerance: float) -> str:
    o100 = sign(delta['dense_overlap_at_100'], tolerance=tolerance)
    o256 = sign(delta['dense_overlap_at_256'], tolerance=tolerance)
    recall = sign(delta['recall_at_100'], tolerance=tolerance)
    cub = sign(delta['candidate_upper_bound'], tolerance=tolerance)
    if o100 == 'loss' and o256 == 'gain':
        return 'o100_loss_o256_gain'
    if o100 == 'gain' and o256 == 'loss':
        return 'o100_gain_o256_loss'
    if o100 == 'gain' and o256 == 'gain':
        return 'overlap_both_gain'
    if o100 == 'loss' and o256 == 'loss':
        return 'overlap_both_loss'
    if recall == 'loss':
        return 'recall_loss'
    if cub == 'loss':
        return 'cub_loss'
    if o100 == 'flat' and o256 == 'gain':
        return 'tail_gain_head_flat'
    if o100 == 'gain' and o256 == 'flat':
        return 'head_gain_tail_flat'
    if o100 == 'flat' and o256 == 'flat':
        return 'no_overlap_movement'
    return f'o100_{o100}_o256_{o256}'


def load_rows_by_query(
    path: Path,
    *,
    baseline_source: str,
    candidate_source: str,
) -> dict[tuple[str, str, str], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in iter_jsonl(path):
        source = str(row['source'])
        if source not in {baseline_source, candidate_source}:
            continue
        key = (str(row['split']), str(row['dataset']), str(row['query_id']))
        grouped[key][source] = row
    return grouped


def summarize_run(
    run_json: Path,
    *,
    baseline_source: str,
    candidate_source: str,
    tolerance: float,
) -> dict[str, Any]:
    payload = read_json(run_json)
    query_rows_path = Path(payload['artifacts']['query_rows'])
    grouped = load_rows_by_query(
        query_rows_path,
        baseline_source=baseline_source,
        candidate_source=candidate_source,
    )
    rows = []
    missing = 0
    for key, by_source in sorted(grouped.items()):
        baseline = by_source.get(baseline_source)
        candidate = by_source.get(candidate_source)
        if baseline is None or candidate is None:
            missing += 1
            continue
        delta = metric_delta(baseline, candidate)
        split, dataset, query_id = key
        rows.append({
            'boundary_class': boundary_class(delta, tolerance=tolerance),
            'dataset': dataset,
            'delta': delta,
            'query_id': query_id,
            'split': split,
        })
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row['split']].append(row)
        by_dataset[row['dataset']].append(row)
    return {
        'decision': payload['decision'],
        'example_counts': payload.get('example_counts', {}),
        'missing_pairs': missing,
        'query_rows': rows,
        'run_json': str(run_json),
        'run_name': str(payload['config']['run_name']),
        'summary_by_dataset': {
            key: summarize_rows(values)
            for key, values in sorted(by_dataset.items())
        },
        'summary_by_split': {
            key: summarize_rows(values)
            for key, values in sorted(by_split.items())
        },
        'training': payload['training'],
    }


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row['boundary_class']) for row in rows)
    deltas = {
        metric: [float(row['delta'][metric]) for row in rows]
        for metric in METRICS
    }
    return {
        'boundary_class_counts': dict(sorted(counts.items())),
        'mean_delta': {
            metric: mean(values)
            for metric, values in deltas.items()
        },
        'rows': len(rows),
    }


def render_report(path: Path, payload: dict[str, Any]) -> None:
    route_name = str(payload.get('config', {}).get('route_name', 'M654S'))
    lines = [
        f"# {payload.get('config', {}).get('report_title', 'M654T Boundary Ledger')}",
        '',
        f"Status: `{payload['status']}`",
        '',
        f'M654T audits query-level boundary movement for {route_name} runs.',
        'It does not train a model and does not use BM25, rerankers, learned',
        'gates, or qrels-driven objectives.',
        '',
        'This ledger summarizes the selected checkpoint query rows.  For runs',
        'where no trained checkpoint passed dev, the selected checkpoint is',
        'epoch0/no-op; their training-trace failures should be read from the',
        f'{route_name} synthesis report.',
        '',
        '## Runs',
        '',
    ]
    for run in payload['runs']:
        decision = run['decision']
        lines.extend([
            f"### `{run['run_name']}`",
            '',
            f"Decision: `{decision['status']}`",
            '',
            f"Failed checks: `{', '.join(decision['failed_checks']) or 'none'}`",
            '',
            '| Split | Rows | Main classes | dO@100 | dO@256 | dRecall@100 | dMAP@100 |',
            '| --- | ---: | --- | ---: | ---: | ---: | ---: |',
        ])
        for split, summary in sorted(run['summary_by_split'].items()):
            classes = ', '.join(
                f'{key}={value}'
                for key, value in summary['boundary_class_counts'].items()
            )
            delta = summary['mean_delta']
            lines.append(
                f"| `{split}` | {summary['rows']} | {classes} | "
                f"{delta['dense_overlap_at_100']:.9f} | "
                f"{delta['dense_overlap_at_256']:.9f} | "
                f"{delta['recall_at_100']:.9f} | "
                f"{delta['map_at_100']:.9f} |"
            )
        lines.extend(['', ''])
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
        '## Next Step',
        '',
        payload['next_step'],
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    run_paths = args.run_json or list(DEFAULT_RUNS)
    args.output_root.mkdir(parents=True, exist_ok=True)
    runs = [
        summarize_run(
            path,
            baseline_source=args.baseline_source,
            candidate_source=args.candidate_source,
            tolerance=args.tolerance,
        )
        for path in run_paths
    ]
    payload = {
        'config': {
            'baseline_source': args.baseline_source,
            'candidate_source': args.candidate_source,
            'report_title': args.report_title,
            'route_name': args.route_name,
            'run_json': [str(path) for path in run_paths],
            'tolerance': args.tolerance,
        },
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'interpretation': args.interpretation,
        'next_step': args.next_step,
        'runs': runs,
        'schema': 'm654t_boundary_ledger_v1',
        'status': 'boundary_ledger_complete',
    }
    output_json = args.output_json or args.output_root / 'm654t_summary.json'
    output_md = args.output_md or args.output_root / 'm654t_report.md'
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    render_report(output_md, payload)
    render_report(args.root_report, payload)
    print(f'[m654t] wrote {output_json}')
    print(f'[m654t] wrote {output_md}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
