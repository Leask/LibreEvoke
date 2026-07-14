#!/usr/bin/env python3
"""Evaluate M735D tiny single-atom bundle smoke from M735C rows."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m733a_source_aware_fixed_delta_canary as m733a


DEFAULT_SELECTED_ROWS = Path(
    'runs/m735c_conservative_utility_v1/m735c_selected_rows.jsonl',
)
DEFAULT_UTILITY_JSON = Path(
    'runs/m735c_conservative_utility_v1/m735c_summary.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m735d_tiny_bundle_native_smoke_v1')
DEFAULT_ROOT_JSON = Path('ii42-m735d-tiny-bundle-native-smoke.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m735d-tiny-bundle-native-smoke-report.md')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M735D tiny bundle native smoke.',
    )
    parser.add_argument('--selected-rows', type=Path, default=DEFAULT_SELECTED_ROWS)
    parser.add_argument('--utility-json', type=Path, default=DEFAULT_UTILITY_JSON)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected object')
            rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], *, use_candidate: bool) -> dict[str, Any]:
    if not rows:
        return {'query_count': 0}
    metric_key = 'candidate_metrics' if use_candidate else 'baseline_metrics'
    dense_key = 'candidate_dense' if use_candidate else 'baseline_dense'
    summary = {
        key: m733a.mean([
            float(row[metric_key][key]) for row in rows
        ])
        for key in m733a.METRIC_KEYS
    }
    for key in (
        'dense_overlap_at_10',
        'dense_overlap_at_50',
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    ):
        summary[key] = m733a.mean([
            float(row[dense_key].get(key, 0.0)) for row in rows
        ])
    summary['query_count'] = len(rows)
    return summary


def delta_summary(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    keys = (
        *m733a.METRIC_KEYS,
        'dense_overlap_at_10',
        'dense_overlap_at_50',
        'dense_overlap_at_100',
        'dense_overlap_at_256',
    )
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in keys
    }


def gate_pass(delta: dict[str, float]) -> bool:
    return (
        delta['recall_at_100'] >= -1.0e-12
        and delta['map_at_100'] >= -1.0e-12
        and delta['candidate_upper_bound'] >= -1.0e-12
        and delta['dense_overlap_at_100'] >= -1.0e-12
        and delta['dense_overlap_at_256'] >= -1.0e-6
        and delta['ndcg_at_10'] >= -1.0e-6
        and delta['mrr_at_20'] >= -1.0e-6
    )


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    split_rows = {
        'full': rows,
        'holdout': [row for row in rows if bool(row['holdout'])],
    }
    surfaces = {}
    for split, selected in split_rows.items():
        baseline = summarize(selected, use_candidate=False)
        candidate = summarize(selected, use_candidate=True)
        delta = delta_summary(baseline, candidate)
        surfaces[split] = {
            'baseline': baseline,
            'candidate': candidate,
            'delta_vs_baseline': delta,
            'gate_pass': gate_pass(delta) if selected else False,
        }
    return surfaces


def interpretation(payload: dict[str, Any]) -> str:
    if payload['status'] == 'skipped':
        return (
            'M735D skipped because M735C did not produce selected atom rows.  '
            'Stop before staged expansion.'
        )
    if (
        payload['surfaces']['full']['gate_pass']
        and payload['surfaces']['holdout']['gate_pass']
    ):
        return (
            'M735D passed tiny bundle smoke.  Expand the same fixed utility to '
            'a larger canary slice without retuning.'
        )
    return (
        'M735D failed tiny bundle smoke.  Do not expand; redesign the atom '
        'teacher/interface or stop this route.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M735D Tiny Bundle Native Smoke',
        '',
        'M735D evaluates the atom rows selected by M735C as one-atom tiny',
        'bundles.  Each selected atom row was already produced by native DB',
        'replay in M735A; this report aggregates those native effects.',
        '',
        f"- Status: `{payload['status']}`",
        '',
    ]
    if payload['status'] == 'skipped':
        lines.extend([
            '## Reason',
            '',
            payload['skip_reason'],
            '',
            '## Decision',
            '',
            payload['interpretation'],
            '',
        ])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines), encoding='utf-8')
        return
    lines.extend([
        '## Native Smoke Summary',
        '',
        '| Split | Rows | dRecall | dMAP | dNDCG | dMRR | dCUB | dO@100 | '
        'dO@256 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ])
    for split in ('full', 'holdout'):
        surface = payload['surfaces'][split]
        delta = surface['delta_vs_baseline']
        lines.append(
            f"| `{split}` | {surface['candidate'].get('query_count', 0)} | "
            f"{delta.get('recall_at_100', 0.0):+.6f} | "
            f"{delta.get('map_at_100', 0.0):+.6f} | "
            f"{delta.get('ndcg_at_10', 0.0):+.6f} | "
            f"{delta.get('mrr_at_20', 0.0):+.6f} | "
            f"{delta.get('candidate_upper_bound', 0.0):+.6f} | "
            f"{delta.get('dense_overlap_at_100', 0.0):+.6f} | "
            f"{delta.get('dense_overlap_at_256', 0.0):+.6f} | "
            f"{int(surface['gate_pass'])} |"
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    utility = json.loads(args.utility_json.read_text())
    output_json = args.output_json or args.output_root / 'm735d_summary.json'
    output_md = args.output_md or args.output_root / 'm735d_report.md'
    rows = iter_jsonl(args.selected_rows)
    if utility.get('status') == 'skipped' or not rows:
        payload = {
            'config': {
                'selected_rows': str(args.selected_rows),
                'utility_json': str(args.utility_json),
            },
            'created_at_unix': time.time(),
            'elapsed_seconds': time.monotonic() - started,
            'outputs': {
                'json': str(output_json),
                'markdown': str(output_md),
                'root_json': str(args.root_json),
                'root_markdown': str(args.root_md),
            },
            'schema': 'm735d_tiny_bundle_native_smoke_v1',
            'skip_reason': utility.get('interpretation', ''),
            'status': 'skipped',
        }
        payload['interpretation'] = interpretation(payload)
    else:
        payload = {
            'config': {
                'selected_rows': str(args.selected_rows),
                'utility_json': str(args.utility_json),
            },
            'created_at_unix': time.time(),
            'elapsed_seconds': time.monotonic() - started,
            'outputs': {
                'json': str(output_json),
                'markdown': str(output_md),
                'root_json': str(args.root_json),
                'root_markdown': str(args.root_md),
            },
            'schema': 'm735d_tiny_bundle_native_smoke_v1',
            'status': 'evaluated',
            'surfaces': aggregate(rows),
        }
        payload['interpretation'] = interpretation(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.root_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    render_markdown(args.root_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'schema': payload['schema'],
        'status': payload['status'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
