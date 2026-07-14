#!/usr/bin/env python3
"""Build M735C conservative atom utility selection."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m733a_source_aware_fixed_delta_canary as m733a


DEFAULT_INPUT_ROWS = Path('runs/m735a_causal_atom_replay_v1/m735a_rows.jsonl')
DEFAULT_SELECTOR_JSON = Path(
    'runs/m735b_causal_signal_separability_v1/m735b_summary.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m735c_conservative_utility_v1')
DEFAULT_ROOT_JSON = Path('ii42-m735c-conservative-utility.json')
DEFAULT_ROOT_MD = Path('docs/research-reports/m0700-m0799/ii42-m735c-conservative-utility-report.md')
DEFAULT_SELECTED_ROWS = Path('ii42-m735c-selected-atoms.jsonl')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build M735C conservative atom utility selection.',
    )
    parser.add_argument('--input-rows', type=Path, default=DEFAULT_INPUT_ROWS)
    parser.add_argument(
        '--selector-json',
        type=Path,
        default=DEFAULT_SELECTOR_JSON,
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--output-rows', type=Path)
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_MD)
    parser.add_argument('--root-rows', type=Path, default=DEFAULT_SELECTED_ROWS)
    parser.add_argument('--max-atoms-per-query', type=int, default=1)
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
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


def model_score(model: dict[str, Any], features: dict[str, Any]) -> float:
    total = float(model['intercept'])
    for idx, name in enumerate(model['feature_names']):
        scale = float(model['scaler_scale'][idx])
        if scale == 0.0:
            scale = 1.0
        value = (float(features.get(name, 0.0)) - float(
            model['scaler_mean'][idx],
        )) / scale
        total += value * float(model['weights'][idx])
    if total >= 0.0:
        return 1.0 / (1.0 + math.exp(-total))
    value = math.exp(total)
    return value / (1.0 + value)


def conservative_utility(
    row: dict[str, Any],
    *,
    danger_model: dict[str, Any],
    productive_model: dict[str, Any],
    safe_model: dict[str, Any],
) -> dict[str, float]:
    features = row['features']
    safe = model_score(safe_model, features)
    productive = model_score(productive_model, features)
    danger = model_score(danger_model, features)
    uncertainty = (
        abs(safe - 0.5)
        + abs(productive - 0.5)
        + abs(danger - 0.5)
    ) / 3.0
    utility = productive + 0.25 * safe - danger - 0.15 * (1.0 - uncertainty)
    return {
        'danger_score': danger,
        'productive_score': productive,
        'safe_score': safe,
        'uncertainty_margin': uncertainty,
        'utility': utility,
    }


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row['dataset']), str(row['query_id'])


def select_rows(
    rows: list[dict[str, Any]],
    *,
    max_atoms_per_query: int,
    models: dict[str, Any],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        scores = conservative_utility(
            row,
            danger_model=models['danger_atom']['model'],
            productive_model=models['productive_atom']['model'],
            safe_model=models['safe_atom']['model'],
        )
        enriched = dict(row)
        enriched['utility_scores'] = scores
        if (
            scores['safe_score'] <= 0.5
            or scores['danger_score'] >= 0.5
            or scores['utility'] <= 0.0
        ):
            continue
        grouped[group_key(row)].append(enriched)
    selected = []
    for candidates in grouped.values():
        candidates.sort(
            key=lambda item: (
                -float(item['utility_scores']['utility']),
                -float(item['utility_scores']['productive_score']),
                int(item['atom_id']),
            ),
        )
        selected.extend(candidates[:max_atoms_per_query])
    return selected


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'rows': 0}
    summary: dict[str, Any] = {
        'danger_atoms': sum(int(row['labels']['danger_atom']) for row in rows),
        'holdout_rows': sum(int(row['holdout']) for row in rows),
        'productive_atoms': sum(
            int(row['labels']['productive_atom']) for row in rows
        ),
        'rows': len(rows),
        'safe_atoms': sum(int(row['labels']['safe_atom']) for row in rows),
    }
    for key in m733a.METRIC_KEYS:
        summary[f'd_{key}'] = m733a.mean([
            float(row['metric_delta'][key]) for row in rows
        ])
    for key in ('dense_overlap_at_100', 'dense_overlap_at_256'):
        summary[f'd_{key}'] = m733a.mean([
            float(row['dense_delta'][key]) for row in rows
        ])
    summary['productive_rate'] = summary['productive_atoms'] / len(rows)
    summary['safe_rate'] = summary['safe_atoms'] / len(rows)
    return summary


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def interpretation(payload: dict[str, Any]) -> str:
    if payload['status'] == 'skipped':
        return (
            'M735C skipped because M735B did not provide all required '
            'safe/productive/danger deployable models.'
        )
    holdout = payload['holdout_summary']
    if int(holdout.get('productive_atoms', 0)) <= 0:
        return (
            'M735C did not select any holdout productive atom.  Stop before '
            'tiny bundle smoke or redesign the utility surface.'
        )
    return (
        'M735C selected holdout productive atoms.  Proceed to M735D tiny '
        'single-atom bundle smoke using the fixed utility.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M735C Conservative Utility',
        '',
        'M735C combines safe/productive/danger atom classifiers into a',
        'conservative utility score.  It still does not train a deep compiler.',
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
        '## Selected Atom Summary',
        '',
        '| Split | Rows | Safe | Productive | dRecall | dMAP | dNDCG | dMRR | '
        'dCUB | dO@100 | dO@256 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for split, summary in (
        ('full', payload['full_summary']),
        ('holdout', payload['holdout_summary']),
    ):
        lines.append(
            f"| `{split}` | {summary.get('rows', 0)} | "
            f"{summary.get('safe_atoms', 0)} | "
            f"{summary.get('productive_atoms', 0)} | "
            f"{summary.get('d_recall_at_100', 0.0):+.6f} | "
            f"{summary.get('d_map_at_100', 0.0):+.6f} | "
            f"{summary.get('d_ndcg_at_10', 0.0):+.6f} | "
            f"{summary.get('d_mrr_at_20', 0.0):+.6f} | "
            f"{summary.get('d_candidate_upper_bound', 0.0):+.6f} | "
            f"{summary.get('d_dense_overlap_at_100', 0.0):+.6f} | "
            f"{summary.get('d_dense_overlap_at_256', 0.0):+.6f} |"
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
    selector = json.loads(args.selector_json.read_text())
    output_json = args.output_json or args.output_root / 'm735c_summary.json'
    output_md = args.output_md or args.output_root / 'm735c_report.md'
    output_rows = args.output_rows or args.output_root / 'm735c_selected_rows.jsonl'
    models = selector.get('selected_models') or {}
    if not selector.get('interface_ready') or not all(models.get(label) for label in (
        'safe_atom',
        'productive_atom',
        'danger_atom',
    )):
        payload = {
            'config': {
                'input_rows': str(args.input_rows),
                'selector_json': str(args.selector_json),
            },
            'created_at_unix': time.time(),
            'elapsed_seconds': time.monotonic() - started,
            'outputs': {
                'json': str(output_json),
                'markdown': str(output_md),
                'root_json': str(args.root_json),
                'root_markdown': str(args.root_md),
                'root_rows': str(args.root_rows),
                'rows': str(output_rows),
            },
            'schema': 'm735c_conservative_utility_v1',
            'skip_reason': selector.get('interpretation', ''),
            'status': 'skipped',
        }
        payload['interpretation'] = interpretation(payload)
        selected_rows: list[dict[str, Any]] = []
    else:
        rows = iter_jsonl(args.input_rows)
        selected_rows = select_rows(
            rows,
            max_atoms_per_query=args.max_atoms_per_query,
            models=models,
        )
        holdout_rows = [row for row in selected_rows if bool(row['holdout'])]
        payload = {
            'config': {
                'input_rows': str(args.input_rows),
                'max_atoms_per_query': args.max_atoms_per_query,
                'selector_json': str(args.selector_json),
            },
            'created_at_unix': time.time(),
            'elapsed_seconds': time.monotonic() - started,
            'full_summary': summarize(selected_rows),
            'holdout_summary': summarize(holdout_rows),
            'outputs': {
                'json': str(output_json),
                'markdown': str(output_md),
                'root_json': str(args.root_json),
                'root_markdown': str(args.root_md),
                'root_rows': str(args.root_rows),
                'rows': str(output_rows),
            },
            'schema': 'm735c_conservative_utility_v1',
            'status': 'evaluated',
        }
        payload['interpretation'] = interpretation(payload)
    write_jsonl(output_rows, selected_rows)
    write_jsonl(args.root_rows, selected_rows)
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
