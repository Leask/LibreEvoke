#!/usr/bin/env python3
"""Evaluate the M734C constrained delta smoke.

M734C consumes the native replay rows from M734A and the selector from M734B.
If M734B did not clear the separability gate, this script writes an explicit
skipped/stop report.  If it did clear the gate, it applies the fixed selector
to one deployable surface and aggregates the precomputed native deltas.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_m733a_source_aware_fixed_delta_canary as m733a


DEFAULT_INPUT_ROWS = Path(
    'runs/m734a_teacher_interface_audit_v1/m734a_rows.jsonl',
)
DEFAULT_SELECTOR_JSON = Path(
    'runs/m734b_safe_delta_separability_v1/m734b_summary.json',
)
DEFAULT_OUTPUT_ROOT = Path('runs/m734c_constrained_delta_smoke_v1')
DEFAULT_ROOT_REPORT = Path('docs/research-reports/m0700-m0799/ii42-m734c-constrained-delta-smoke-report.md')
DEFAULT_ROOT_JSON = Path('ii42-m734c-constrained-delta-smoke.json')
DEFAULT_FINAL_REPORT = Path('docs/research-reports/m0700-m0799/ii42-m734-final-native-eval-report.md')
DEFAULT_FINAL_JSON = Path('ii42-m734-final-native-eval.json')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate M734C constrained delta smoke.',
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
    parser.add_argument('--root-json', type=Path, default=DEFAULT_ROOT_JSON)
    parser.add_argument('--root-md', type=Path, default=DEFAULT_ROOT_REPORT)
    parser.add_argument('--final-json', type=Path, default=DEFAULT_FINAL_JSON)
    parser.add_argument('--final-md', type=Path, default=DEFAULT_FINAL_REPORT)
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
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            rows.append(row)
    return rows


def surface_name(row: dict[str, Any]) -> str:
    return f"{row['policy']}_s{float(row['scale']):g}"


def model_score(model: dict[str, Any], features: dict[str, Any]) -> float:
    names = model['feature_names']
    mean = model['scaler_mean']
    scale = model['scaler_scale']
    weights = model['weights']
    total = float(model['intercept'])
    for idx, name in enumerate(names):
        denom = float(scale[idx]) if float(scale[idx]) != 0.0 else 1.0
        value = (float(features.get(name, 0.0)) - float(mean[idx])) / denom
        total += value * float(weights[idx])
    if total >= 0.0:
        z = math.exp(-total)
        return 1.0 / (1.0 + z)
    z = math.exp(total)
    return z / (1.0 + z)


def chosen_metrics(row: dict[str, Any], apply_delta: bool) -> dict[str, Any]:
    if apply_delta:
        return row['candidate_metrics'], row['candidate_dense']
    return row['baseline_metrics'], row['baseline_dense']


def summarize_rows(rows: list[dict[str, Any]], model: dict[str, Any]) -> dict[str, Any]:
    if not rows:
        return {'query_count': 0}
    threshold = float(model['threshold'])
    query_rows = []
    failures: Counter[str] = Counter()
    for row in rows:
        score = model_score(model, row['features'])
        apply_delta = score >= threshold
        metrics, dense = chosen_metrics(row, apply_delta)
        query_rows.append({
            'apply_delta': apply_delta,
            'dense': dense,
            'metrics': metrics,
            'score': score,
        })
        failures[row['failure_class'] if apply_delta else 'selector_abstained'] += 1
    summary = {
        key: m733a.mean([
            float(query_row['metrics'][key])
            for query_row in query_rows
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
            float(query_row['dense'].get(key, 0.0))
            for query_row in query_rows
        ])
    summary['apply_rate'] = m733a.mean([
        float(query_row['apply_delta']) for query_row in query_rows
    ])
    summary['failure_classes'] = dict(sorted(failures.items()))
    summary['mean_selector_score'] = m733a.mean([
        float(query_row['score']) for query_row in query_rows
    ])
    summary['query_count'] = len(rows)
    return summary


def baseline_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {'query_count': 0}
    summary = {
        key: m733a.mean([
            float(row['baseline_metrics'][key])
            for row in rows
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
            float(row['baseline_dense'].get(key, 0.0))
            for row in rows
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


def aggregate(rows: list[dict[str, Any]], model: dict[str, Any]) -> dict[str, Any]:
    split_rows = {
        'full': rows,
        'holdout': [row for row in rows if bool(row['holdout'])],
    }
    surfaces = {}
    for split, selected in split_rows.items():
        baseline = baseline_summary(selected)
        candidate = summarize_rows(selected, model)
        delta = delta_summary(baseline, candidate)
        surfaces[split] = {
            'baseline': baseline,
            'candidate': candidate,
            'delta_vs_baseline': delta,
            'gate_pass': gate_pass(delta),
        }
    return surfaces


def interpretation(payload: dict[str, Any]) -> str:
    if payload['status'] == 'skipped':
        return (
            'M734C was skipped because M734B did not find a deployable '
            'safe-delta selector.  Stop this M734 interface before deep '
            'compiler training.'
        )
    holdout = payload['surfaces']['holdout']
    full = payload['surfaces']['full']
    if holdout['gate_pass'] and full['gate_pass']:
        return (
            'M734C passed the constrained native smoke.  Expand the same '
            'fixed selector to shared15 without retuning thresholds.'
        )
    return (
        'M734C failed the constrained native smoke.  Do not expand or train '
        'deeper unless the teacher/interface is redesigned.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M734C Constrained Delta Smoke',
        '',
        'M734C applies the fixed M734B selector to the M734A native replay',
        'surface.  If no deployable selector exists, this report is a formal',
        'stop artifact rather than a skipped hidden step.',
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
        '| Split | Queries | Apply | dRecall | dMAP | dNDCG | dMRR | dCUB | '
        'dO@100 | dO@256 | Gate |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: | ---: |',
    ])
    for split in ('full', 'holdout'):
        surface = payload['surfaces'][split]
        candidate = surface['candidate']
        delta = surface['delta_vs_baseline']
        lines.append(
            f"| `{split}` | {candidate['query_count']} | "
            f"{candidate['apply_rate']:.6f} | "
            f"{delta['recall_at_100']:+.6f} | "
            f"{delta['map_at_100']:+.6f} | "
            f"{delta['ndcg_at_10']:+.6f} | "
            f"{delta['mrr_at_20']:+.6f} | "
            f"{delta['candidate_upper_bound']:+.6f} | "
            f"{delta['dense_overlap_at_100']:+.6f} | "
            f"{delta['dense_overlap_at_256']:+.6f} | "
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
    selector_payload = json.loads(args.selector_json.read_text())
    output_json = args.output_json or args.output_root / 'm734c_summary.json'
    output_md = args.output_md or args.output_root / 'm734c_report.md'
    best = selector_payload.get('best_deployable_model')
    if not best:
        payload = {
            'config': {
                'input_rows': str(args.input_rows),
                'selector_json': str(args.selector_json),
            },
            'created_at_unix': time.time(),
            'elapsed_seconds': time.monotonic() - started,
            'outputs': {
                'final_json': str(args.final_json),
                'final_markdown': str(args.final_md),
                'json': str(output_json),
                'markdown': str(output_md),
                'root_json': str(args.root_json),
                'root_markdown': str(args.root_md),
            },
            'schema': 'm734c_constrained_delta_smoke_v1',
            'skip_reason': selector_payload.get('interpretation', ''),
            'status': 'skipped',
        }
        payload['interpretation'] = interpretation(payload)
    else:
        rows = [
            row for row in iter_jsonl(args.input_rows)
            if surface_name(row) == best['surface']
        ]
        model = best['model']
        surfaces = aggregate(rows, model)
        payload = {
            'config': {
                'input_rows': str(args.input_rows),
                'selector_json': str(args.selector_json),
            },
            'created_at_unix': time.time(),
            'elapsed_seconds': time.monotonic() - started,
            'outputs': {
                'final_json': str(args.final_json),
                'final_markdown': str(args.final_md),
                'json': str(output_json),
                'markdown': str(output_md),
                'root_json': str(args.root_json),
                'root_markdown': str(args.root_md),
            },
            'schema': 'm734c_constrained_delta_smoke_v1',
            'selected_model': best,
            'status': 'evaluated',
            'surfaces': surfaces,
        }
        payload['interpretation'] = interpretation(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    for path in (args.root_json, args.final_json):
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    for path in (output_md, args.root_md, args.final_md):
        render_markdown(path, payload)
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
